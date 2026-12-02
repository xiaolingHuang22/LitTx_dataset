"""Fine-tune and evaluate Qwen3 or BioBART on LitTx."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)

from .data import CHOICES, LABELS, OPTIONS, SYSTEM, metrics, read_split

CONDITIONAL_INDEX = LABELS.index("conditional_treatment")
NEGATIVE_INDEX = LABELS.index("negative_treatment")
DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "dataset"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_nf4(device, dtype):
    try:
        import bitsandbytes as bnb

        sample = torch.ones((64, 64), device=device, dtype=dtype)
        packed, state = bnb.functional.quantize_4bit(
            sample, quant_type="nf4", compress_statistics=True
        )
        bnb.functional.dequantize_4bit(packed, state)
        torch.cuda.synchronize(device)
    except torch.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, NotImplementedError) as exc:
        raise SystemExit(
            f"bitsandbytes NF4 check failed on {device} with PyTorch CUDA "
            f"{torch.version.cuda}. Install a PyTorch CUDA wheel with a matching "
            f"bitsandbytes binary (see decoder_project/README.md).\n{exc}"
        ) from None


def load_model(model_id, revision, precision, training, adapter=None):
    if precision == "4bit" and not torch.cuda.is_available():
        raise SystemExit("4-bit training and evaluation require CUDA. Use --precision full for a tiny CPU smoke test.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device} ({device_name}), precision={precision}, dtype={dtype}", flush=True)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU memory before loading: {free / 2**30:.2f} / {total / 2**30:.2f} GiB free", flush=True)
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    model_class = AutoModelForCausalLM
    task_type = "CAUSAL_LM"
    if config.is_encoder_decoder:
        if config.model_type != "bart":
            raise ValueError("Use a BART-family encoder-decoder checkpoint such as BioBART.")
        if config.decoder_start_token_id is None or config.bos_token_id is None:
            raise ValueError("BART requires decoder start and beginning-of-sequence token IDs.")
        model_class = AutoModelForSeq2SeqLM
        task_type = "SEQ_2_SEQ_LM"

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "right" if config.is_encoder_decoder else "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    options = {"dtype": dtype}
    if precision == "4bit":
        options["device_map"] = {"": 0}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    try:
        if precision == "4bit":
            check_nf4(device, dtype)
        model = model_class.from_pretrained(model_id, config=config, revision=revision, **options)
        if precision == "full":
            model.to(device)
    except torch.OutOfMemoryError as exc:
        if device.type != "cuda":
            raise
        raise SystemExit(
            f"CUDA ran out of memory while loading {model_id} on {device}, before batching. "
            "Check GPU usage with nvidia-smi and request a GPU with more free memory. "
            "Batch size and gradient accumulation do not affect this stage.\n"
            f"{exc}"
        ) from None
    resolved_revision = getattr(model.config, "_commit_hash", None) or revision
    if training and precision == "4bit":
        model = prepare_model_for_kbit_training(model)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=training)
    elif training:
        model = get_peft_model(model, LoraConfig(
            task_type=task_type,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
        ))
    return model, tokenizer, resolved_revision


def check_prompt_length(example, ids, max_tokens):
    if len(ids) > max_tokens:
        raise ValueError(
            f"{example['id']} has {len(ids)} prompt tokens, above the limit of {max_tokens}. "
            "Use a supported token limit that preserves the full sentence and entity spans."
        )


def encode_bart(tokenizer, examples, max_tokens):
    choice_ids = []
    for letter in CHOICES:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1 or tokens[0] in tokenizer.all_special_ids:
            raise ValueError(f"BART tokenizer must encode choice {letter} as one ordinary token.")
        choice_ids.append(tokens[0])
    if len(set(choice_ids)) != len(CHOICES):
        raise ValueError("Answer choices must have distinct token IDs.")

    rows = []
    for example in examples:
        prompt = f"{SYSTEM}\n\n{example['text']}\n\n{OPTIONS}"
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        check_prompt_length(example, ids, max_tokens)
        rows.append({"input_ids": ids, "label": example["label"], "id": example["id"]})
    return rows, choice_ids


def encode(tokenizer, examples, max_tokens, config=None):
    if config is not None and config.is_encoder_decoder:
        return encode_bart(tokenizer, examples, min(max_tokens, config.max_position_embeddings))

    encoded = []
    choice_ids = []
    for example in examples:
        prefix = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{example['text']}\n\n{OPTIONS}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        check_prompt_length(example, ids, max_tokens)
        row_choices = []
        for letter in CHOICES:
            with_answer = tokenizer.encode(prefix + letter, add_special_tokens=False)
            if with_answer[:-1] != ids:
                raise ValueError(f"Tokenizer does not append choice {letter} as one token.")
            row_choices.append(with_answer[-1])
        if len(set(row_choices)) != len(CHOICES):
            raise ValueError("Answer choices must have distinct token IDs.")
        if choice_ids and choice_ids != row_choices:
            raise ValueError("Answer choice token IDs vary across prompts.")
        choice_ids = row_choices
        encoded.append({"input_ids": ids, "label": example["label"], "id": example["id"]})
    return encoded, choice_ids


def batches(rows, tokenizer, batch_size, shuffle=False):
    def collate(examples):
        inputs = tokenizer.pad(
            [{"input_ids": row["input_ids"]} for row in examples],
            padding=True,
            return_tensors="pt",
        )
        return inputs, torch.tensor([row["label"] for row in examples]), [row["id"] for row in examples]

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def choice_logits(model, inputs, choice_ids):
    if model.config.is_encoder_decoder:
        # BART shifts targets [BOS, letter, EOS] right by prepending its decoder start ID.
        # The prefix [decoder start, BOS] exposes the letter position without the answer.
        prefix = inputs["input_ids"].new_tensor([
            model.config.decoder_start_token_id, model.config.bos_token_id
        ])
        decoder_input_ids = prefix.expand(inputs["input_ids"].shape[0], -1)
        output = model(**inputs, decoder_input_ids=decoder_input_ids, use_cache=False)
    else:
        # Left padding aligns the final prompt position across the batch.
        output = model(**inputs, use_cache=False, logits_to_keep=1)
    return output.logits[:, -1, choice_ids].float()


@torch.inference_mode()
def evaluate(model, loader, choice_ids):
    model.eval()
    rows = []
    loss_sum = 0.0
    for inputs, labels, ids in loader:
        logits = choice_logits(model, inputs.to(model.device), choice_ids).cpu()
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        for row_id, gold, scores in zip(ids, labels.tolist(), logits):
            rows.append({
                "id": row_id,
                "gold": LABELS[gold],
                "prediction": LABELS[int(scores.argmax())],
                "probabilities": dict(zip(LABELS, scores.softmax(dim=0).tolist())),
            })
    result = metrics(
        [LABELS.index(row["gold"]) for row in rows],
        [LABELS.index(row["prediction"]) for row in rows],
    )
    result["loss"] = loss_sum / len(rows)
    result["model_calibration"] = calibration_metrics(rows)
    return result, rows


def calibration_metrics(rows):
    probabilities = torch.tensor([
        [row["probabilities"][label] for label in LABELS] for row in rows
    ])
    gold = torch.tensor([LABELS.index(row["gold"]) for row in rows])
    targets = F.one_hot(gold, num_classes=len(LABELS))
    brier = (probabilities - targets).square().sum(dim=1).mean().item()

    confidence, predicted = probabilities.max(dim=1)
    num_bins = 10
    bins = (confidence * num_bins).long().clamp(max=num_bins - 1)
    # Each bin contributes its size times the absolute accuracy-confidence gap.
    gaps = torch.zeros(num_bins)
    gaps.scatter_add_(0, bins, (predicted == gold).float() - confidence)
    return {
        "brier_score": brier,
        "top_label_ece": gaps.abs().sum().item() / len(rows),
        "ece_bins": num_bins,
    }


def training_loss(logits, labels, class_weights, label_smoothing, focal_gamma, log_class_prior):
    if log_class_prior is not None:
        logits = logits + log_class_prior
    if focal_gamma is not None:
        per_example = F.cross_entropy(logits, labels, reduction="none")
        # -expm1(-CE) gives 1 - p_gold, even when p_gold is close to 1.
        difficulty = (-torch.expm1(-per_example)).clamp_min(torch.finfo(logits.dtype).tiny)
        return (difficulty.pow(focal_gamma) * per_example).sum()
    return F.cross_entropy(
        logits, labels, weight=class_weights, reduction="sum", label_smoothing=label_smoothing
    )


def train_epoch(
    model, loader, choice_ids, optimizer, accumulation, conditional_weight=1.0, *,
    negative_weight=1.0, label_smoothing=0.0, focal_gamma=None, log_class_prior=None,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    pending = 0.0
    total_weight = 0.0
    class_weights = None
    weights_by_label = None
    if conditional_weight != 1.0 or negative_weight != 1.0:
        weights_by_label = torch.ones(len(LABELS), dtype=torch.float32)
        weights_by_label[CONDITIONAL_INDEX] = conditional_weight
        weights_by_label[NEGATIVE_INDEX] = negative_weight
        class_weights = weights_by_label.to(model.device)
    for step, (inputs, labels, _) in enumerate(loader, 1):
        logits = choice_logits(model, inputs.to(model.device), choice_ids)
        loss = training_loss(
            logits, labels.to(model.device), class_weights, label_smoothing,
            focal_gamma, log_class_prior,
        )
        loss.backward()
        batch_weight = len(labels)
        if weights_by_label is not None:
            batch_weight = weights_by_label[labels].sum().item()
        pending += batch_weight
        total_weight += batch_weight
        running_loss += float(loss.detach())
        if step % accumulation == 0 or step == len(loader):
            # Normalize by the total example weight, including a partial last step.
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0.0
    return running_loss / total_weight


def save_loss_history(output_dir, history, objective, prefix=""):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    with (output_dir / f"{prefix}loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "train_loss", "val_loss"))
        writer.writerows(history)

    epochs, train_losses, val_losses = zip(*history)
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.plot(epochs, train_losses, marker="o", label=f"Training ({objective})")
    ax.plot(epochs, val_losses, marker="o", label="Validation (cross-entropy)")
    ax.set(xlabel="Epoch", ylabel="Mean loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    figure.savefig(output_dir / f"{prefix}loss.png", dpi=150)


def train(args, *, adapter=None, first_epoch=1):
    if adapter is None and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Choose an empty --output-dir for a new training run.")
    examples = read_split(args.data_dir, "train", args.limit)
    validation = read_split(args.data_dir, "val", args.limit)
    model_id = args.model_id or DEFAULT_MODEL
    model, tokenizer, revision = load_model(
        model_id, args.revision, args.precision, training=True, adapter=adapter
    )
    train_rows, choice_ids = encode(tokenizer, examples, args.max_tokens, model.config)
    val_rows, val_choices = encode(tokenizer, validation, args.max_tokens, model.config)
    if choice_ids != val_choices:
        raise ValueError("Answer choice token IDs differ between training and validation.")
    train_loader = batches(train_rows, tokenizer, args.batch_size, shuffle=True)
    val_loader = batches(val_rows, tokenizer, args.eval_batch_size)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    objective = "cross-entropy"
    log_class_prior = None
    prior_counts = None
    if args.balanced_softmax:
        objective = "balanced softmax"
        labels = torch.tensor([example["label"] for example in examples])
        counts = torch.bincount(labels, minlength=len(LABELS))
        prior_counts = dict(zip(LABELS, counts.tolist()))
        # Add one count per class so a limited smoke subset can omit a label.
        log_class_prior = (counts.to(device=model.device, dtype=torch.float32) + 1).log()
    elif args.focal_gamma is not None:
        objective = "focal"
    elif args.label_smoothing:
        objective = "smoothed cross-entropy"
    elif args.conditional_loss_weight != 1.0 or args.negative_loss_weight != 1.0:
        objective = "weighted cross-entropy"

    config = {
        "model_id": model_id,
        "model_type": model.config.model_type,
        "revision": revision,
        "precision": args.precision,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "epochs": args.epochs,
        "save_every_epoch": args.save_every_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "accumulation": args.accumulation,
        "learning_rate": args.learning_rate,
        "training_objective": objective,
        "conditional_loss_weight": args.conditional_loss_weight,
        "negative_loss_weight": args.negative_loss_weight,
        "label_smoothing": args.label_smoothing,
        "focal_gamma": args.focal_gamma,
        "balanced_softmax_train_counts": prior_counts,
        "limit": args.limit,
    }
    prefix = ""
    if adapter is not None:
        prefix = f"continuation-{first_epoch}-"
        config.update(
            source_checkpoint=adapter.name,
            first_epoch=first_epoch,
            optimizer_state_restored=False,
        )
    write_json(args.output_dir / f"{prefix}run.json", config)
    best_score = -math.inf
    best_epoch = first_epoch - 1
    history = []
    for epoch in range(first_epoch, first_epoch + args.epochs):
        loss = train_epoch(
            model, train_loader, choice_ids, optimizer, args.accumulation,
            conditional_weight=args.conditional_loss_weight,
            negative_weight=args.negative_loss_weight,
            label_smoothing=args.label_smoothing,
            focal_gamma=args.focal_gamma,
            log_class_prior=log_class_prior,
        )
        result, rows = evaluate(model, val_loader, choice_ids)
        result.update(epoch=epoch, train_loss=loss)
        write_json(args.output_dir / f"val-epoch-{epoch}.json", result)
        history.append((epoch, loss, result["loss"]))
        save_loss_history(args.output_dir, history, objective, prefix)
        print(
            f"Epoch {epoch}: train loss {loss:.4f}, val loss {result['loss']:.4f}, "
            f"val micro-F1 {result['micro_f1']:.4f}",
            flush=True,
        )
        improved = result["micro_f1"] > best_score
        checkpoint = f"epoch-{epoch}"
        if improved or args.save_every_epoch:
            model.save_pretrained(args.output_dir / checkpoint)
        if improved:
            best_score = result["micro_f1"]
            best_epoch = epoch
            write_json(args.output_dir / f"{prefix}best.json", {"checkpoint": checkpoint, **result})
            write_json(args.output_dir / f"{prefix}best-val-predictions.json", rows)
        if args.early_stopping_patience is not None and epoch - best_epoch >= args.early_stopping_patience:
            print(
                f"Early stopping at epoch {epoch}. Validation micro-F1 last improved at epoch {best_epoch}.",
                flush=True,
            )
            break


def continue_training(args, settings):
    if args.checkpoint_epoch is None:
        best = json.loads((args.run_dir / "best.json").read_text(encoding="utf-8"))
        checkpoint = best["checkpoint"]
    else:
        checkpoint = f"epoch-{args.checkpoint_epoch}"
    adapter = args.run_dir / checkpoint
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter is missing from {adapter}")

    # Allocate new epoch numbers beyond existing adapters, logs, and continuation metadata.
    last_epoch = 0
    for path in args.run_dir.iterdir():
        match = re.fullmatch(
            r"(?:epoch-(\d+)|val-epoch-(\d+)\.json|continuation-(\d+)-run\.json)", path.name
        )
        if match:
            last_epoch = max(last_epoch, int(next(value for value in match.groups() if value)))
    first_epoch = last_epoch + 1
    settings.setdefault("conditional_loss_weight", 1.0)
    settings.setdefault("negative_loss_weight", 1.0)
    settings.setdefault("label_smoothing", 0.0)
    settings.setdefault("focal_gamma", None)
    settings.update(
        balanced_softmax=settings.get("training_objective") == "balanced softmax",
        data_dir=args.data_dir,
        output_dir=args.run_dir,
        epochs=args.additional_epochs,
        early_stopping_patience=args.early_stopping_patience,
        save_every_epoch=True,
    )
    print(
        f"Continuing from {checkpoint} with fresh AdamW. "
        f"Planned epoch records: {first_epoch}–{first_epoch + args.additional_epochs - 1} "
        "after the existing run records.",
        flush=True,
    )
    set_seed(settings["seed"])
    train(argparse.Namespace(**settings), adapter=adapter, first_epoch=first_epoch)


def run_evaluation(args):
    adapter = None
    run = {}
    if args.run_dir:
        run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
        if args.checkpoint_epoch is None:
            best = json.loads((args.run_dir / "best.json").read_text(encoding="utf-8"))
            checkpoint = best["checkpoint"]
        else:
            checkpoint = f"epoch-{args.checkpoint_epoch}"
        adapter = args.run_dir / checkpoint
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Adapter is missing from {adapter}. To retain every epoch, train with --save-every-epoch."
            )
    model_id = run.get("model_id") or args.model_id or DEFAULT_MODEL
    revision = run.get("revision") if run else args.revision
    precision = args.precision or run.get("precision", "4bit")
    max_tokens = args.max_tokens or run.get("max_tokens", 1024)
    examples = read_split(args.data_dir, args.split, args.limit)
    model, tokenizer, revision = load_model(
        model_id, revision, precision, training=False, adapter=adapter
    )
    rows, choice_ids = encode(tokenizer, examples, max_tokens, model.config)
    result, predictions = evaluate(model, batches(rows, tokenizer, args.batch_size), choice_ids)
    result.update(
        split=args.split, model_id=model_id, model_type=model.config.model_type,
        revision=revision, precision=precision,
        examples=len(rows), limit=args.limit, adapter=str(adapter) if adapter else None,
    )
    if "training_objective" in run:
        result["training_objective"] = run["training_objective"]
    write_json(args.output, {"metrics": result, "predictions": predictions})
    print(f"{args.split} micro-F1 {result['micro_f1']:.4f}, macro-F1 {result['macro_f1']:.4f}")


def rescore_predictions(args):
    if args.input.resolve() == args.output.resolve():
        raise SystemExit("Use a separate --output path to preserve the original evaluation.")
    evaluation = json.loads(args.input.read_text(encoding="utf-8"))
    conditional_label = LABELS[CONDITIONAL_INDEX]
    rows = []
    for row in evaluation["predictions"]:
        probabilities = row["probabilities"]
        prediction = max(
            LABELS,
            key=lambda label: probabilities[label] * (
                args.conditional_score_multiplier if label == conditional_label else 1.0
            ),
        )
        rows.append({**row, "prediction": prediction})
    result = {
        **evaluation["metrics"],
        **metrics(
            [LABELS.index(row["gold"]) for row in rows],
            [LABELS.index(row["prediction"]) for row in rows],
        ),
        "conditional_score_multiplier": args.conditional_score_multiplier,
        "source_evaluation": str(args.input),
    }
    write_json(args.output, {"metrics": result, "predictions": rows})
    print(
        f"{result['split']} micro-F1 {result['micro_f1']:.4f}, "
        f"macro-F1 {result['macro_f1']:.4f}, "
        f"Conditional Treatment recall {result['per_class'][conditional_label]['recall']:.4f}"
    )


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Must be finite and greater than zero.")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Fine-tune on train and select on validation.")
    evaluation = commands.add_parser("eval", help="Evaluate a frozen model or a saved adapter.")
    continuation = commands.add_parser("continue", help="Train further from a saved adapter with fresh AdamW.")
    continuation.add_argument("--run-dir", type=Path, required=True)
    continuation.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    continuation.add_argument("--additional-epochs", type=positive_int, required=True)
    continuation.add_argument(
        "--checkpoint-epoch", type=positive_int,
        help="Start from this saved epoch. By default use the original best adapter.",
    )
    for command in (training, continuation):
        command.add_argument(
            "--early-stopping-patience", type=positive_int,
            help="Stop after this many epochs without a higher validation micro-F1.",
        )
    for command in (training, evaluation):
        command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        command.add_argument("--precision", choices=("4bit", "full"))
        command.add_argument("--batch-size", type=positive_int, default=2)
        command.add_argument("--max-tokens", type=positive_int)
        command.add_argument("--limit", type=positive_int, help="Read at most this many rows per split for a smoke test.")
        command.add_argument("--seed", type=int, default=42)
    training.add_argument("--model-id")
    training.add_argument("--revision")
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--epochs", type=positive_int, default=4)
    training.add_argument(
        "--save-every-epoch", action="store_true",
        help="Save every epoch's adapter while still tracking the best validation micro-F1.",
    )
    training.add_argument("--eval-batch-size", type=positive_int, default=4)
    training.add_argument("--accumulation", type=positive_int, default=8)
    training.add_argument("--learning-rate", type=float, default=2e-4)
    objective = training.add_mutually_exclusive_group()
    objective.add_argument(
        "--conditional-loss-weight", type=positive_float, default=1.0,
        help="Training cross-entropy weight for Conditional Treatment examples.",
    )
    objective.add_argument(
        "--negative-loss-weight", type=positive_float, default=1.0,
        help="Training cross-entropy weight for Negative Treatment examples.",
    )
    objective.add_argument(
        "--label-smoothing", type=float, default=0.0,
        help="Uniform-target mixture in training cross-entropy, from 0 to less than 1.",
    )
    objective.add_argument(
        "--focal-gamma", type=float,
        help="Focal loss exponent (nonnegative). Use 1 for the first comparison.",
    )
    objective.add_argument(
        "--balanced-softmax", action="store_true",
        help="Add log smoothed class counts to logits during training only.",
    )
    source = evaluation.add_mutually_exclusive_group()
    source.add_argument("--model-id")
    source.add_argument("--run-dir", type=Path)
    evaluation.add_argument("--revision")
    evaluation.add_argument(
        "--checkpoint-epoch", type=positive_int,
        help="Evaluate a specific saved epoch from --run-dir instead of the best checkpoint.",
    )
    evaluation.add_argument("--split", choices=("val", "test"), required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    rescoring = commands.add_parser("rescore", help="Apply a class score multiplier to saved evaluation JSON.")
    rescoring.add_argument("--input", type=Path, required=True)
    rescoring.add_argument("--output", type=Path, required=True)
    rescoring.add_argument("--conditional-score-multiplier", type=positive_float, required=True)
    args = parser.parse_args()
    if args.command == "rescore":
        rescore_predictions(args)
        return
    if args.command == "continue":
        import fcntl

        with (args.run_dir / "run.json").open("r+", encoding="utf-8") as config_file:
            try:
                fcntl.flock(config_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Another continuation is active in {args.run_dir}.") from None
            continue_training(args, json.load(config_file))
        return
    set_seed(args.seed)
    if args.command == "train":
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be finite and greater than zero")
        if not 0 <= args.label_smoothing < 1:
            parser.error("--label-smoothing must be at least zero and less than one")
        if args.focal_gamma is not None and (
            not math.isfinite(args.focal_gamma) or args.focal_gamma < 0
        ):
            parser.error("--focal-gamma must be finite and nonnegative")
        args.precision = args.precision or "4bit"
        args.max_tokens = args.max_tokens or 1024
        train(args)
    else:
        if args.checkpoint_epoch is not None and not args.run_dir:
            parser.error("--checkpoint-epoch requires --run-dir")
        if args.run_dir and args.revision:
            parser.error("--run-dir already determines the model revision")
        run_evaluation(args)


if __name__ == "__main__":
    main()
