# Reproduce the Qwen3-8B LitTx experiments

This guide reproduces the decoder experiments in [the poster content document](LitTx_Qwen3_Poster_Content.docx). It also documents the optional extended Qwen and BioBART experiments. All runs use the official four-way task and the original LitTx splits.

## 1. Check out the project and prepare the container

For a new checkout:

```bash
git clone --branch final-project/decoder-only https://github.com/xiaolingHuang22/LitTx_dataset.git
cd LitTx_dataset
```

Run the commands below from the checkout root. If you already completed the Cheaha Singularity smoke test, reuse the existing image, environment, cache, and decrypted files. Continue to step 2. For a fresh setup, run the following on a Cheaha node with network access. If `singularity` is unavailable in the shell, check `module spider singularity` for the module load instructions.

```bash
export LITTX_CONTAINER_DIR="${LITTX_CONTAINER_DIR:-$HOME/littx-container}"
mkdir -p "$LITTX_CONTAINER_DIR/hf-cache"

singularity pull "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" \
  docker://pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

singularity exec --cleanenv \
  --bind "$LITTX_CONTAINER_DIR:/littx-env,$PWD:/project" \
  --pwd /project "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" bash -ec '
    getconf GNU_LIBC_VERSION
    /usr/bin/gcc --version
    python -m venv --system-site-packages /littx-env/venv-devel
    /littx-env/venv-devel/bin/python -m pip install -r decoder_project/requirements.txt
    /littx-env/venv-devel/bin/python -m pip check
    cd dataset
    /littx-env/venv-devel/bin/python decrypt.py
  '
```

Use a shared filesystem with space for the image and model cache. The development image supplies a newer glibc and GCC for bitsandbytes. The decrypt command writes `dataset/train.json`, `dataset/dev.json`, and `dataset/test.json`. Keep those files local.

## 2. Open a Slurm GPU allocation

From the checkout root, define the wrapper in each new Bash session or job script. Preserve Slurm's `CUDA_VISIBLE_DEVICES` assignment.

```bash
export LITTX_CONTAINER_DIR="${LITTX_CONTAINER_DIR:-$HOME/littx-container}"
export LITTX_RUNS="${LITTX_RUNS:-runs/reproduction}"
export LITTX_REVISION=b968826d9c46dd6066d109eabc6255188de91218

littx_python() {
  singularity exec --cleanenv --nv \
    --env "HF_HOME=/littx-env/hf-cache,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Run inside a Slurm GPU allocation},CC=/usr/bin/gcc" \
    --bind "$LITTX_CONTAINER_DIR:/littx-env,$PWD:/project" \
    --pwd /project "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" \
    /littx-env/venv-devel/bin/python "$@"
}

mkdir -p "$LITTX_RUNS"
nvidia-smi
littx_python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
git rev-parse HEAD > "$LITTX_RUNS/code-revision.txt"
littx_python -m pip freeze > "$LITTX_RUNS/environment.txt"
```

Paths passed through the experiment commands should be visible within the container. Keep `LITTX_RUNS` relative to the repository root or use a path under `/project`. Use a fresh output root for a repeat. The first Qwen run downloads the public checkpoint into the bound Hugging Face cache. For offline compute nodes, stage the pinned revision on a network-enabled node into the same cache beforehand.

If the smoke test has already passed in this environment, proceed to step 3. Otherwise, the following uses eight training examples and eight validation examples for a startup and training check. These metrics are for troubleshooting.

```bash
littx_python -m decoder_project.run train --revision "$LITTX_REVISION" \
  --epochs 1 --limit 8 --batch-size 1 --eval-batch-size 1 \
  --output-dir "$LITTX_RUNS/smoke"
```

## 3. Evaluate frozen Qwen3-8B

The frozen baseline uses the same prompt, four-choice scoring, and 4-bit loading as the trained models. Expected validation micro/macro-F1 are **48.83 / 32.37** and the reported test values are **49.11 / 28.54**, on the 0–100 scale.

```bash
for split in val test; do
  littx_python -m decoder_project.run eval --model-id Qwen/Qwen3-8B \
    --revision "$LITTX_REVISION" --precision 4bit --batch-size 2 \
    --split "$split" --output "$LITTX_RUNS/frozen-${split}.json" || break
done
```

## 4. Train each adapter and reload its best checkpoint for validation

All full runs use the default marked-entity prompt, the pinned model revision, rank-16 LoRA, AdamW at `2e-4`, four epochs, and 16 examples per full accumulated update. Training-time validation uses a batch size of 4 and chooses the highest micro-F1 epoch. The standalone validation command reloads the saved adapter and uses a batch size of 2, matching the reported validation comparisons. Report results consistently from the standalone exports.

Define this helper after `littx_python`:

```bash
run_loss_experiment() {
  local name="$1" seed="$2"
  shift 2
  local run_dir="$LITTX_RUNS/${name}-seed${seed}"
  littx_python -m decoder_project.run train \
    --model-id Qwen/Qwen3-8B --revision "$LITTX_REVISION" \
    --seed "$seed" --precision 4bit --epochs 4 --learning-rate 2e-4 \
    --batch-size 2 --eval-batch-size 4 --accumulation 8 \
    --output-dir "$run_dir" "$@" || return
  littx_python -m decoder_project.run eval --run-dir "$run_dir" \
    --split val --batch-size 2 --output "${run_dir}-val.json"
}
```

Run individual commands as wall time permits. Each command trains a fresh adapter. A single objective flag is allowed per run.

```bash
# Standard cross-entropy and its replication
run_loss_experiment ce 42
run_loss_experiment ce 43
run_loss_experiment ce 44

# Conditional class weighting
run_loss_experiment weight1p5 42 --conditional-loss-weight 1.5
run_loss_experiment weight2 42 --conditional-loss-weight 2

# Regularization and imbalance ablations
run_loss_experiment smooth 42 --label-smoothing 0.1
run_loss_experiment focal 42 --focal-gamma 1
run_loss_experiment balanced 42 --balanced-softmax

# Focal replication
run_loss_experiment focal 43 --focal-gamma 1
run_loss_experiment focal 44 --focal-gamma 1
```

Keep the seed-42 comparison settings for each run. Compare the **validation** loss across methods because the training objective changes. For each configuration, the run directory contains:

| Output | Purpose |
|---|---|
| `run.json` | Model revision, training settings, seed, loss parameters, and Balanced Softmax training counts when applicable |
| `val-epoch-*.json` | Per-epoch validation metrics, with ordinary cross-entropy and metrics for raw model probabilities |
| `loss.csv`, `loss.png` | Training objective and validation cross-entropy curves |
| `best.json` and referenced `epoch-*/` | Selected checkpoint and adapter files |
| `best-val-predictions.json` | In-training predictions at the selected epoch |
| `<run-dir>-val.json` | Standalone reloaded validation metrics and predictions, saved next to the run directory |

Use a new run directory if you need to restart training. A saved best adapter can be evaluated after the GPU job ends in a later allocation.

## 5. Rescore Conditional Treatment without retraining

Use the same **unweighted seed-42 validation export** for every multiplier. The command changes the argmax decision by scaling the Conditional score. It retains the original probabilities and model calibration diagnostics in the JSON. It does not load the model. The Singularity wrapper below uses the existing GPU allocation, but any Python environment with the project dependencies can run `rescore` on CPU.

```bash
for multiplier in 1 1.5 2 3 4; do
  littx_python -m decoder_project.run rescore \
    --input "$LITTX_RUNS/ce-seed42-val.json" \
    --conditional-score-multiplier "$multiplier" \
    --output "$LITTX_RUNS/ce-seed42-val-score${multiplier}.json" || break
done
```

On the original validation export, 1× gave **67.81 / 53.21** micro/macro-F1, 2× gave **69.15 / 55.90**, and 4× gave **72.00 / 59.48**. The poster uses the 4× result as a validation-only exploratory finding.

## 6. Reproduce the official test comparisons

Use the selected adapter from step 4. Keep the ordinary argmax for these comparisons. The unweighted seed-42 result is the primary test comparison and the weighted results are follow-ups.

```bash
for method in ce weight1p5 weight2; do
  run_dir="$LITTX_RUNS/${method}-seed42"
  littx_python -m decoder_project.run eval --run-dir "$run_dir" \
    --split test --batch-size 2 --output "${run_dir}-test.json" || break
done
```

Existing checkpoints from the original runs can also be evaluated by passing `runs/qwen3-lora`, `runs/qwen3-lora-conditional-weight1p5`, or `runs/qwen3-lora-conditional-weight2` directly to `--run-dir`. The poster's training-objective comparison for smoothing, focal, and Balanced Softmax is on validation. Treat any additional evaluation on the already inspected official test split as exploratory.

## 7. Inspect and report the results

The CLI prints F1 as a fraction. Multiply by 100 to match the poster and the LitTx paper. The optional `jq` commands below run on the host without loading a model. The confusion matrix uses gold rows and predicted columns in `label_order`.

```bash
jq '.metrics | {micro_f1, macro_f1, loss, model_calibration, per_class}' \
  "$LITTX_RUNS"/{ce,focal}-seed{42,43,44}-val.json

jq '.metrics | {label_order, confusion_matrix, per_class}' \
  "$LITTX_RUNS"/{ce,focal}-seed44-val.json
```

For the seed comparison, report each pair of reloaded validation scores and the descriptive mean over all three seeds. For the validation-loss figure, use `val_loss` from the seed-42 `loss.csv` files for smoothing, focal, and Balanced Softmax. For the test table and the interpretation of Conditional false positives, see the [poster content document](LitTx_Qwen3_Poster_Content.docx). Training can vary with package versions, CUDA kernels, and hardware even at the same seed. Preserve `run.json`, `environment.txt`, the evaluation JSONs, and the model revision with your results.

## 8. Extend Qwen training to measure late overfitting

Start with the unweighted seed-42 configuration used for the headline Qwen test result. Keep the revision, seed, learning rate, batch settings, and split fixed. Train from the same base model in a fresh directory. This reproduces the first four epochs as closely as the environment permits and extends the trajectory to eight. A run warm-started from the previous best adapter would have a different optimizer state and would skip the intervening parameter updates.

```bash
qwen_long_run="$LITTX_RUNS/qwen3-ce-seed42-8ep"
littx_python -m decoder_project.run train --model-id Qwen/Qwen3-8B \
  --revision "$LITTX_REVISION" --precision 4bit --seed 42 \
  --epochs 8 --learning-rate 2e-4 --batch-size 2 --eval-batch-size 4 \
  --accumulation 8 --save-every-epoch --output-dir "$qwen_long_run"
```

Compare validation cross-entropy, micro-F1, and Conditional Treatment F1 over all eight epochs. A falling training loss paired with rising validation loss or declining validation F1 is evidence of late deterioration in this run. A later recovery is also informative. Use `loss.csv` and `val-epoch-*.json` for the trajectory. The optional `--save-every-epoch` retains all eight adapters for standalone evaluation. Budget extra disk space for them. It still writes `best.json` using validation micro-F1.

Run the following after training. These evaluations let you compare the best and last checkpoints with the same standalone batch size.

```bash
littx_python -m decoder_project.run eval --run-dir "$qwen_long_run" \
  --split val --batch-size 2 --output "${qwen_long_run}-best-val.json"

littx_python -m decoder_project.run eval --run-dir "$qwen_long_run" \
  --checkpoint-epoch 8 --split val --batch-size 2 \
  --output "${qwen_long_run}-epoch8-val.json"
```

If time permits, repeat the extended run with seed 42 and `--focal-gamma 1` in a different output directory. That compares the two trajectories at a matched seed. Cross-entropy and focal validation rankings differed across the previous seeds, so avoid choosing the objective based on whichever single run had the smallest loss spike. Keep the official test split for the already established comparison or a separately labeled exploratory evaluation of a checkpoint fixed on validation.

## 9. Add BioBART-v2-large as an encoder–decoder comparison

[BioBART-v2-large](https://huggingface.co/GanjinZero/biobart-v2-large) is a 12-layer encoder and 12-layer decoder with additional pretraining on biomedical text. This is a domain-matched alternative to the paper's T5 model. The encoder reads the marked sentence, task instruction, and four options. The decoder scores the same A–D choices after its start and beginning-of-sequence tokens. The target answer is supplied only to the loss. We use the official splits, the same class mapping and metrics, and unweighted cross-entropy for the main comparison. See the [BioBART repository](https://github.com/GanjinZero/BioBART).

Use the existing Singularity setup. Pass `--precision full` for BF16 base weights on the Cheaha A100 with rank-16 LoRA. The base weights stay frozen. This setting skips 4-bit quantization. The comparison with Qwen reflects both a model change and a base-weight precision change.

### Smoke test and pin the revision

```bash
BIOBART_MODEL=GanjinZero/biobart-v2-large
littx_python -m decoder_project.run train --model-id "$BIOBART_MODEL" \
  --precision full --epochs 1 --limit 8 --batch-size 1 --eval-batch-size 1 \
  --output-dir "$LITTX_RUNS/biobart-v2-smoke"
```

After the smoke test passes, read the resolved Hugging Face revision from the run metadata.

```bash
BIOBART_REVISION="$(littx_python -c 'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["revision"] or "")' \
  "$LITTX_RUNS/biobart-v2-smoke/run.json")"
: "${BIOBART_REVISION:?The smoke run must record a resolved Hugging Face revision}"
biobart_args=(--model-id "$BIOBART_MODEL" --revision "$BIOBART_REVISION" --precision full)
```

For an offline snapshot, skip the revision lookup block and instead set `biobart_args=(--model-id /littx-env/path/to/pinned-snapshot --precision full)` with your actual container-visible path. Use that same snapshot for smoke testing, frozen evaluation, training, and adapter reload.

### Frozen validation, fine-tuning, and reloaded validation

BioBART is a pretrained denoising model, so the frozen run measures how much the common prompt and choice-scoring interface can elicit before adaptation.

```bash
littx_python -m decoder_project.run eval "${biobart_args[@]}" \
  --split val --batch-size 2 --output "$LITTX_RUNS/biobart-v2-frozen-val.json"

biobart_run="$LITTX_RUNS/biobart-v2-lora-seed42"
littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --epochs 4 --learning-rate 2e-4 --batch-size 2 \
  --eval-batch-size 4 --accumulation 8 --output-dir "$biobart_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --split val --batch-size 2 --output "${biobart_run}-val.json"
```

### Test the frozen and selected models

Run the test commands after fixing the training and checkpoint selection protocol on validation.

```bash
littx_python -m decoder_project.run eval "${biobart_args[@]}" \
  --split test --batch-size 2 --output "$LITTX_RUNS/biobart-v2-frozen-test.json"

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --split test --batch-size 2 --output "${biobart_run}-test.json"
```

The JSONs use the same fields and label order as the Qwen exports and record the base model, revision, precision, and whether an adapter was loaded. Report this as an exploratory architecture comparison because the official test split has already been inspected in the Qwen experiments.
