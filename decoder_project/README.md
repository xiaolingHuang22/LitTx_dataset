# LitTx relation classification with Qwen3

This experiment uses the annotated therapy and condition spans to predict one relation per sentence. The default model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), a decoder-only language model in the same size class as the paper’s Llama-3.1-8B-Instruct.

## Method

- Mark both entity spans using LitTx’s inclusive token offsets. Present the marked sentence and four choices in Qwen’s chat template with thinking disabled. The choices represent Treats, Conditional Treatment, Negative Treatment, and Other. Their definitions follow the repository’s annotation guide.
- Compare frozen Qwen with the fine-tuned model using the same prompt. Each prediction is the highest-scoring next token among the four choices. The reported probabilities are the softmax over these choices.
- Apply LoRA to the frozen model’s linear projection layers. The default uses NF4 4-bit weights with double quantization, LoRA rank 16, alpha 32, and dropout 0.05. Train with cross-entropy over the four choice logits from the final prompt position. This supervises the answer choice only. Defaults are four epochs, AdamW at `2e-4`, and a batch of two with eight gradient accumulation steps.
- Train on the official 705 training rows and evaluate on all 280 validation rows after each epoch. Keep the checkpoint with the highest validation micro-F1. Ties keep the earlier epoch. Use the official 422 test rows for the final comparison after fixing the model and settings.

## Set up on Cheaha with Singularity

Run from the root of the LitTx checkout. Use the PyTorch CUDA 12.4 **devel** image that passed the smoke test on Cheaha’s A100. The image supplies a newer glibc for bitsandbytes and includes GCC for the NF4 startup check. Use the Python environment inside the container.

### One-time setup

If you already completed the Singularity smoke test, reuse your image, virtual environment, and cache and continue to **Run inside a Slurm GPU allocation**. For a new setup, run these commands on a network-enabled Cheaha node. If necessary, use `module spider singularity` to find the module for your session. Choose a directory on shared storage with room for the image and model cache.

```bash
export LITTX_CONTAINER_DIR="$HOME/littx-container"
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

### Run inside a Slurm GPU allocation

From the checkout root, define `littx_python` in each new shell or Slurm job script. Use the same shared directory as in setup.

```bash
export LITTX_CONTAINER_DIR="$HOME/littx-container"

littx_python() {
  singularity exec --cleanenv --nv \
    --env "HF_HOME=/littx-env/hf-cache,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Run inside your Slurm GPU allocation},CC=/usr/bin/gcc" \
    --bind "$LITTX_CONTAINER_DIR:/littx-env,$PWD:/project" \
    --pwd /project "$LITTX_CONTAINER_DIR/pytorch-cu124-devel.sif" \
    /littx-env/venv-devel/bin/python "$@"
}

littx_python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

Use `littx_python` for the smoke test, training, and evaluation commands below. The function passes Slurm’s GPU selection through to the container, and outputs under `runs/` are written to the host checkout. If the compute node has no network access, populate the shared Hugging Face cache in advance. For a local snapshot, pass its container path under `/littx-env` or `/project` with `--model-id`.

Four CPUs with 8 GB per CPU provide 32 GB of host RAM. Check GPU memory separately with `nvidia-smi`. Use your smoke-test timing and remaining wall time to plan full training. Training saves the best adapter after each improving epoch. A fresh training command starts a new run, and evaluation can load the saved adapter in a later allocation.

## Alternative setup for a lab server

Run these commands from the repository root in an interactive or batch job with one CUDA GPU allocated. Use the Python and CUDA modules available on your server. On a lab server, set `CUDA_VISIBLE_DEVICES` to the GPU assigned to you if the scheduler does not set it. The environment needs Python 3.10 or newer and a CUDA-enabled PyTorch build compatible with the driver.

```bash
git clone --branch final-project/decoder-only https://github.com/xiaolingHuang22/LitTx_dataset.git
cd LitTx_dataset
python -m venv .venv
source .venv/bin/activate
# Install a CUDA 12.8 build of PyTorch before the general requirements.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r decoder_project/requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
(cd dataset && python decrypt.py)
```

Training and evaluation select the first visible CUDA GPU automatically and print its name at startup. The default `--precision 4bit` requires CUDA. The optional `--precision full` also prefers CUDA and falls back to CPU if no GPU is visible. Use a tiny local model when testing on CPU.

If you already installed PyTorch with CUDA 13.2 and bitsandbytes reports a missing `libbitsandbytes_cuda132.so`, replace PyTorch in the active environment and refresh the project requirements:

```bash
python -m pip install --upgrade torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r decoder_project/requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

The CUDA version printed by `torch.version.cuda` should be `12.8` for this wheel. The driver’s reported CUDA version in `nvidia-smi` can differ. The startup check runs a small NF4 quantization and dequantization on the selected GPU before loading Qwen. The run directory is created after model and data setup succeeds.

The existing decrypt script reads the supplied encrypted splits and writes `dataset/train.json`, `dataset/dev.json`, and `dataset/test.json`. Keep these files local. You can point the commands below to a different folder containing those filenames with `--data-dir`.

The model is public. By default the first run downloads it from Hugging Face. Set `HF_HOME` to a writable scratch location with space for the full downloaded weights if your home directory has a quota. For an offline compute node, pre-download a model snapshot and pass its local directory via `--model-id`. Keep that directory accessible when reloading an adapter. An optional `--revision` pins a Hugging Face commit. Use the same revision for the frozen and fine-tuned experiments.

For the lab-server environment, define `littx_python() { python "$@"; }` after activating the virtual environment.

## 1. Run a smoke test

```bash
littx_python -m decoder_project.run train --epochs 1 --limit 8 --batch-size 1 \
  --eval-batch-size 1 --output-dir runs/qwen3-cheaha-smoke
```

Skip this step if your smoke test already passed. Use a fresh output directory if you repeat it. This checks model loading, forward and backward passes, validation, and adapter saving on your GPU. The first eight rows of training and validation are used for speed. Use the full splits for reported scores. If training runs out of GPU memory, start with `--batch-size 1 --eval-batch-size 1` and raise `--accumulation` to 16 to keep the effective batch size. If necessary, use `--model-id Qwen/Qwen3-4B` for both frozen and trained runs and record the model change.

### GPU memory during model loading

The command prints free GPU memory before loading. If the traceback stops at `Loading checkpoint shards`, the model ran out of memory before seeing a batch. Check GPU usage from the same server or job with:

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
```

On a shared lab server, select a GPU you are allowed to use that has more free memory. For example, if the available GPU is physical index 1, prefix the smoke command with `CUDA_VISIBLE_DEVICES=1`. It appears to PyTorch as `cuda:0` within that process. On a scheduler-managed job, keep its GPU assignment and request another allocation if needed. Reducing batch size and changing accumulation help with training batches after the checkpoint loads. If your allocation consistently has too little free memory for 8B, try Qwen3-4B on a GPU with sufficient free memory and use the same model for both comparisons.

## 2. Evaluate the frozen model on validation

```bash
littx_python -m decoder_project.run eval --split val --output runs/qwen3-frozen-val.json
```

Add `--batch-size 1` if GPU memory is limited.

## 3. Fine-tune and select the checkpoint

```bash
littx_python -m decoder_project.run train --seed 42 --output-dir runs/qwen3-lora
```

The run folder contains `run.json` with the training settings and resolved model revision when available, validation metrics for each epoch, the saved adapters from improving epochs, and `best.json` identifying the selected adapter. `best-val-predictions.json` contains predictions from that epoch. After each completed epoch, the command prints the mean training loss and ordinary validation cross-entropy, writes both to `loss.csv`, and updates the headless `loss.png` plot. A one-epoch smoke test shows one point per split. Use a new output directory for each experiment. If you use `--revision` for reproducibility, pass the same value to the frozen runs.

## 4. Re-evaluate the selected adapter on validation

```bash
littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora --split val \
  --output runs/qwen3-lora-val.json
```

`--run-dir` reloads the selected adapter and its recorded base model from the training run.

## 5. Evaluate on the held-out test set

After finalizing the settings on validation, run both test comparisons.

```bash
littx_python -m decoder_project.run eval --split test --output runs/qwen3-frozen-test.json
littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora --split test \
  --output runs/qwen3-lora-test.json
```

If you used a different base model or revision, pass the same `--model-id` or `--revision` to the frozen test command. A model evaluated with a local path also needs that path for the frozen command.

## Follow-up experiments for Conditional Treatment

Run each experiment separately to measure its contribution. Keep the original unweighted, unadjusted test result as the primary comparison. Use validation to compare candidates, then record any test result as a follow-up with the settings fixed.

### 1. Adjust the decision rule without retraining

Start with the JSON from standalone evaluation of the original adapter, such as `runs/qwen3-lora-val.json`. Score the same validation examples with a 4× multiplier:

```bash
littx_python -m decoder_project.run rescore --input runs/qwen3-lora-val.json \
  --conditional-score-multiplier 4 --output runs/qwen3-lora-val-score4.json
```

The command multiplies only the Conditional Treatment probability when choosing the prediction. This is equivalent to adding `log(4)` to its logit before the argmax. It recomputes the confusion matrix and F1 from the new predictions. The JSON retains the original model probabilities and cross-entropy, and records the multiplier and input file. Use 1 to reproduce the original decision rule or 2 to try the smaller validation adjustment. Rescoring only reads JSON and needs no model, GPU, or decrypted data. In an environment with the project dependencies, you can run it with `python` in place of `littx_python` to avoid the GPU allocation.

Once you have fixed the multiplier using validation, apply it once to the original test evaluation JSON:

```bash
littx_python -m decoder_project.run rescore --input runs/qwen3-lora-test.json \
  --conditional-score-multiplier 4 --output runs/qwen3-lora-test-score4.json
```

### 2. Weight Conditional Treatment examples during training

Use the same base model, revision, precision, seed, split, and training settings as the original run. If your original run used a specific model revision, pass it with `--revision`. With the defaults used in this guide, run:

```bash
littx_python -m decoder_project.run train --seed 42 --conditional-loss-weight 2 \
  --output-dir runs/qwen3-lora-conditional-weight2

littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora-conditional-weight2 \
  --split val --output runs/qwen3-lora-conditional-weight2-val.json
```

Each Conditional Treatment example contributes twice the weight to training cross-entropy. Each other example has weight 1. The run records the chosen weight in `run.json` and logs weighted training loss alongside unweighted validation loss. The best checkpoint is still selected by validation micro-F1 with the original argmax. Compare per-class precision and recall, especially for Conditional Treatment, alongside aggregate F1.

If you carry this run forward after validation, test it with the original decision rule so the result isolates the training change:

```bash
littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora-conditional-weight2 \
  --split test --output runs/qwen3-lora-conditional-weight2-test.json
```

### Observed results and a smaller training weight

All three Qwen3-8B runs used 4-bit QLoRA and selected epoch 3 by validation micro-F1. Test scores are on the 0–100 scale.

| Training loss | Micro-F1 | Macro-F1 | Conditional precision | Conditional recall | Conditional F1 |
|---|---:|---:|---:|---:|---:|
| Unweighted | 70.02 | 68.03 | 78.38 | 40.85 | 53.70 |
| Conditional weight 1.5 | 67.53 | 68.84 | 57.50 | 64.79 | 60.93 |
| Conditional weight 2 | 68.67 | 67.46 | 56.25 | 76.06 | 64.67 |

Weight 2 increased correct Conditional Treatment predictions from 29 to 54 out of 71. It also increased false positives for that class from 8 to 42, including 26 gold Treats examples compared with 2 before weighting. Keep the unweighted adapter as the main result for aggregate F1. Report weight 2 as a higher-recall follow-up. The table covers the training-weight experiment. Decision-rule rescoring is a separate experiment.

To reproduce **weight 1.5**, run the commands below. Use the same seed, model revision, precision, and checkpoint selection rule. Compare the reloaded adapter against the original unweighted validation run using the same evaluation batch size and the original argmax.

```bash
littx_python -m decoder_project.run train --seed 42 --conditional-loss-weight 1.5 \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --output-dir runs/qwen3-lora-conditional-weight1p5

littx_python -m decoder_project.run eval --run-dir runs/qwen3-lora-conditional-weight1p5 \
  --split val --output runs/qwen3-lora-conditional-weight1p5-val.json
```

Carry the candidate forward only if Conditional Treatment F1 improves without lowering validation micro-F1 relative to the unweighted run. The test split has already been inspected, so record any further test score as exploratory and keep the original headline comparison.

## Compare training objectives on Cheaha

Use the same Qwen3-8B revision, 4-bit precision, train/validation split, seed, optimizer settings, and four-epoch budget. The three new objectives are alternatives to class-weighted cross-entropy. Pass one objective flag per run. Validation still uses ordinary cross-entropy and the original argmax. Checkpoints are still selected by validation micro-F1.

| Experiment | Hypothesis | Training objective |
|---|---|---|
| Label smoothing | Softer targets may reduce overconfident mistakes late in training. | Mix the gold target with a uniform distribution over all four choices at strength 0.1. |
| Focal loss | Reducing the contribution of easy examples may help hard distinctions such as Treats versus Conditional Treatment. | Multiply each example's cross-entropy by `(1 - p_gold)^gamma` with gamma 1 and all class weights equal. |
| Balanced Softmax | A correction based on class frequency may address imbalance without weighting individual examples. | Add `log(train_class_count + 1)` to each class logit in training cross-entropy. The counts come from the training split, and the extra count keeps the correction defined for limited smoke runs. |

The objectives follow [label smoothing](https://arxiv.org/abs/1512.00567), [focal loss](https://arxiv.org/abs/1708.02002), and [Balanced Softmax](https://arxiv.org/abs/2007.10740).

Run this from the checkout root after defining `littx_python`. Use a fresh output directory per run. Execute the experiment calls one at a time, starting with label smoothing, and check remaining wall time before launching the next run. The function trains and reloads the best adapter for standalone validation in each run.

```bash
run_loss_experiment() {
  local name="$1" seed="$2"
  shift 2
  local run_dir="runs/qwen3-${name}-seed${seed}"
  littx_python -m decoder_project.run train \
    --seed "$seed" --model-id Qwen/Qwen3-8B \
    --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --precision 4bit --epochs 4 --learning-rate 2e-4 \
    --batch-size 2 --eval-batch-size 4 --accumulation 8 \
    --output-dir "$run_dir" "$@" || return
  littx_python -m decoder_project.run eval --run-dir "$run_dir" \
    --split val --batch-size 2 --output "${run_dir}-val.json"
}

run_loss_experiment smooth 42 --label-smoothing 0.1
run_loss_experiment focal 42 --focal-gamma 1
run_loss_experiment balanced 42 --balanced-softmax
```

Use the existing unweighted and weighted runs as seed-42 controls when their recorded settings match. For a second-seed check, run the unweighted control and the candidate selected on seed-42 validation at seed 43. For example, if label smoothing is selected:

```bash
run_loss_experiment ce 43
run_loss_experiment smooth 43 --label-smoothing 0.1
```

Compare reloaded validation micro-F1 first. Track macro-F1, Conditional Treatment precision and recall, and per-class support. Compare **validation** curves across objectives because the meaning and scale of training loss differ. Each new evaluation also records multiclass Brier score (the mean sum of squared probability errors across all four choices) and top-label expected calibration error (ECE, using 10 equal-width confidence bins) under `metrics.model_calibration`. Lower values indicate smaller probability errors or confidence gaps. ECE is sensitive to binning and to the small validation set, so read it alongside validation cross-entropy, Brier score, and F1. Re-evaluate the original adapter with the updated code if its saved JSON predates these diagnostics.

Record both seeds if you run the replication, including runs that do not improve. For additional test evaluation, fix the objective and settings on validation first, then use the standard held-out test command with the chosen run directory. Label new test comparisons exploratory because the official test set has already been inspected.

## Continue an existing Qwen run

Use the original run directory on Cheaha after defining `littx_python`. The following command loads the original best unweighted adapter and trains it for four additional epochs using the settings in its `run.json`. Use one training job per run directory.

```bash
qwen_run=runs/qwen3-lora
littx_python -m decoder_project.run continue --run-dir "$qwen_run" \
  --additional-epochs 4
```

The original checkpoints saved adapter weights. AdamW moments and the training RNG state were never saved, so this is a **warm-start continuation with fresh AdamW**. It tests how much the saved adapter can learn or overfit with further updates. For example, if your best adapter was epoch 3 and the original run logged through epoch 4, the new records are numbered 5–8 for storage, and their trajectory starts from the epoch-3 adapter. Use `--checkpoint-epoch N` with the continuation command to start from another saved adapter. The command prints its source checkpoint and the new epoch range. If you used a custom dataset location, supply the same `--data-dir`.

The command keeps the original `run.json`, `best.json`, and loss plot. It appends new `val-epoch-*.json` files and saves each continued adapter. The continuation writes its own `continuation-<first-epoch>-run.json`, best checkpoint record, and loss CSV and PNG. Compare the warm-start validation trajectory with the original best checkpoint. Report rising ordinary validation cross-entropy alongside changes in micro-F1 and Conditional Treatment F1.

To reload a continued adapter, pass its epoch number explicitly. For the example starting at record 5, this evaluates the best checkpoint from that continuation. Set `first_epoch` to the first number printed by your command.

```bash
first_epoch=5
best_epoch=$(littx_python -c 'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["epoch"])' \
  "$qwen_run/continuation-${first_epoch}-best.json")

littx_python -m decoder_project.run eval --run-dir "$qwen_run" \
  --checkpoint-epoch "$best_epoch" --split val \
  --output "$qwen_run/continuation-${first_epoch}-best-reloaded-val.json"
```

Use the same evaluation command with the last recorded epoch to measure the change from the best continued checkpoint. Omitting `--checkpoint-epoch` still selects the original best adapter. You can likewise warm-start the focal run using its original directory, such as `runs/qwen3-focal-seed42`, to preserve the focal settings from its metadata.

## Run the BioBART encoder–decoder comparison

[BioBART-v2-large](https://huggingface.co/GanjinZero/biobart-v2-large) uses the same LitTx splits and A–D choice scoring. Use the existing Singularity environment and Hugging Face cache. With `--precision full` on the A100, the model uses BF16 base weights and trains LoRA adapters. BioBART has its own adapter directory because its weights are incompatible with the Qwen adapter.

Start with frozen validation. This also verifies model loading and tokenization. If you already have this result, reuse that JSON.

```bash
biobart_model=GanjinZero/biobart-v2-large
biobart_run=runs/biobart-v2-lora-seed42

littx_python -m decoder_project.run eval --model-id "$biobart_model" \
  --precision full --split val --output runs/biobart-v2-frozen-val.json
```

Pin the revision recorded in the frozen evaluation, then train and reload the selected BioBART adapter. If the adapter already exists, skip the training line and use its existing directory.

```bash
biobart_revision=$(littx_python -c 'import json; from pathlib import Path; print(json.loads(Path("runs/biobart-v2-frozen-val.json").read_text())["metrics"]["revision"] or "")')
: "${biobart_revision:?The frozen evaluation must record a resolved Hugging Face revision}"
biobart_args=(--model-id "$biobart_model" --revision "$biobart_revision" --precision full)

littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --output-dir "$biobart_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --split val --output "${biobart_run}-val.json"
```

Once the checkpoint is fixed on validation, run the exploratory test comparison:

```bash
littx_python -m decoder_project.run eval "${biobart_args[@]}" \
  --split test --output runs/biobart-v2-frozen-test.json

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --split test --output "${biobart_run}-test.json"
```

### Run longer BioBART training

In the four-epoch BioBART run, epoch 4 had the lowest validation cross-entropy (0.8267) and highest validation micro-F1 (65.02 on the 0–100 scale). This gives a reason to extend the run. Four epochs of improvement leave open whether performance later plateaus or declines.

For uninterrupted training, start a fresh adapter using the same pinned `biobart_args` from above. Set the epoch cap to suit the GPU allocation. The optional patience flag below stops after three completed epochs without a higher validation micro-F1. Omit it to run exactly the specified number of epochs. The best checkpoint still comes from validation micro-F1.

```bash
biobart_epochs=12
biobart_long_run="runs/biobart-v2-long-seed42-${biobart_epochs}ep"

littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --epochs "$biobart_epochs" --early-stopping-patience 3 \
  --output-dir "$biobart_long_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_long_run" \
  --split val --output "${biobart_long_run}-val.json"
```

For an in-place follow-up instead, warm-start the existing four-epoch adapter. The following can write up to eight additional epochs, starting from the saved epoch-4 weights. It starts a new AdamW optimizer and writes a separate continuation curve and best-checkpoint record. Standalone evaluation of a continued checkpoint uses `eval --checkpoint-epoch N` as in the [Qwen continuation instructions](#continue-an-existing-qwen-run).

```bash
littx_python -m decoder_project.run continue --run-dir runs/biobart-v2-lora-seed42 \
  --checkpoint-epoch 4 --additional-epochs 8 --early-stopping-patience 3
```

### Try weighting Negative Treatment

The epoch-4 validation confusion matrix contains zero Negative Treatment predictions. That class has eight training examples and four validation examples. As a separate ablation after the longer unweighted run, double its training cross-entropy weight and keep the other settings fixed. This doubles the relative weight of each gold Negative Treatment example. Validation and test still use the original argmax and unweighted cross-entropy.

```bash
biobart_weighted_run="runs/biobart-v2-negative-weight2-seed42-${biobart_epochs}ep"

littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --epochs "$biobart_epochs" --early-stopping-patience 3 \
  --negative-loss-weight 2 --output-dir "$biobart_weighted_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_weighted_run" \
  --split val --output "${biobart_weighted_run}-val.json"
```

Check validation micro-F1 and report the Negative Treatment true positives and false positives alongside its precision and recall. With four validation positives, macro-F1 can move sharply on a single example. Fix the checkpoint and settings on validation before running the exploratory test evaluation.

## Compare results

Each evaluation JSON contains the aggregate and per-class metrics, confusion matrix (gold rows, predicted columns), and one prediction with the four choice probabilities per LitTx ID. Scores are fractions. Multiply by 100 for comparison with the paper.

The primary metric is four-way **micro-F1 over Treats, Conditional Treatment, and Negative Treatment**. Macro-F1 averages those three classes. Keep Other examples in evaluation so predictions to and from Other still count as errors for the scored classes. The published Llama baseline is **67.8 micro-F1 / 69.1 macro-F1**. Report per-class support alongside F1, especially for the four Negative Treatment examples on the test split. Use the same splits and scoring convention for the UltraBERT run.
