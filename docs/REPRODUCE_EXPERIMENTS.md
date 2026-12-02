# Reproduce the Qwen3-8B and BioBART LitTx experiments

This guide reproduces the experiments in [the poster content document](LitTx_Qwen3_Poster_Content.docx). All runs use the official four-way task and the original LitTx splits.

- **Qwen3-8B** is an 8B-parameter causal decoder. We disable thinking, use its chat template, and score the next token over choices A–D. Fine-tuning uses rank-16 QLoRA with a 4-bit NF4 backbone. [Model card](https://huggingface.co/Qwen/Qwen3-8B)
- **BioBART-v2-large** is a biomedical BART model with a 12-layer encoder and a 12-layer decoder. The encoder reads the marked sentence and options. The decoder scores the same four choices using a fixed start prefix. Fine-tuning uses rank-16 LoRA and BF16 base weights on the Cheaha A100. [Model card](https://huggingface.co/GanjinZero/biobart-v2-large) · [Upstream project](https://github.com/GanjinZero/BioBART)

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

These four-epoch Qwen runs use the default marked-entity prompt, the pinned model revision, rank-16 LoRA, AdamW at `2e-4`, four epochs, and 16 examples per full accumulated update. Training-time validation uses a batch size of 4 and chooses the highest micro-F1 epoch. The standalone validation command reloads the saved adapter and uses a batch size of 2, matching the reported validation comparisons. Report results consistently from the standalone exports.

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

The Qwen weighting runs emphasize gold **Conditional Treatment** examples because the class has 115 training examples compared with 287 Treats and 295 Other, and the unweighted Qwen adapter recovered only 29 of the 71 Conditional test examples. Weight 1.5 tests a moderate increase in emphasis. Weight 2 tests a stronger increase and its precision cost. Each other class keeps weight 1. Validation and test use the original argmax and unweighted cross-entropy.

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

## 6. Reproduce the official Qwen test comparisons

Use the selected adapter from step 4. Keep the ordinary argmax for these comparisons. The unweighted seed-42 result is the primary comparison. The weighted and loss-ablation evaluations use the same seed for an exploratory comparison. Label smoothing, focal loss, and Balanced Softmax selected epochs 4, 3, and 3, respectively, by validation micro-F1.

```bash
for method in ce weight1p5 weight2 smooth focal balanced; do
  run_dir="$LITTX_RUNS/${method}-seed42"
  littx_python -m decoder_project.run eval --run-dir "$run_dir" \
    --split test --batch-size 2 --output "${run_dir}-test.json" || break
done
```

Existing checkpoints from the original runs can also be evaluated by passing `runs/qwen3-lora`, `runs/qwen3-lora-conditional-weight1p5`, or `runs/qwen3-lora-conditional-weight2` directly to `--run-dir`. For the original smoothing, focal, and Balanced Softmax runs, use `runs/qwen3-smooth-seed42`, `runs/qwen3-focal-seed42`, and `runs/qwen3-balanced-seed42`, respectively. Keep the three-seed replication results in the validation comparison.

## 7. Inspect and report the results

The CLI prints F1 as a fraction. Multiply by 100 to match the poster and the LitTx paper. The optional `jq` commands below run on the host without loading a model. The confusion matrix uses gold rows and predicted columns in `label_order`.

```bash
jq '.metrics | {micro_f1, macro_f1, loss, model_calibration, per_class}' \
  "$LITTX_RUNS"/{ce,focal}-seed{42,43,44}-val.json

jq '.metrics | {label_order, confusion_matrix, per_class}' \
  "$LITTX_RUNS"/{ce,focal}-seed44-val.json
```

The following extracts the paper-style F1 columns from the nine test exports after you have run sections 6 and 9. The scores are multiplied by 100.

```bash
jq '.metrics | {
  split, model_id, adapter,
  f1: ([.per_class.treats.f1, .per_class.conditional_treatment.f1,
        .per_class.negative_treatment.f1, .micro_f1, .macro_f1] | map(. * 100))
}' "$LITTX_RUNS"/{frozen,ce-seed42,weight1p5-seed42,weight2-seed42,smooth-seed42,focal-seed42,balanced-seed42,biobart-v2-frozen,biobart-v2-unweighted-epoch8}-test.json
```

### Reference test results

The table follows Table 3 of the LitTx paper and uses F1 on the 0–100 scale. Other stays in the four-way prediction task. Its F1 is available in the JSON, while the published micro-F1 and macro-F1 aggregate only the three named relations. The nine project rows come from test exports on the same 422 examples. Focal recorded the highest macro-F1 in the seed-42 test comparison (70.30). Unweighted Qwen had the highest micro-F1 (70.02).

| Model or training objective | Treats | Conditional Treatment | Negative Treatment | Micro-F1 | Macro-F1 |
|:---|---:|---:|---:|---:|---:|
| Published PURE–BiomedBERT | 67.90 | 56.90 | 33.30 | 64.10 | 52.70 |
| Published T5-3B | 70.20 | 53.00 | 40.00 | 64.70 | 54.40 |
| Published Llama-3.1-8B-Instruct | 72.10 | 60.10 | 75.00 | 67.80 | 69.10 |
| Frozen Qwen3-8B | 58.02 | 9.41 | 18.18 | 49.11 | 28.54 |
| Qwen3-8B + QLoRA, unweighted | 75.39 | 53.70 | 75.00 | 70.02 | 68.03 |
| Qwen3-8B + QLoRA, 1.5× Conditional weight | 70.59 | 60.93 | 75.00 | 67.53 | 68.84 |
| Qwen3-8B + QLoRA, 2× Conditional weight | 71.03 | 64.67 | 66.67 | 68.67 | 67.46 |
| Qwen3-8B + QLoRA, label smoothing (0.1) | 72.26 | 54.69 | 75.00 | 67.26 | 67.32 |
| Qwen3-8B + QLoRA, focal loss (γ = 1) | 73.05 | 62.86 | 75.00 | 69.77 | 70.30 |
| Qwen3-8B + QLoRA, Balanced Softmax | 72.66 | 63.38 | 50.00 | 69.07 | 62.01 |
| Frozen BioBART-v2-large | 21.76 | 0.00 | 0.00 | 16.56 | 7.25 |
| BioBART-v2-large + LoRA, unweighted (epoch 8) | 65.35 | 60.56 | 0.00 | 63.25 | 41.97 |

For the seed comparison, report each pair of reloaded validation scores and the descriptive mean over all three seeds. For the validation-loss figure, use `val_loss` from the seed-42 `loss.csv` files for smoothing, focal, and Balanced Softmax. For the test table and the interpretation of Conditional false positives, see the [poster content document](LitTx_Qwen3_Poster_Content.docx). Training can vary with package versions, CUDA kernels, and hardware even at the same seed. Preserve `run.json`, `environment.txt`, the evaluation JSONs, and the model revision with your results.

## 8. Reproduce the longer Qwen diagnostic

The 20-epoch seed-42 diagnostic starts from the pinned base model, with uninterrupted AdamW state. It uses a separate output directory from the four-epoch run that supplies the reported Qwen test row.

```bash
qwen_long_run="$LITTX_RUNS/qwen3-ce-seed42-20ep"
littx_python -m decoder_project.run train --model-id Qwen/Qwen3-8B \
  --revision "$LITTX_REVISION" --precision 4bit --seed 42 \
  --epochs 20 --learning-rate 2e-4 --batch-size 2 --eval-batch-size 4 \
  --accumulation 8 --output-dir "$qwen_long_run"
```

Use `loss.csv` and `val-epoch-*.json` to compare the trajectory across epochs. The reported run reached its minimum validation loss at epoch 3 and its best in-training validation micro-F1 at epoch 14. If you need to reload a later epoch that was not selected, pass `--save-every-epoch` at training time and `--checkpoint-epoch N` when evaluating.

## 9. Reproduce the BioBART comparison

Use the same Singularity setup. The model and revision below match the two BioBART test exports. Pass `--precision full` to use BF16 base weights on the Cheaha A100. The base stays frozen during LoRA training. For an offline snapshot, replace the model ID with its container-visible path and omit `--revision`. Use the same pinned snapshot for all steps.

```bash
BIOBART_MODEL=GanjinZero/biobart-v2-large
BIOBART_REVISION=bea4271e90b92356548f5e34eb694376c1db0cc3
biobart_args=(--model-id "$BIOBART_MODEL" --revision "$BIOBART_REVISION" --precision full)
```

### Frozen validation and test

```bash
for split in val test; do
  littx_python -m decoder_project.run eval "${biobart_args[@]}" \
    --split "$split" --batch-size 2 --output "$LITTX_RUNS/biobart-v2-frozen-${split}.json" || break
done
```

### Longer unweighted run used in the test table

The four-epoch pilot improved through epoch 4, so the longer run increased the cap to 12 and used three-epoch patience on validation micro-F1. The reported training stopped at epoch 11 and selected epoch 8. The standalone epoch-8 validation score was **69.48 / 45.54** micro/macro-F1.

```bash
biobart_run="$LITTX_RUNS/biobart-v2-long-seed42-12ep"
littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --epochs 12 --early-stopping-patience 3 --learning-rate 2e-4 \
  --batch-size 2 --eval-batch-size 4 --accumulation 8 --output-dir "$biobart_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --split val --batch-size 2 --output "${biobart_run}-val.json"

littx_python -m decoder_project.run eval --run-dir "$biobart_run" \
  --checkpoint-epoch 8 --split test --batch-size 2 \
  --output "$LITTX_RUNS/biobart-v2-unweighted-epoch8-test.json"
```

The test command explicitly selects epoch 8 to document the reported checkpoint. If a fresh run selects a different epoch, use its validation-selected checkpoint by omitting `--checkpoint-epoch`, and give the new export a distinct filename that identifies the selected epoch. For the original four-epoch pilot, use `--epochs 4`, omit the patience flag, and use a separate directory.

### Negative Treatment weighting ablation

The initial BioBART adapter made zero Negative Treatment predictions on validation. This was the rarest label, with eight training examples and four validation examples. Give its gold examples weight 2 to test whether the model recovers missed rare relations. The other classes retain weight 1. The original argmax and unweighted validation cross-entropy keep evaluation comparable.

```bash
biobart_weighted_run="$LITTX_RUNS/biobart-v2-negative-weight2-seed42-12ep"
littx_python -m decoder_project.run train "${biobart_args[@]}" \
  --seed 42 --epochs 12 --early-stopping-patience 3 --learning-rate 2e-4 \
  --batch-size 2 --eval-batch-size 4 --accumulation 8 \
  --negative-loss-weight 2 --output-dir "$biobart_weighted_run"

littx_python -m decoder_project.run eval --run-dir "$biobart_weighted_run" \
  --split val --batch-size 2 --output "${biobart_weighted_run}-val.json"
```

The reported weighted run stopped at epoch 9 and selected epoch 6. It reached **69.91 / 45.48** validation micro/macro-F1, with zero Negative Treatment true positives and one false positive. The official test table includes the frozen and longer unweighted BioBART exports. This weighting result is a validation comparison.
