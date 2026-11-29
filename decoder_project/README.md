# LitTx relation classification with Qwen3

This experiment uses the annotated therapy and condition spans to predict one relation per sentence. The default model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), a decoder-only language model in the same size class as the paper’s Llama-3.1-8B-Instruct.

## Method

- Mark both entity spans using LitTx’s inclusive token offsets. Present the marked sentence and four choices in Qwen’s chat template with thinking disabled. The choices represent Treats, Conditional Treatment, Negative Treatment, and Other. Their definitions follow the repository’s annotation guide.
- Compare frozen Qwen with the fine-tuned model using the same prompt. Each prediction is the highest-scoring next token among the four choices. The reported probabilities are the softmax over these choices.
- Apply LoRA to the frozen model’s linear projection layers. The default uses NF4 4-bit weights with double quantization, LoRA rank 16, alpha 32, and dropout 0.05. Train with cross-entropy over the four choice logits from the final prompt position. This supervises the answer choice only. Defaults are four epochs, AdamW at `2e-4`, and a batch of two with eight gradient accumulation steps.
- Train on the official 705 training rows and evaluate on all 280 validation rows after each epoch. Keep the checkpoint with the highest validation micro-F1. Ties keep the earlier epoch. Use the official 422 test rows for the final comparison after fixing the model and settings.

## Set up on Cheaha with Conda

From the repository root, use a writable Conda environment with Python 3.12. If `littx` already uses Python 3.12, reuse it. Otherwise, create a separate environment so the original stays available.

```bash
# For a fresh environment only
conda create -n littx-cheaha python=3.12 pip
conda activate littx-cheaha
# Or run "conda activate littx" to use your existing Python 3.12 environment.
python -c 'import os,sys,sysconfig; p=sysconfig.get_path("purelib"); print(sys.executable,sys.version,p); assert sys.prefix == os.environ.get("CONDA_PREFIX") and os.access(p,os.W_OK)'
python -m pip --version
uname -m
```

If pip says it is defaulting to a user installation, resolve the environment path or permissions before installing. That message and the wheel lookup failure are separate clues. Wheel selection also depends on the Python version, architecture, platform tags, and access to the package index.

For an x86-64 Cheaha node, try the published PyTorch 2.6.0 CUDA 12.4 wheel from the official index. It uses a Linux x86-64 wheel tag for Python 3.12. Use a driver that supports this CUDA build and verify CUDA inside the GPU allocation.

```bash
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r decoder_project/requirements.txt
python -m pip check
(cd dataset && python decrypt.py)
```

If the install still reports no matching distribution, check `python -m pip debug --verbose` for supported wheel tags and check whether the PyTorch index is reachable. If downloads are unavailable on the compute node, install into the same shared Conda environment from a Cheaha node that can reach the index, then activate it again inside your GPU allocation.

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Keep Slurm’s GPU assignment. The 4 CPUs and 8 GB per CPU give 32 GB of host RAM. GPU memory depends on the assigned card and appears in `nvidia-smi`. Put the Hugging Face cache in writable scratch if your home quota is small, and keep the run directory on persistent storage. Conda setup and model downloads can be done before the timed GPU session if you have access to the same filesystem and a network-enabled node.

Run the eight-example smoke test below first. Use its timing and the time remaining in the six-hour allocation to decide whether to start the full run or request another job. Training saves the best adapter after each improving epoch. A new training command starts fresh, while evaluation can reuse an adapter saved in a prior allocation through `--run-dir`.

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

## 1. Run a smoke test

```bash
python -m decoder_project.run train --epochs 1 --limit 8 --batch-size 1 \
  --eval-batch-size 1 --output-dir runs/qwen3-smoke
```

This checks model loading, forward and backward passes, validation, and adapter saving on your GPU. The first eight rows of training and validation are used for speed. Use the full splits for reported scores. If training runs out of GPU memory, start with `--batch-size 1 --eval-batch-size 1` and raise `--accumulation` to 16 to keep the effective batch size. If necessary, use `--model-id Qwen/Qwen3-4B` for both frozen and trained runs and record the model change.

### GPU memory during model loading

The command prints free GPU memory before loading. If the traceback stops at `Loading checkpoint shards`, the model ran out of memory before seeing a batch. Check GPU usage from the same server or job with:

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
```

On a shared lab server, select a GPU you are allowed to use that has more free memory. For example, if the available GPU is physical index 1, prefix the smoke command with `CUDA_VISIBLE_DEVICES=1`. It appears to PyTorch as `cuda:0` within that process. On a scheduler-managed job, keep its GPU assignment and request another allocation if needed. Reducing batch size and changing accumulation help with training batches after the checkpoint loads. If your allocation consistently has too little free memory for 8B, try Qwen3-4B on a GPU with sufficient free memory and use the same model for both comparisons.

## 2. Evaluate the frozen model on validation

```bash
python -m decoder_project.run eval --split val --output runs/qwen3-frozen-val.json
```

Add `--batch-size 1` if GPU memory is limited.

## 3. Fine-tune and select the checkpoint

```bash
python -m decoder_project.run train --seed 42 --output-dir runs/qwen3-lora
```

The run folder contains `run.json` with the training settings and resolved model revision when available, validation metrics for each epoch, the saved adapters from improving epochs, and `best.json` identifying the selected adapter. `best-val-predictions.json` contains predictions from that epoch. After each completed epoch, the command prints mean training and validation cross-entropy, writes both to `loss.csv`, and updates the headless `loss.png` plot. A one-epoch smoke test shows one point per split. Use a new output directory for each experiment. If you use `--revision` for reproducibility, pass the same value to the frozen runs.

## 4. Re-evaluate the selected adapter on validation

```bash
python -m decoder_project.run eval --run-dir runs/qwen3-lora --split val \
  --output runs/qwen3-lora-val.json
```

`--run-dir` reloads the selected adapter and its recorded base model from the training run.

## 5. Evaluate on the held-out test set

After finalizing the settings on validation, run both test comparisons.

```bash
python -m decoder_project.run eval --split test --output runs/qwen3-frozen-test.json
python -m decoder_project.run eval --run-dir runs/qwen3-lora --split test \
  --output runs/qwen3-lora-test.json
```

If you used a different base model or revision, pass the same `--model-id` or `--revision` to the frozen test command. A model evaluated with a local path also needs that path for the frozen command.

## Compare results

Each evaluation JSON contains the aggregate and per-class metrics, confusion matrix (gold rows, predicted columns), and one prediction with the four choice probabilities per LitTx ID. Scores are fractions. Multiply by 100 for comparison with the paper.

The primary metric is four-way **micro-F1 over Treats, Conditional Treatment, and Negative Treatment**. Macro-F1 averages those three classes. Keep Other examples in evaluation so predictions to and from Other still count as errors for the scored classes. The published Llama baseline is **67.8 micro-F1 / 69.1 macro-F1**. Report per-class support alongside F1, especially for the four Negative Treatment examples on the test split. Use the same splits and scoring convention for the UltraBERT run.
