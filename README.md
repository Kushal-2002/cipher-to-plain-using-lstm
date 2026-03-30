# Introduction to NLP - Assignment 3

This repository contains a modular PyTorch implementation for all tasks:

1. Task 1: cipher decryption using custom RNN and custom LSTM
2. Task 2: language modeling using custom SSM (next-word prediction) and custom Bi-LSTM (masked LM)
3. Task 3: decryption error correction by combining Task 1 and Task 2 models

Important: recurrent models are implemented from scratch (no `nn.RNN` and no `nn.LSTM`).

## Environment setup

```bash
uv sync
```

## Run commands

All entry points are routed through `main.py`.

```bash
uv run main.py <task> [--config CONFIG_PATH] [--mode {train,evaluate,both}]
```

### Task 1

```bash
uv run main.py task1_rnn --mode both
uv run main.py task1_lstm --mode both
```

### Task 2

```bash
uv run main.py task2_ssm --mode both
uv run main.py task2_bilstm --mode both
```

### Task 3

Train/evaluate Task 1 and Task 2 first, then run:

```bash
uv run main.py task3_ssm --mode evaluate
uv run main.py task3_bilstm --mode evaluate
```

If a checkpoint path is missing locally (Task 1/Task 2/Task 3), the pipeline now auto-downloads the checkpoint from Hugging Face.
Default repo: `k040902/inlp-task3-models`.
You can override the repo with:

```bash
export ASSIGNMENT3_CHECKPOINT_REPO_ID=<your-hf-repo>
export TASK3_CHECKPOINT_REPO_ID=<your-hf-repo>
```

Optional auth (for private repos):

```bash
export HF_TOKEN=<your_hf_token>
```

## Config files

- `config/task1/rnn.yaml`
- `config/task1/lstm.yaml`
- `config/task2/ssm.yaml`
- `config/task2/bilstm.yaml`
- `config/task3/ssm.yaml`
- `config/task3/bilstm.yaml`

## Output artifacts

- logs: `outputs/logs/`
- plots: `outputs/plots/`
- results and metrics: `outputs/results/`
- checkpoints: `checkpoints/`

Result files include model predictions and computed metrics for each task.