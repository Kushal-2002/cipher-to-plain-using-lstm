from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.common.io import read_text, write_json, write_text
from src.common.metrics import char_accuracy, levenshtein, word_accuracy
from src.common.plotting import plot_losses
from src.common.text import CharVocab, TokenVocab, build_char_vocab, build_token_vocab, chunk_sequence, parse_cipher_tokens
from src.utils.checkpoints import load_checkpoint, resolve_checkpoint_path, save_checkpoint
from src.utils.hf_wandb import finish_wandb, init_wandb, log_wandb


# ──────────────────────────────────────────────────────────────────────────────
# Data helpers
# ──────────────────────────────────────────────────────────────────────────────

def _sliding_window(ids: list[int], seq_len: int, stride: int) -> torch.Tensor:
    """Extract overlapping windows of length seq_len with the given stride."""
    chunks: list[list[int]] = []
    start = 0
    while start + seq_len <= len(ids):
        chunks.append(ids[start : start + seq_len])
        start += stride
    if not chunks:
        raise ValueError("Sequence too short for the provided seq_len.")
    return torch.tensor(chunks, dtype=torch.long)


def build_task1_data(
    plain_path: str,
    cipher_path: str,
    seq_len: int,
    split_ratio: float,
    stride: int | None = None,
) -> tuple[dict, TokenVocab, CharVocab]:
    plain = read_text(plain_path).replace("\n", "")
    cipher_tokens = parse_cipher_tokens(read_text(cipher_path))

    if len(plain) != len(cipher_tokens):
        raise ValueError(
            f"Alignment error: plain chars={len(plain)} vs cipher tokens={len(cipher_tokens)}."
        )

    input_vocab = build_token_vocab(cipher_tokens)
    output_vocab = build_char_vocab([plain])
    x_ids = input_vocab.encode(cipher_tokens)
    y_ids = output_vocab.encode(plain)

    # Use stride-based sliding window if stride is set, else default chunking
    eff_stride = stride if (stride is not None and stride > 0) else seq_len
    x = _sliding_window(x_ids, seq_len, eff_stride)
    y = _sliding_window(y_ids, seq_len, eff_stride)

    split_idx = math.floor(split_ratio * x.size(0))
    split_idx = min(max(split_idx, 1), x.size(0) - 1)

    # For inference, always use non-overlapping chunks for simplicity
    x_full = chunk_sequence(x_ids, seq_len)

    return {
        "train_x": x[:split_idx],
        "train_y": y[:split_idx],
        "val_x": x[split_idx:],
        "val_y": y[split_idx:],
        "full_x": x_full,
        "plain": plain,
        "x_ids": x_ids,
        "y_ids": y_ids,
    }, input_vocab, output_vocab


def make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    lr: float,
    epochs: int,
    checkpoint_path: str,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    early_stop: int = 0,
    logger_fn=None,
) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    patience_counter = 0

    model.to(device)
    epoch_bar = tqdm(range(1, epochs + 1), desc="Task1 epochs", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        total = 0.0
        steps = 0
        batch_bar = tqdm(train_loader, desc=f"Task1 train epoch {epoch}", unit="batch", leave=False)
        for x, y in batch_bar:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total += loss.item()
            steps += 1
            batch_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total / max(steps, 1)
        val_loss = evaluate_loss(model, val_loader, device, desc=f"Task1 val epoch {epoch}")
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if logger_fn is not None:
            logger_fn(
                {
                    "task1/train_loss": train_loss,
                    "task1/val_loss": val_loss,
                    "task1/best_val_loss_so_far": min(best_val, val_loss),
                    "task1/epoch": epoch,
                },
                step=epoch,
            )
        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}", best=f"{best_val:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, best_val, checkpoint_path)
        else:
            patience_counter += 1
            if early_stop > 0 and patience_counter >= early_stop:
                epoch_bar.write(f"Early stopping at epoch {epoch} (no improvement for {early_stop} epochs)")
                break

    return {"train_losses": train_losses, "val_losses": val_losses, "best_val_loss": best_val}


def evaluate_loss(model: nn.Module, loader: DataLoader, device: str, desc: str | None = None) -> float:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total = 0.0
    steps = 0
    with torch.no_grad():
        iterator = tqdm(loader, desc=desc or "Task1 validation", unit="batch", leave=False)
        for x, y in iterator:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total += loss.item()
            steps += 1
            iterator.set_postfix(loss=f"{loss.item():.4f}")
    return total / max(steps, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────

def decode_full(model: nn.Module, x_full: torch.Tensor, vocab: CharVocab, device: str) -> str:
    """Simple non-overlapping greedy decode (fallback / fast path)."""
    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        iterator = tqdm(range(x_full.size(0)), desc="Task1 decode", unit="chunk")
        for i in iterator:
            x = x_full[i : i + 1].to(device)
            logits = model(x)
            pred_ids = torch.argmax(logits, dim=-1).squeeze(0).cpu().tolist()
            preds.extend(pred_ids)
    return vocab.decode(preds)


def decode_with_majority_vote(
    model: nn.Module,
    x_ids: list[int],
    seq_len: int,
    infer_stride: int,
    vocab: CharVocab,
    device: str,
) -> str:
    """
    Overlapping inference + majority vote.

    Each character position may be covered by multiple overlapping windows.
    We collect all per-position token-id predictions and pick the most common one.
    """
    model.eval()
    total_len = len(x_ids)
    # votes[pos] = Counter of predicted vocab-ids
    votes: list[Counter] = [Counter() for _ in range(total_len)]

    windows: list[tuple[int, list[int]]] = []
    start = 0
    while start + seq_len <= total_len:
        windows.append((start, x_ids[start : start + seq_len]))
        start += infer_stride
    # Cover the final tail (if not already covered)
    if total_len > seq_len and (total_len - seq_len) % infer_stride != 0:
        windows.append((total_len - seq_len, x_ids[total_len - seq_len :]))

    with torch.no_grad():
        batch_size = 64  # process windows in mini-batches for speed
        for batch_start in tqdm(range(0, len(windows), batch_size), desc="Task1 majority-vote decode", unit="batch"):
            batch = windows[batch_start : batch_start + batch_size]
            offsets = [w[0] for w in batch]
            seqs = [w[1] for w in batch]
            x_tensor = torch.tensor(seqs, dtype=torch.long).to(device)
            logits = model(x_tensor)                             # (B, T, V)
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()  # (B, T)
            for offset, preds in zip(offsets, pred_ids):
                for t, pred_id in enumerate(preds):
                    pos = offset + t
                    if pos < total_len:
                        votes[pos][pred_id] += 1

    # Majority vote per position
    result_ids: list[int] = []
    for pos in range(total_len):
        if votes[pos]:
            result_ids.append(votes[pos].most_common(1)[0][0])
        else:
            result_ids.append(vocab.pad_id)

    return vocab.decode(result_ids)


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_task1(
    model_builder,
    config: dict,
    mode: str,
    result_txt_path: str,
    metric_json_path: str,
    plot_path: str,
) -> None:
    data_cfg = config["data"]
    train_cfg = config["train"]
    out_cfg = config["outputs"]
    eval_cfg = config.get("evaluation", {})
    max_lev_chars = int(eval_cfg.get("max_levenshtein_chars", 20000))
    device = config.get("device", "cpu")
    wandb_cfg = config.get("wandb", {})
    use_wandb = bool(wandb_cfg.get("enabled", False))
    total_stages = 2 + (1 if mode in {"train", "both"} else 0) + (1 if mode in {"evaluate", "both"} else 0)
    stage_bar = tqdm(total=total_stages, desc="Task1 pipeline", unit="stage")

    if use_wandb:
        init_wandb(
            project=wandb_cfg.get("project", "inlp-assignment3"),
            config=config,
            name=wandb_cfg.get("run_name"),
            entity=wandb_cfg.get("entity"),
            mode=wandb_cfg.get("mode"),
        )

    stride = data_cfg.get("stride", None)
    dataset, input_vocab, output_vocab = build_task1_data(
        plain_path=data_cfg["plain_path"],
        cipher_path=data_cfg["cipher_path"],
        seq_len=data_cfg["seq_len"],
        split_ratio=data_cfg["train_split"],
        stride=stride,
    )
    stage_bar.update(1)
    stage_bar.set_postfix(step="data_ready")
    model = model_builder(len(input_vocab.itos), len(output_vocab.itos))

    train_loader = make_loader(dataset["train_x"], dataset["train_y"], train_cfg["batch_size"], True)
    val_loader = make_loader(dataset["val_x"], dataset["val_y"], train_cfg["batch_size"], False)
    stage_bar.update(1)
    stage_bar.set_postfix(step="loaders_ready")

    if mode in {"train", "both"}:
        stats = train_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=train_cfg["lr"],
            epochs=train_cfg["epochs"],
            checkpoint_path=out_cfg["checkpoint_path"],
            weight_decay=train_cfg.get("weight_decay", 0.0),
            grad_clip=train_cfg.get("grad_clip", 1.0),
            early_stop=train_cfg.get("early_stop", 0),
            logger_fn=log_wandb if use_wandb else None,
        )
        plot_losses(stats["train_losses"], stats["val_losses"], plot_path, title="Task1 Loss")
        stage_bar.update(1)
        stage_bar.set_postfix(step="train_done")

    if mode in {"evaluate", "both"}:
        opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
        checkpoint_path = resolve_checkpoint_path(out_cfg["checkpoint_path"], out_cfg)
        load_checkpoint(checkpoint_path, model, optimizer=opt, device=device)
        model.to(device)

        # Use overlapping majority-vote inference if infer_stride is configured
        infer_stride = eval_cfg.get("infer_stride", None)
        seq_len = data_cfg["seq_len"]
        x_ids = dataset["x_ids"]

        if infer_stride is not None and infer_stride > 0:
            pred_text = decode_with_majority_vote(
                model=model,
                x_ids=x_ids,
                seq_len=seq_len,
                infer_stride=int(infer_stride),
                vocab=output_vocab,
                device=device,
            )
        else:
            pred_text = decode_full(model, dataset["full_x"], output_vocab, device)

        target_text = dataset["plain"][: len(pred_text)]
        lev_pred = pred_text[:max_lev_chars]
        lev_target = target_text[:max_lev_chars]

        metrics = {
            "char_accuracy": char_accuracy(pred_text, target_text),
            "word_accuracy": word_accuracy(pred_text, target_text),
            "levenshtein": levenshtein(
                lev_pred,
                lev_target,
                show_progress=True,
                desc="Task1 Levenshtein",
            ),
            "levenshtein_scope_chars": len(lev_target),
            "full_text_chars": len(target_text),
        }
        if use_wandb:
            log_wandb({f"task1/{k}": v for k, v in metrics.items()})

        sample = (
            "[TARGET SAMPLE]\n"
            + target_text[:800]
            + "\n\n[PREDICTION SAMPLE]\n"
            + pred_text[:800]
            + "\n\n[METRICS]\n"
            + "\n".join(f"{k}: {v}" for k, v in metrics.items())
        )

        write_text(result_txt_path, sample)
        write_json(metric_json_path, metrics)

        Path(out_cfg["log_path"]).parent.mkdir(parents=True, exist_ok=True)
        with Path(out_cfg["log_path"]).open("a", encoding="utf-8") as fp:
            fp.write("task1 evaluation complete\n")
        stage_bar.update(1)
        stage_bar.set_postfix(step="eval_done")

    stage_bar.close()
    if use_wandb:
        finish_wandb()
