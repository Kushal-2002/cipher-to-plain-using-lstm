from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.common.io import read_text, write_json, write_text
from src.common.metrics import perplexity_from_loss
from src.common.plotting import plot_losses
from src.common.text import WordVocab, build_word_vocab, simple_word_tokenize
from src.utils.checkpoints import load_checkpoint, resolve_checkpoint_path, save_checkpoint


def _to_sequences(ids: list[int], seq_len: int, stride: int = 1):
    if len(ids) <= seq_len:
        raise ValueError("Not enough token ids to form at least one sequence")
    if stride <= 0:
        raise ValueError("stride must be >= 1")
    x, y = [], []
    for i in range(0, len(ids) - seq_len, stride):
        x.append(ids[i:i+seq_len])
        y.append(ids[i+1:i+seq_len+1])
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def build_task2_word_data(
    path: str,
    seq_len: int,
    split_ratio: float,
    min_freq: int,
    max_vocab_size: int | None = None,
    lowercase: bool = True,
    vocab_from_train_only: bool = True,
    window_stride: int = 1,
) -> tuple[dict, WordVocab]:
    text = read_text(path)
    if lowercase:
        text = text.lower()
    tokens = simple_word_tokenize(text)

    min_tokens_per_split = seq_len + 1
    if len(tokens) < 2 * min_tokens_per_split:
        raise ValueError(
            "Corpus is too short to build leakage-free train/val splits with the chosen seq_len"
        )

    # Split raw token stream first so train/val windows are disjoint (no sliding-window leakage).
    split_tok = int(split_ratio * len(tokens))
    split_tok = max(min_tokens_per_split, min(split_tok, len(tokens) - min_tokens_per_split))

    train_tokens = tokens[:split_tok]
    val_tokens = tokens[split_tok:]

    vocab_tokens = train_tokens if vocab_from_train_only else tokens
    vocab = build_word_vocab(vocab_tokens, min_freq=min_freq, max_vocab_size=max_vocab_size)
    train_ids = vocab.encode(train_tokens)
    val_ids = vocab.encode(val_tokens)

    train_x, train_y = _to_sequences(train_ids, seq_len, stride=window_stride)
    val_x, val_y = _to_sequences(val_ids, seq_len, stride=window_stride)

    data = {
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "tokens": tokens,
    }
    return data, vocab


def make_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=bool(num_workers > 0),
    )


def train_lm(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    lr: float,
    epochs: int,
    checkpoint_path: str,
    masked_lm: bool = False,
    mask_id: int | None = None,
    logger_fn=None,
    grad_clip: float = 1.0,
    patience: int = 3,
    weight_decay: float = 0.0,
    show_batch_progress: bool = False,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    model.to(device)

    epoch_bar = tqdm(range(1, epochs + 1), desc="Task2 epochs", unit="epoch")
    epochs_no_improve = 0
    for epoch in epoch_bar:
        model.train()
        total = 0.0
        steps = 0
        iterator = train_loader
        if show_batch_progress:
            iterator = tqdm(train_loader, desc=f"Task2 train epoch {epoch}", unit="batch", leave=False)
        for x, y in iterator:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if masked_lm:
                x_masked, labels = make_mlm_batch(x, mask_id=mask_id)
                logits = model(x_masked)
                loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            else:
                logits = model(x)
                loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total += loss.item()
            steps += 1
            if show_batch_progress:
                iterator.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total / max(1, steps)
        val_loss = eval_lm_loss(
            model,
            val_loader,
            device,
            masked_lm=masked_lm,
            mask_id=mask_id,
            desc=f"Task2 val epoch {epoch}",
            show_batch_progress=show_batch_progress,
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if logger_fn is not None:
            logger_fn(
                {
                    "task2/train_loss": train_loss,
                    "task2/val_loss": val_loss,
                    "task2/best_val_loss_so_far": min(best_val, val_loss),
                    "task2/epoch": epoch,
                },
                step=epoch,
            )
        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}", best=f"{best_val:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, optimizer, epoch, best_val, checkpoint_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    return {"train_losses": train_losses, "val_losses": val_losses, "best_val_loss": best_val}


def make_mlm_batch(x: torch.Tensor, mask_id: int | None, mask_prob: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    if mask_id is None:
        raise ValueError("mask_id is required for MLM batches")
    x_masked = x.clone()
    labels = torch.full_like(x, -100)
    mask = torch.rand(x.shape, device=x.device) < mask_prob
    no_mask_rows = torch.where(mask.sum(dim=1) == 0)[0]
    if no_mask_rows.numel() > 0:
        forced_pos = torch.randint(0, x.size(1), (no_mask_rows.numel(),), device=x.device)
        mask[no_mask_rows, forced_pos] = True
    labels[mask] = x[mask]
    x_masked[mask] = mask_id
    return x_masked, labels


def eval_lm_loss(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    masked_lm: bool = False,
    mask_id: int | None = None,
    desc: str | None = None,
    show_batch_progress: bool = False,
) -> float:
    model.eval()
    total = 0.0
    steps = 0
    with torch.no_grad():
        iterator = loader
        if show_batch_progress:
            iterator = tqdm(loader, desc=desc or "Task2 validation", unit="batch", leave=False)
        for x, y in iterator:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if masked_lm:
                x_masked, labels = make_mlm_batch(x, mask_id=mask_id)
                logits = model(x_masked)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
            else:
                logits = model(x)
                loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total += loss.item()
            steps += 1
            if show_batch_progress:
                iterator.set_postfix(loss=f"{loss.item():.4f}")
    return total / max(steps, 1)


def infer_ssm_next_words(model: nn.Module, x: torch.Tensor, device: str) -> list[int]:
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        return torch.argmax(logits, dim=-1).cpu().view(-1).tolist()


def infer_mlm_fill(model: nn.Module, x: torch.Tensor, mask_id: int, device: str) -> list[int]:
    model.eval()
    out = x.clone()
    with torch.no_grad():
        for t in tqdm(range(x.size(1)), desc="Task2 MLM fill", unit="token"):
            probe = out.clone()
            probe[:, t] = mask_id
            logits = model(probe.to(device))
            out[:, t] = torch.argmax(logits[:, t, :], dim=-1).cpu()
    return out.view(-1).tolist()


def save_lm_eval(
    result_txt_path: str,
    metric_json_path: str,
    log_path: str,
    target_tokens: list[str],
    pred_tokens: list[str],
    val_loss: float,
) -> None:
    ppl = perplexity_from_loss(val_loss)
    metrics = {"val_loss": val_loss, "perplexity": ppl}

    write_json(metric_json_path, metrics)
    preview = (
        "[TARGET TOKENS]\n"
        + " ".join(target_tokens[:200])
        + "\n\n[PRED TOKENS]\n"
        + " ".join(pred_tokens[:200])
        + "\n\n[METRICS]\n"
        + "\n".join(f"{k}: {v}" for k, v in metrics.items())
    )
    write_text(result_txt_path, preview)

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open("a", encoding="utf-8") as fp:
        fp.write("task2 evaluation complete\n")


def load_trained_checkpoint(
    model: nn.Module,
    path: str,
    lr: float,
    device: str,
    checkpoint_cfg: dict | None = None,
) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    resolved_path = resolve_checkpoint_path(path, checkpoint_cfg)
    load_checkpoint(resolved_path, model, optimizer=opt, device=device)
