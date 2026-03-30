from __future__ import annotations

from src.common.config import load_config
from src.common.metrics import perplexity_from_loss
from src.common.plotting import plot_losses
from src.common.seed import set_seed
from src.utils.hf_wandb import finish_wandb, init_wandb, log_wandb
from tqdm import tqdm
from src.task2.common import (
    build_task2_word_data,
    infer_ssm_next_words,
    load_trained_checkpoint,
    make_loader,
    save_lm_eval,
    train_lm,
    eval_lm_loss,
)
from src.task2.models import SSMNextWordModel


def _resolve_device(cfg_device: str) -> str:
    if cfg_device != "auto":
        return cfg_device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def main(config_path: str, mode: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))
    total_stages = 2 + (1 if mode in {"train", "both"} else 0) + (1 if mode in {"evaluate", "both"} else 0)
    stage_bar = tqdm(total=total_stages, desc="Task2 SSM pipeline", unit="stage")

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    out_cfg = cfg["outputs"]
    device = _resolve_device(cfg.get("device", "auto"))
    wandb_cfg = cfg.get("wandb", {})
    use_wandb = bool(wandb_cfg.get("enabled", False))

    if use_wandb:
        init_wandb(
            project=wandb_cfg.get("project", "inlp-assignment3"),
            config=cfg,
            name=wandb_cfg.get("run_name"),
            entity=wandb_cfg.get("entity"),
            mode=wandb_cfg.get("mode"),
        )

    data, vocab = build_task2_word_data(
        path=data_cfg["plain_path"],
        seq_len=data_cfg["seq_len"],
        split_ratio=data_cfg["train_split"],
        min_freq=data_cfg["min_freq"],
        max_vocab_size=data_cfg.get("max_vocab_size"),
        window_stride=data_cfg.get("window_stride", 1),
    )

    stage_bar.update(1)
    stage_bar.set_postfix(step="data_ready")

    model = SSMNextWordModel(
        vocab_size=len(vocab.itos),
        emb_dim=cfg["model"]["emb_dim"],
        state_dim=cfg["model"]["state_dim"],
        num_layers=cfg["model"]["num_layers"],
    )

    pin_memory = device.startswith("cuda")
    train_loader = make_loader(
        data["train_x"],
        data["train_y"],
        train_cfg["batch_size"],
        True,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = make_loader(
        data["val_x"],
        data["val_y"],
        train_cfg["batch_size"],
        False,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=pin_memory,
        drop_last=False,
    )
    stage_bar.update(1)
    stage_bar.set_postfix(step="loaders_ready")

    if mode in {"train", "both"}:
        stats = train_lm(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=train_cfg["lr"],
            epochs=train_cfg["epochs"],
            checkpoint_path=out_cfg["checkpoint_path"],
            masked_lm=False,
            logger_fn=log_wandb if use_wandb else None,
            grad_clip=train_cfg.get("grad_clip", 1.0),
            patience=train_cfg.get("patience", 3),
            weight_decay=train_cfg.get("weight_decay", 0.0),
            show_batch_progress=train_cfg.get("show_batch_progress", False),
        )
        plot_losses(stats["train_losses"], stats["val_losses"], out_cfg["plot_path"], title="Task2 SSM Loss")
        stage_bar.update(1)
        stage_bar.set_postfix(step="train_done")

    if mode in {"evaluate", "both"}:
        load_trained_checkpoint(
            model,
            out_cfg["checkpoint_path"],
            train_cfg["lr"],
            device,
            checkpoint_cfg=out_cfg,
        )
        model.to(device)

        val_loss = eval_lm_loss(
            model,
            val_loader,
            device,
            masked_lm=False,
            show_batch_progress=train_cfg.get("show_batch_progress", False),
        )
        pred_ids = infer_ssm_next_words(model, data["val_x"][:1], device)
        target_ids = data["val_y"][:1].view(-1).tolist()
        pred_tokens = vocab.decode(pred_ids)
        target_tokens = vocab.decode(target_ids)

        save_lm_eval(
            result_txt_path=out_cfg["result_txt_path"],
            metric_json_path=out_cfg["metric_json_path"],
            log_path=out_cfg["log_path"],
            target_tokens=target_tokens,
            pred_tokens=pred_tokens,
            val_loss=val_loss,
        )
        if use_wandb:
            log_wandb({"task2_ssm/val_loss": val_loss, "task2_ssm/perplexity": perplexity_from_loss(val_loss)})
        stage_bar.update(1)
        stage_bar.set_postfix(step="eval_done")

    stage_bar.close()
    if use_wandb:
        finish_wandb()
