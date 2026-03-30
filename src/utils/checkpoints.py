import os
from pathlib import Path

import torch

from src.utils.hf_wandb import pull_from_hub


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        path,
    )
    
    return path


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint found at {path}")
        
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    return {"epoch": checkpoint["epoch"], "loss": checkpoint["loss"]}


def resolve_checkpoint_path(path: str, cfg_block: dict | None = None) -> str:
    cfg = cfg_block or {}

    if path.startswith("hf://"):
        spec = path[len("hf://") :]
        if "/" not in spec:
            raise ValueError("hf:// checkpoint path must be hf://<repo_id>/<filename>")
        repo_id, filename = spec.split("/", 1)
        return pull_from_hub(
            repo_id=repo_id,
            filename=filename,
            local_dir=cfg.get("checkpoint_cache_dir", "checkpoints"),
            token=cfg.get("hf_token"),
        )

    local_checkpoint = Path(path)
    if local_checkpoint.exists():
        return path

    repo_id = (
        cfg.get("checkpoint_repo_id")
        or os.environ.get("ASSIGNMENT3_CHECKPOINT_REPO_ID")
        or os.environ.get("TASK3_CHECKPOINT_REPO_ID")
        or "k040902/inlp-task3-models"
    )
    filename = cfg.get("checkpoint_filename") or local_checkpoint.name

    try:
        return pull_from_hub(
            repo_id=repo_id,
            filename=filename,
            local_dir=cfg.get("checkpoint_cache_dir", "checkpoints"),
            token=cfg.get("hf_token"),
        )
    except Exception as exc:
        raise FileNotFoundError(
            f"Checkpoint not found locally at {path} and download failed from {repo_id}/{filename}."
        ) from exc
