from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_losses(train_losses: list[float], val_losses: list[float], save_path: str, title: str) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
