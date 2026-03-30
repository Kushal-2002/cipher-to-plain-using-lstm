from __future__ import annotations

from src.common.config import load_config
from src.common.seed import set_seed
from src.task1.common import run_task1
from src.task1.models import CustomLSTM


def main(config_path: str, mode: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))

    def model_builder(input_vocab_size: int, output_vocab_size: int) -> CustomLSTM:
        return CustomLSTM(
            input_vocab_size=input_vocab_size,
            output_vocab_size=output_vocab_size,
            emb_dim=cfg["model"]["emb_dim"],
            hidden_size=cfg["model"]["hidden_size"],
            # num_layers=cfg["model"].get("num_layers", 1),
            # dropout=cfg["model"].get("dropout", 0.0),
        )

    run_task1(
        model_builder=model_builder,
        config=cfg,
        mode=mode,
        result_txt_path=cfg["outputs"]["result_txt_path"],
        metric_json_path=cfg["outputs"]["metric_json_path"],
        plot_path=cfg["outputs"]["plot_path"],
    )
