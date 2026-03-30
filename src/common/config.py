from __future__ import annotations

from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)
