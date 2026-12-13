"""Config helpers."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path="configs/dataset.yaml") -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
