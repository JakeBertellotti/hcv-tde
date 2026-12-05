from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Nested dict with attribute access: cfg.paths.bts_csv."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(value) if isinstance(value, dict) else value


def load_config(path: str | Path = "config.yaml") -> Config:
    with open(path) as f:
        return Config(yaml.safe_load(f))


def ensure_dirs(cfg: Config) -> None:
    for key in ("cache_dir", "work_dir", "output_dir"):
        Path(cfg.paths[key]).mkdir(parents=True, exist_ok=True)
