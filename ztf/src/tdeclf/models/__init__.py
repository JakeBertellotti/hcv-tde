"""Model specs share one interface so the CV/Optuna loop treats them identically:

    suggest(trial) -> params
    fit_predict(data, train_idx, test_idx, params, seed) -> P(TDE) for test_idx
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class ModelSpec(Protocol):
    name: str

    def suggest(self, trial) -> dict: ...

    def fit_predict(self, data, train_idx: np.ndarray, test_idx: np.ndarray,
                    params: dict, seed: int) -> np.ndarray: ...


def pos_weight(y: np.ndarray) -> float:
    """n_neg / n_pos: weights the rare TDE class to balance the loss."""
    n_pos = max(int(y.sum()), 1)
    return (len(y) - n_pos) / n_pos


def get_spec(name: str, cfg=None) -> ModelSpec:
    if name == "lgbm":
        from .lgbm import LGBMSpec
        return LGBMSpec()
    if name == "mlp":
        from .mlp import MLPSpec
        return MLPSpec()
    if name == "transformer":
        from .transformer import TransformerSpec
        t = (cfg or {}).get("transformer", {})
        return TransformerSpec(**t)
    raise ValueError(f"unknown model {name!r}")
