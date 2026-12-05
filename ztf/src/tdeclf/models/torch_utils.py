from __future__ import annotations

import random

import numpy as np
import torch


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def balanced_bce(y_train: np.ndarray) -> torch.nn.Module:
    """BCE with the positive class up-weighted by n_neg / n_pos."""
    from . import pos_weight
    return torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y_train), device=device()))
