from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .torch_utils import balanced_bce, device, seed_everything


class TabularPreprocessor:
    """Median-impute, standardise, and append missingness indicators.
    Fit on the training fold only."""

    def fit(self, X: np.ndarray):
        self.median = np.nanmedian(X, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        filled = np.where(np.isnan(X), self.median, X)
        self.mean, self.std = filled.mean(0), filled.std(0) + 1e-6
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        missing = np.isnan(X).astype(np.float32)
        filled = (np.where(missing.astype(bool), self.median, X) - self.mean) / self.std
        return np.hstack([np.clip(filled, -6, 6), missing]).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPSpec:
    name = "mlp"

    def suggest(self, trial) -> dict:
        return {
            "hidden": trial.suggest_categorical("hidden", [32, 64, 128, 256]),
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "lr": trial.suggest_float("lr", 1e-4, 3e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "epochs": trial.suggest_int("epochs", 30, 200, step=10),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }

    def fit_predict(self, data, train_idx, test_idx, params, seed, trace=None) -> np.ndarray:
        """trace(epoch, model, stats) is called after every epoch, if given."""
        seed_everything(seed)
        dev = device()
        X = data.X.to_numpy(dtype=float)
        prep = TabularPreprocessor().fit(X[train_idx])
        Xtr = torch.from_numpy(prep.transform(X[train_idx])).to(dev)
        ytr = torch.from_numpy(data.y[train_idx].astype(np.float32)).to(dev)
        Xte = torch.from_numpy(prep.transform(X[test_idx])).to(dev)

        model = MLP(Xtr.shape[1], params["hidden"], params["n_layers"], params["dropout"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=params["epochs"])
        loss_fn = balanced_bce(data.y[train_idx])
        g = torch.Generator().manual_seed(seed)

        for epoch in range(params["epochs"]):
            model.train()
            perm = torch.randperm(len(Xtr), generator=g).to(dev)
            losses, grads = [], []
            for i in range(0, len(perm), params["batch_size"]):
                b = perm[i:i + params["batch_size"]]
                if len(b) < 2:  # BatchNorm needs >1 sample
                    continue
                opt.zero_grad()
                loss = loss_fn(model(Xtr[b]), ytr[b])
                loss.backward()
                if trace:
                    losses.append(loss.item())
                    grads.append(nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())
                opt.step()
            if trace:
                trace(epoch, model, {"loss": float(np.mean(losses)), "grad_norm": float(np.mean(grads)),
                                     "lr": sched.get_last_lr()[0]})
            sched.step()

        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(Xte)).cpu().numpy()
