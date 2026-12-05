"""Data-driven tuning of the TDE cuts on the simulated set.

1. Out-of-fold LightGBM P(TDE) for every simulation (so the classifier can be a cut without
   being evaluated on its own training data).
2. Coordinate ascent over one threshold per cut: each pass scans every cut over a quantile grid
   (plus "disabled") and keeps the change that best raises contaminant rejection while TDE
   retention stays >= target. Passes repeat until no improvement; several random restarts
   guard against local optima.
3. The winning cuts are scored on a held-out half of the simulations, never seen by the optimizer.

The result is optimal *for the simulations*: it is only as good as the class models and the
cadences they were resampled on.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .cuts import TDECuts

log = logging.getLogger(__name__)

# (name, column, direction): "min" keeps values >= threshold, "max" keeps values <= threshold.
CUT_SPECS = [
    ("p_tde_min", "p_TDE", "min"),
    ("index_min", "index", "min"),
    ("index_max", "index", "max"),
    ("sigma_rise_min", "sigma_rise", "min"),
    ("sigma_rise_max", "sigma_rise", "max"),
    ("tau_max", "tau", "max"),
    ("chi2_red_max", "chi2_red", "max"),
    ("delta_bic_min", "delta_bic", "min"),
    ("unimodal_r2_min", "unimodal_r2", "min"),
    ("reversals_max", "reversals", "max"),
    ("decline_time_min_days", "decline_days", "min"),
    ("loglin_ratio_min", "decl_loglin_ratio", "min"),
    ("color_per_dex_max", "color_mean", "max"),
    ("color_slope_max", "color_slope", "max"),
    ("ls_power_max", "ls_power", "max"),
]


def oof_tde_probability(features: pd.DataFrame, labels: pd.Series, seed: int = 42, folds: int = 5,
                        groups: pd.Series | None = None) -> np.ndarray:
    """``groups``: copies of one source (e.g. one ZTF object on several cadences) share a group
    and are never split between a fold's training and validation sides."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    X = features.drop(columns=["source_id", "label", "group"], errors="ignore").astype(float)
    y = (labels == "TDE").astype(int).to_numpy()
    classes = sorted(labels.unique())
    yc = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
    oof = np.zeros(len(X))
    splitter = (StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, yc, groups)
                if groups is not None else StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, yc))
    for tr, va in splitter:
        m = lgb.LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.05,
                               num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               class_weight="balanced", random_state=seed, verbose=-1)
        m.fit(X.iloc[tr], yc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, classes.index("TDE")]
    log.info("Out-of-fold P(TDE): mean %.2f for TDEs, %.2f for others",
             oof[y == 1].mean(), oof[y == 0].mean())
    return oof


@dataclass
class _Problem:
    values: dict          # column -> float array
    is_tde: np.ndarray
    contaminant_masks: list
    target: float

    def survive(self, thr: dict) -> np.ndarray:
        keep = np.ones(len(self.is_tde), bool)
        for name, col, d in CUT_SPECS:
            t = thr.get(name)
            if t is None or col not in self.values:
                continue
            v = self.values[col]
            ok = (v >= t) if d == "min" else (v <= t)
            keep &= ok | np.isnan(v)      # missing measurement is not evidence against a TDE
        return keep

    def score(self, keep):
        retention = keep[self.is_tde].mean()
        survival = np.mean([keep[m].mean() for m in self.contaminant_masks])  # class-balanced
        return retention, 1 - survival

    def objective(self, keep):
        r, rej = self.score(keep)
        return (rej + 1e-3 * r) if r >= self.target else -1 + r   # infeasible ranks below feasible


def _grid(v: np.ndarray, n: int) -> list:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [None]
    return [None] + list(np.unique(np.quantile(v, np.linspace(0, 1, n))))


def optimize_cuts(df: pd.DataFrame, label_col: str = "label", target_retention: float = 0.9,
                  grid_points: int = 60, restarts: int = 8, max_passes: int = 50,
                  seed: int = 0) -> tuple[dict, list[dict]]:
    """Returns (best thresholds, history of passes). ``None`` threshold = cut disabled."""
    rng = np.random.default_rng(seed)
    labels = df[label_col].to_numpy()
    prob = _Problem(
        values={col: df[col].to_numpy(float) for _, col, _ in CUT_SPECS if col in df},
        is_tde=labels == "TDE",
        contaminant_masks=[labels == c for c in sorted(set(labels)) if c != "TDE"],
        target=target_retention,
    )
    grids = {name: _grid(prob.values[col], grid_points) for name, col, _ in CUT_SPECS if col in prob.values}
    names = list(grids)

    best_thr, best_obj, history = None, -np.inf, []
    for restart in range(restarts):
        # Restart 0 starts with every cut off; later restarts start from random loose thresholds.
        if restart == 0:
            thr = {n: None for n in names}
        else:
            thr = {n: (grids[n][rng.integers(1, len(grids[n]))] if rng.random() < 0.3 else None) for n in names}
            while prob.score(prob.survive(thr))[0] < target_retention and any(v is not None for v in thr.values()):
                thr[rng.choice([n for n in names if thr[n] is not None])] = None
        obj = prob.objective(prob.survive(thr))
        for p in range(max_passes):
            improved = False
            for n in rng.permutation(names):
                cur = thr[n]
                for cand in grids[n]:
                    thr[n] = cand
                    o = prob.objective(prob.survive(thr))
                    if o > obj + 1e-9:
                        obj, cur, improved = o, cand, True
                thr[n] = cur
            r, rej = prob.score(prob.survive(thr))
            history.append(dict(restart=restart, pass_=p, retention=r, rejection=rej,
                                active=sum(v is not None for v in thr.values())))
            log.info("restart %d pass %d: TDE kept %.3f, contaminants rejected %.3f, %d cuts active",
                     restart, p, r, rej, history[-1]["active"])
            if not improved:
                break
        if obj > best_obj:
            best_obj, best_thr = obj, dict(thr)
    return best_thr, history


def evaluate_thresholds(df: pd.DataFrame, thr: dict, label_col: str = "label") -> pd.DataFrame:
    labels = df[label_col].to_numpy()
    values = {col: df[col].to_numpy(float) for _, col, _ in CUT_SPECS if col in df}
    prob = _Problem(values, labels == "TDE", [], 0)
    keep = prob.survive(thr)
    return pd.Series({c: keep[labels == c].mean() for c in sorted(set(labels))}, name="survival").to_frame()


def to_tdecuts(thr: dict) -> TDECuts:
    """Map optimized thresholds onto TDECuts; disabled cuts become +/-inf."""
    c = TDECuts()
    for name, _, d in CUT_SPECS:
        t = thr.get(name)
        setattr(c, name, (-np.inf if d == "min" else np.inf) if t is None else float(t))
    return c


def save_thresholds(thr: dict, path: Path, meta: dict):
    path.write_text(json.dumps({"thresholds": {k: (None if v is None else float(v)) for k, v in thr.items()},
                                **meta}, indent=2))


def load_thresholds(path: Path) -> dict | None:
    return json.loads(path.read_text())["thresholds"] if path.exists() else None

