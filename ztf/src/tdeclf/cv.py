"""Nested cross-validation: outer GroupKFold for evaluation, Optuna on an inner
GroupKFold inside each outer training set, so reported scores never see tuning data."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import optuna
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

log = logging.getLogger(__name__)


@dataclass
class CVResult:
    model: str
    oof: np.ndarray                      # out-of-fold P(TDE), one per object
    fold: np.ndarray                     # outer fold index per object
    threshold: np.ndarray | None = None  # F1-optimal threshold of that object's outer fold
    best_params: list[dict] = field(default_factory=list)
    inner_scores: list[float] = field(default_factory=list)


def group_kfold(n_splits: int, seed: int) -> GroupKFold:
    try:  # scikit-learn >= 1.6 can shuffle groups
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    except TypeError:
        return GroupKFold(n_splits=n_splits)


def f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold maximising F1. Heavy class weighting makes probabilities
    fold-dependent, so a fixed 0.5 cut gives unstable precision/recall."""
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[np.argmax(f1)]) if len(thr) else 0.5


def _inner_objective(spec, data, train_idx, inner_splits, seed):
    y, groups = data.y[train_idx], data.groups[train_idx]
    splits = list(group_kfold(inner_splits, seed + 1).split(train_idx, y, groups))

    def objective(trial):
        params = spec.suggest(trial)
        oof = np.full(len(train_idx), np.nan)
        for k, (tr, va) in enumerate(splits):
            oof[va] = spec.fit_predict(data, train_idx[tr], train_idx[va], params, seed)
            # Report running AP so the pruner can stop hopeless trials early.
            done = ~np.isnan(oof)
            if y[done].sum() > 0:
                trial.report(average_precision_score(y[done], oof[done]), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        # Chosen on inner (training-side) predictions only, so test folds never see it.
        trial.set_user_attr("threshold", f1_threshold(y, oof))
        return average_precision_score(y, oof)

    return objective


def _fold_path(checkpoint_dir, model: str, k: int) -> Path:
    return Path(checkpoint_dir) / f"cv_checkpoint_{model}_fold{k}.json"


def _load_fold(path: Path, n: int, n_splits: int, seed: int, test_idx: np.ndarray) -> dict | None:
    """A finished outer fold from an earlier or parallel run of the same setup."""
    if not path.exists():
        return None
    f = json.loads(path.read_text())
    if (f["n"], f["n_splits"], f["seed"]) != (n, n_splits, seed) or f["test_idx"] != test_idx.tolist():
        log.warning("Checkpoint %s is from a different dataset/CV setup; ignoring it", path)
        return None
    return f


def _save_fold(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)  # atomic, so a kill mid-write can't corrupt it


def nested_cv(spec, data, n_splits=5, inner_splits=3, n_trials=20, seed=42,
              checkpoint_dir: str | Path | None = None, only_folds=None) -> CVResult:
    """checkpoint_dir: each finished outer fold is saved there; reruns skip it.
    only_folds: run just these outer folds (0-based), e.g. one per parallel process;
    other folds are restored from checkpoints if present, else left as NaN."""
    oof = np.full(len(data), np.nan)
    fold = np.full(len(data), -1)
    threshold = np.full(len(data), np.nan)
    result = CVResult(spec.name, oof, fold, threshold)
    outer = group_kfold(n_splits, seed)

    for k, (tr, te) in enumerate(outer.split(np.arange(len(data)), data.y, data.groups)):
        path = _fold_path(checkpoint_dir, spec.name, k) if checkpoint_dir is not None else None
        f = _load_fold(path, len(data), n_splits, seed, te) if path is not None else None
        if f is None and only_folds is not None and k not in only_folds:
            continue
        if f is not None:
            log.info("[%s] fold %d/%d restored from checkpoint", spec.name, k + 1, n_splits)
        else:
            n_pos_tr, n_pos_te = int(data.y[tr].sum()), int(data.y[te].sum())
            log.info("[%s] fold %d/%d: train %d (%d TDE), test %d (%d TDE)",
                     spec.name, k + 1, n_splits, len(tr), n_pos_tr, len(te), n_pos_te)
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=seed + k),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
            )
            study.optimize(_inner_objective(spec, data, tr, inner_splits, seed + k), n_trials=n_trials)
            log.info("[%s] fold %d best inner AP %.3f: %s", spec.name, k + 1, study.best_value, study.best_params)
            params = study.best_trial.params
            # Fixed (non-searched) params, e.g. transformer epochs, live on the spec itself.
            scores = spec.fit_predict(data, tr, te, params, seed + k)
            f = {"n": len(data), "n_splits": n_splits, "seed": seed, "test_idx": te.tolist(),
                 "scores": np.asarray(scores).tolist(), "params": params, "inner_ap": study.best_value,
                 "threshold": study.best_trial.user_attrs["threshold"]}
            log.info("[%s] fold %d decision threshold (inner-CV F1-optimal): %.3f",
                     spec.name, k + 1, f["threshold"])
            if path is not None:
                _save_fold(path, f)
        oof[te], fold[te], threshold[te] = f["scores"], k, f["threshold"]
        result.best_params.append(f["params"])
        result.inner_scores.append(f["inner_ap"])

    return result
