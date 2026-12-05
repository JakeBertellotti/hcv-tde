"""LightGBM multiclass classifier trained on simulated light curves."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PrefilterConfig
from .features import extract_features
from .lightcurve import LightCurve

log = logging.getLogger(__name__)


def feature_table(lcs: list[LightCurve], pcfg: PrefilterConfig, n_jobs: int = -1) -> pd.DataFrame:
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(extract_features)(lc, pcfg) for lc in lcs)
    df = pd.DataFrame(rows)
    df.insert(0, "source_id", [lc.source_id for lc in lcs])
    return df


def _progress(every: int):
    """LightGBM callback: log train/valid loss and validation error every ``every`` rounds."""
    def cb(env):
        it = env.iteration + 1
        if every <= 0 or (it % every and it != env.end_iteration):
            return
        r = {(name, metric): val for name, metric, val, _ in env.evaluation_result_list}
        log.info("round %4d | train loss %.4f | valid loss %.4f | valid error %5.1f%%",
                 it, r.get(("train", "multi_logloss"), np.nan), r.get(("valid", "multi_logloss"), np.nan),
                 100 * r.get(("valid", "multi_error"), np.nan))
    return cb


def train(features: pd.DataFrame, labels: pd.Series, model_path: Path, seed: int = 42,
          log_every: int = 25, weights: pd.Series | None = None, origin: pd.Series | None = None,
          groups: pd.Series | None = None) -> dict:
    """Multiclass LightGBM. ``weights`` down-weights simulated examples; ``origin`` ("real"/"sim")
    adds a validation report on the real examples alone, the number that matters for HCV.
    ``groups`` keeps copies of one source (one ZTF object on several cadences) on one side of
    the validation split, so the report isn't inflated by near-duplicates."""
    import lightgbm as lgb
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    n = len(labels)
    weights = pd.Series(np.ones(n), index=labels.index) if weights is None else weights
    origin = pd.Series(["sim"] * n, index=labels.index) if origin is None else origin
    counts = labels.value_counts()
    rare = counts[counts < 10].index.tolist()
    if rare:
        log.warning("Dropping classes with <10 examples: %s", rare)
        keep = ~labels.isin(rare)
        features, labels, weights, origin = features[keep], labels[keep], weights[keep], origin[keep]
        groups = groups[keep] if groups is not None else None
    if "TDE" not in set(labels):
        raise RuntimeError("No TDE examples survived the pre-filter; cannot train.")
    classes = sorted(labels.unique())
    y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = features.drop(columns=["source_id"], errors="ignore")
    strata = pd.Series(y.astype(str), index=labels.index) + "_" + origin.astype(str)
    strata = strata.where(strata.map(strata.value_counts()) >= 2, pd.Series(y.astype(str), index=labels.index))
    if groups is not None:
        tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=strata, random_state=seed)
    w, o = weights.to_numpy(), origin.to_numpy()
    Xtr, Xva, ytr, yva, wtr, wva, otr, ova = X.iloc[tr], X.iloc[va], y[tr], y[va], w[tr], w[va], o[tr], o[va]
    model = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=2000, learning_rate=0.03, num_leaves=31,
        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=seed, verbose=-1,
    )
    model.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xtr, ytr), (Xva, yva)],
              eval_sample_weight=[wtr, wva], eval_names=["train", "valid"],
              eval_metric=["multi_logloss", "multi_error"],
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False),
                         _progress(log_every)])
    log.info("Best iteration: %d", model.best_iteration_)
    pred = model.predict(Xva)
    labels_idx = list(range(len(classes)))
    report = classification_report(yva, pred, labels=labels_idx, target_names=classes,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(yva, pred, labels=labels_idx)
    log.info("Validation report (all):\n%s", classification_report(
        yva, pred, labels=labels_idx, target_names=classes, zero_division=0))
    log.info("Confusion matrix (rows=true %s):\n%s", classes, cm)
    real_report = None
    real = ova == "real"
    if real.sum() >= 5:
        present = sorted(set(yva[real]) | set(pred[real]))
        real_report = classification_report(yva[real], pred[real], labels=present, output_dict=True,
                                            target_names=[classes[i] for i in present], zero_division=0)
        log.info("Validation report (REAL HCV sources only, n=%d):\n%s", real.sum(), classification_report(
            yva[real], pred[real], labels=present, target_names=[classes[i] for i in present], zero_division=0))

    model.booster_.save_model(str(model_path), num_iteration=model.best_iteration_)
    meta = dict(classes=classes, features=list(X.columns), report=report, confusion=cm.tolist(),
                real_report=real_report)
    model_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def predict_proba(features: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    import lightgbm as lgb

    meta = json.loads(model_path.with_suffix(".json").read_text())
    booster = lgb.Booster(model_file=str(model_path))
    X = features.reindex(columns=meta["features"]).astype(float)
    p = booster.predict(X)
    return pd.DataFrame(p, columns=[f"p_{c}" for c in meta["classes"]], index=features.index)
