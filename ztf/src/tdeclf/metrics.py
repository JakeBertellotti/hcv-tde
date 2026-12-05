from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of TDEs among the k highest-scoring objects (a follow-up list of size k)."""
    k = min(k, len(y))
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y[top].mean())


def classification_report(y: np.ndarray, scores: np.ndarray, threshold=0.5,
                          k: int = 50) -> dict:
    """threshold: a number, or a per-object array (e.g. each outer fold's tuned cut)."""
    pred = (scores >= np.asarray(threshold)).astype(int)
    if np.ndim(threshold):
        threshold = sorted({round(float(t), 4) for t in np.unique(threshold)})
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "n_tde": int(y.sum()),
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        f"precision_at_{k}": precision_at_k(y, scores, k),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else float("nan"),
        "base_rate": float(y.mean()),
    }
