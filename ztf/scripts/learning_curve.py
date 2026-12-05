"""LightGBM learning curve: does performance still improve with more training TDEs?

Uses the same outer folds as the main CV. In each fold, train on a stratified fraction
of that fold's training objects (fixed hyperparameters: the median of the per-fold
Optuna picks) and score the full held-out fold.

    python scripts/learning_curve.py [--threads 2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from tdeclf.config import load_config  # noqa: E402
from tdeclf.dataset import build_dataset  # noqa: E402
from tdeclf.metrics import precision_at_k  # noqa: E402
from tdeclf.models import pos_weight  # noqa: E402

FRACTIONS = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg.paths.output_dir)
    data = build_dataset(pd.read_parquet(Path(cfg.paths.work_dir) / "features.parquet"), None,
                         max_peak_mag=cfg.dataset.max_peak_mag,
                         min_detections=cfg.dataset.min_detections, group_by=cfg.cv.group_by)
    folds = pd.read_parquet(out / "oof_lgbm.parquet")["fold"].to_numpy()
    picks = json.loads((out / "best_params_lgbm.json").read_text())["params"]
    params = {k: (int(np.median([p[k] for p in picks])) if isinstance(picks[0][k], int)
                  else float(np.median([p[k] for p in picks]))) for k in picks[0]}
    print("fixed params (median of fold picks):", params)

    X, y = data.X, data.y
    rng = np.random.default_rng(0)
    rows = []
    for frac in FRACTIONS:
        for rep in range(args.repeats if frac < 1 else 1):
            oof = np.full(len(y), np.nan)
            n_tde = []
            for k in range(cfg.cv.n_splits):
                tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                # stratified subsample: same fraction of TDEs and of non-TDEs
                sub = np.concatenate([rng.choice(c, max(1, round(frac * len(c))), replace=False)
                                      for c in (tr[y[tr] == 1], tr[y[tr] == 0])])
                n_tde.append(int(y[sub].sum()))
                m = lgb.LGBMClassifier(**params, subsample_freq=1, scale_pos_weight=pos_weight(y[sub]),
                                       random_state=rep, n_jobs=args.threads, verbose=-1)
                m.fit(X.iloc[sub], y[sub])
                oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            rows.append({"fraction": frac, "train_tdes": float(np.mean(n_tde)),
                         "ap": average_precision_score(y, oof), "p_at_50": precision_at_k(y, oof, 50)})
        r = pd.DataFrame(rows)
        r = r[r.fraction == frac]
        print(f"{frac:4.0%} of training data (~{r.train_tdes.mean():.0f} TDEs/fold): "
              f"AP {r.ap.mean():.3f} ± {r.ap.std() if len(r) > 1 else 0:.3f}   P@50 {r.p_at_50.mean():.2f}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "learning_curve.csv", index=False)
    g = res.groupby("fraction").agg(tdes=("train_tdes", "mean"), ap=("ap", "mean"), sd=("ap", "std"),
                                    p50=("p_at_50", "mean")).fillna(0)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(g.tdes, g.ap, yerr=g.sd, marker="o", color="#2a78d6", capsize=3, lw=2, label="average precision")
    ax.plot(g.tdes, g.p50, marker="s", color="#eb6834", lw=2, ls="--", label="precision@50")
    ax.set_xlabel("TDEs in each fold's training set")
    ax.set_ylim(0, 1)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("LightGBM learning curve (out-of-fold)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    print(f"-> {out / 'learning_curve.csv'}, learning_curve.png")


if __name__ == "__main__":
    main()
