"""Out-of-fold feature importances for the LightGBM model.

For each outer CV fold, refit LightGBM on that fold's training objects with the
hyperparameters Optuna chose for it (outputs/best_params_lgbm.json), then measure
on the fold's held-out objects:

  * SHAP values (LightGBM's built-in pred_contrib): per-object push on the log-odds
  * permutation importance: drop in average precision when one feature is shuffled
  * gain: total loss reduction from splits on the feature (training-side)

    python scripts/feature_importance.py [--threads 2]

Writes outputs/feature_importance.csv, outputs/feature_importance.png and
outputs/shap_summary.png.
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
from tdeclf.features import FEATURE_COLUMNS  # noqa: E402
from tdeclf.models import pos_weight  # noqa: E402

LABELS = {
    "g_rise_time": "rise time (g)", "r_rise_time": "rise time (r)",
    "g_decay_index": "decay index (g)", "r_decay_index": "decay index (r)",
    "g_peak_mag": "peak mag (g)", "r_peak_mag": "peak mag (r)",
    "peak_gr": "peak g-r", "color_slope": "colour slope", "host_offset": "host offset",
    "n_episodes": "separate episodes", "pre_flare_det": "pre-flare detections",
    "det_span": "detection span",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=10, help="permutation repeats per fold")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg.paths.output_dir)
    data = build_dataset(pd.read_parquet(Path(cfg.paths.work_dir) / "features.parquet"), None,
                         max_peak_mag=cfg.dataset.max_peak_mag,
                         min_detections=cfg.dataset.min_detections, group_by=cfg.cv.group_by)
    oof = pd.read_parquet(out / "oof_lgbm.parquet")
    if not (oof["oid"].to_numpy() == data.table["oid"].to_numpy()).all():
        raise SystemExit("oof_lgbm.parquet doesn't match the current dataset; rerun `tdeclf train -m lgbm`")
    params = json.loads((out / "best_params_lgbm.json").read_text())["params"]

    X, y, folds = data.X, data.y, oof["fold"].to_numpy()
    rng = np.random.default_rng(0)
    shap = np.zeros((len(X), len(FEATURE_COLUMNS)))
    perm = {f: [] for f in FEATURE_COLUMNS}
    gain = np.zeros(len(FEATURE_COLUMNS))

    for k, p in enumerate(params):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        model = lgb.LGBMClassifier(**p, subsample_freq=1, scale_pos_weight=pos_weight(y[tr]),
                                   random_state=cfg.cv.seed + k, n_jobs=args.threads, verbose=-1)
        model.fit(X.iloc[tr], y[tr])
        Xte = X.iloc[te]
        shap[te] = model.predict(Xte, pred_contrib=True)[:, :-1]  # last column is the bias
        g = model.booster_.feature_importance("gain")
        gain += g / g.sum() / len(params)

        base = average_precision_score(y[te], model.predict_proba(Xte)[:, 1])
        for j, f in enumerate(FEATURE_COLUMNS):
            for _ in range(args.repeats):
                Xp = Xte.copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                perm[f].append(base - average_precision_score(y[te], model.predict_proba(Xp)[:, 1]))
        print(f"fold {k + 1}: AP {base:.3f}")

    mean_abs = np.abs(shap).mean(0)
    tde_push = shap[y == 1].mean(0)  # average push on true TDEs (+ = towards TDE)
    # Direction: does a high feature value push towards TDE? (rank correlation, NaN-safe)
    direction = []
    for j, f in enumerate(FEATURE_COLUMNS):
        ok = X[f].notna().to_numpy()
        direction.append(pd.Series(X[f].to_numpy()[ok]).rank().corr(pd.Series(shap[ok, j]).rank()))

    table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "label": [LABELS[f] for f in FEATURE_COLUMNS],
        "mean_abs_shap": mean_abs,
        "mean_shap_on_tdes": tde_push,
        "high_value_pushes": ["-> TDE" if d > 0.2 else "-> not TDE" if d < -0.2 else "mixed" for d in direction],
        "value_shap_rank_corr": direction,
        "perm_ap_drop": [np.mean(perm[f]) for f in FEATURE_COLUMNS],
        "perm_ap_drop_std": [np.std(perm[f]) for f in FEATURE_COLUMNS],
        "gain_share": gain,
        "missing_frac": X.isna().mean().to_numpy(),
    }).sort_values("mean_abs_shap", ascending=False)
    table.to_csv(out / "feature_importance.csv", index=False)
    print(table.drop(columns="feature").round(3).to_string(index=False))

    _plot_bars(table, out / "feature_importance.png")
    _plot_shap_summary(X, shap, y, table["feature"].tolist(), out / "shap_summary.png")
    print(f"-> {out / 'feature_importance.csv'}, feature_importance.png, shap_summary.png")


def _plot_bars(table, path):
    t = table.iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    specs = [("mean_abs_shap", None, "mean |SHAP| (log-odds)"),
             ("perm_ap_drop", "perm_ap_drop_std", "AP drop when shuffled"),
             ("gain_share", None, "share of split gain")]
    for ax, (col, err, title) in zip(axes, specs):
        ax.barh(t["label"], t[col], xerr=t[err] if err else None, color="#2a78d6", height=0.6,
                error_kw={"elinewidth": 1, "ecolor": "#898781"})
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("LightGBM feature importance (out-of-fold, 5 outer folds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_shap_summary(X, shap, y, order, path):
    """Beeswarm-style: one row per feature, x = SHAP, colour = feature value percentile.
    TDEs drawn on top with a dark outline."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(0)
    for row, f in enumerate(order[::-1]):
        j = FEATURE_COLUMNS.index(f)
        v = X[f].to_numpy()
        pct = pd.Series(v).rank(pct=True).to_numpy()
        jitter = rng.normal(0, 0.12, len(v))
        for mask, size, edge, z in ((y == 0, 3, "none", 1), (y == 1, 18, "black", 2)):
            c = np.where(np.isnan(pct[mask]), 0.5, pct[mask])
            colors = [(0.6, 0.6, 0.6, 0.5) if np.isnan(p) else cmap(cc)
                      for p, cc in zip(pct[mask], c)]
            ax.scatter(shap[mask, j], row + jitter[mask], s=size, c=colors,
                       edgecolors=edge, linewidths=0.5, zorder=z, rasterized=True)
    ax.set_yticks(range(len(order)), [LABELS[f] for f in order[::-1]])
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.set_xlabel("SHAP value (push on log-odds; right = more TDE-like)")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("feature value")
    ax.set_title("Per-object SHAP values (outlined = true TDEs, grey = missing)", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
