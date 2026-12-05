from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .features import extract_features, select_flare  # noqa: E402
from .lightcurves import ZP_UJY  # noqa: E402

BAND_COLORS = {"g": "#2a9d8f", "r": "#e76f51"}


def plot_confusion(cm: dict, title: str, path: Path) -> None:
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > m.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["non-TDE", "TDE"])
    ax.set_yticks([0, 1], ["non-TDE", "TDE"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=name)
    ax.axhline(y.mean(), color="grey", ls=":", lw=1, label="base rate")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lightcurve(lc: pd.DataFrame, title: str, path: Path, **feat_kwargs) -> None:
    """Detections (mag) with the fitted rise + power-law decay model per band."""
    lc = select_flare(lc)
    feats, fits = extract_features(lc, **feat_kwargs)
    t_ref = feats.get("g_tp") if np.isfinite(feats.get("g_tp", np.nan)) else lc["mjd"].min()

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for band, color in BAND_COLORS.items():
        d = lc[(lc["band"] == band) & (lc["flux"] > 0)]
        ax.errorbar(d["mjd"] - t_ref, d["mag"], d["mag_err"], fmt="o", ms=3, color=color,
                    label=f"ZTF {band}", alpha=0.8)
        if fits[band].ok:
            tt = np.linspace(lc["mjd"].min(), lc["mjd"].max(), 400)
            f = fits[band].evaluate(tt)
            ok = f > 0
            ax.plot(tt[ok] - t_ref, ZP_UJY - 2.5 * np.log10(f[ok]), color=color, lw=1.5)
    ax.invert_yaxis()
    ax.set_xlabel("Days from g-band peak")
    ax.set_ylabel("Magnitude")
    ax.set_title(title, fontsize=9)
    txt = (f"rise {feats['g_rise_time']:.0f} d   p {feats['g_decay_index']:.2f}   "
           f"g-r {feats['peak_gr']:.2f}   dc/dt {feats['color_slope']:.2f}/100d   "
           f"offset {feats['host_offset']:.2f}\"")
    ax.text(0.01, 0.02, txt, transform=ax.transAxes, fontsize=7, color="#444")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_top_false_positives(table: pd.DataFrame, scores: np.ndarray, lightcurves: dict,
                             out_dir: Path, model: str, n: int = 20, **feat_kwargs) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):  # ranks change between runs; don't leave stale plots
        old.unlink()
    t = table.assign(score=scores)
    fps = t[~t["is_tde"]].sort_values("score", ascending=False).head(n)
    for rank, row in enumerate(fps.itertuples(), 1):
        label = row.bts_type if isinstance(row.bts_type, str) else row.tns_type
        title = f"#{rank} {row.oid}  true: {label}  P(TDE)={row.score:.3f}  [{model}]"
        plot_lightcurve(lightcurves[row.oid], title, out_dir / f"{rank:02d}_{row.oid}.png", **feat_kwargs)
    return fps[["oid", "bts_type", "tns_type", "score"]]
