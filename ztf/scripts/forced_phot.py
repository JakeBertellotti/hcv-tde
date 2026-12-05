"""Read ZTF forced-photometry (ZFPS) light curves for the shortlist and test each candidate with
the full history, including the epochs where alerts were never issued.

    python -I scripts/forced_phot.py                 (after saving the ZFPS *_lc.txt files)

Put the files from the ZFPS email in data/forced_phot/. Each is matched to its candidate by
position. Per candidate:
  - quality cuts and baseline correction as in the ZFPS guide (Masci et al. 2023): good
    processing status, seeing <= 4", pixel noise <= 25, no bad-image bits; then the median flux
    of the quiet epochs is subtracted per reference image (field/CCD/quadrant/filter)
  - pre-flare activity: >= 3 epochs at 5 sigma in one band more than 60 days before the main
    flare's rise (an AGN or a variable star flickers; a TDE host is quiet)
  - separate episodes: >= 5-sigma bursts separated by >= 200 quiet days (a TDE flares once)
  - rise time and peak g-r from the forced points; colour change over the decline
  - P(TDE) from the final classifier, using the >= 5-sigma forced points as detections
  - a plot of the whole light curve in microjansky

Writes data/forced_phot/summary.csv and data/forced_phot/plots/<oid>.png.
"""
import glob
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tdeclf.config import load_config
from tdeclf.dataset import build_dataset
from tdeclf.features import FEATURE_COLUMNS, extract_features
from tdeclf.labels import angular_sep_arcsec
from tdeclf.search import final_model, median_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fp")
DIR = Path("data/forced_phot")
BANDS = {"ZTF_g": "g", "ZTF_r": "r", "ZTF_i": "i"}
COLOURS = {"g": "tab:green", "r": "tab:red", "i": "goldenrod"}
BAD_INFOBITS = 33554432           # ZFPS guide: images with infobitssci >= 2**25 are unusable


def read_zfps(path: Path):
    """One ZFPS *_lc.txt file -> (ra, dec, table)."""
    text = Path(path).read_text()
    ra = float(re.search(r"R\.A\.\s*=\s*([-\d.]+)", text).group(1))
    dec = float(re.search(r"Dec\.\s*=\s*([-\d.]+)", text).group(1))
    lines = text.splitlines()
    h = next(i for i, l in enumerate(lines) if "sindex," in l)      # the column-name line
    cols = [c.strip(" ,") for c in lines[h].lstrip("# ").split() if c.strip(" ,")]
    rows = [l.split() for l in lines[h + 1:] if l.strip() and not l.lstrip().startswith("#")]
    t = pd.DataFrame(rows, columns=cols)
    for c in t.columns:
        if c not in ("filter", "procstatus"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
    return ra, dec, t


def clean(t: pd.DataFrame) -> pd.DataFrame:
    """Quality cuts, flux in microjansky (AB zero point 23.9)."""
    ok = (t["procstatus"].astype(str).str.strip().isin(["0", "57", "56"])
          & (t["infobitssci"] < BAD_INFOBITS) & (t["scisigpix"] <= 25) & (t["sciinpseeing"] <= 4)
          & t["forcediffimflux"].gt(-99998) & t["forcediffimfluxunc"].gt(0))
    if "diffimgstatus" in t:                                  # newer files flag bad difference images
        ok &= t["diffimgstatus"] == 1
    t = t[ok].copy()
    if t.empty:
        return t
    scale = 10 ** (-0.4 * (t["zpdiff"] - 23.9))
    t["flux"] = t["forcediffimflux"] * scale
    t["flux_err"] = t["forcediffimfluxunc"] * scale
    t["band"] = t["filter"].map(BANDS)
    t["mjd"] = t["jd"] - 2400000.5
    t["ref"] = t[["field", "ccdid", "qid", "filter"]].astype(str).agg("_".join, axis=1)
    return t.dropna(subset=["band"]).sort_values("mjd")


def main_flare(t: pd.DataFrame, snr=5.0):
    """Peak epoch and window of the brightest flare: from the first to the last >= snr point
    that is connected to the peak without a quiet gap of 200 days."""
    det = t[t["flux"] / t["flux_err"] >= snr]
    if det.empty:
        return None
    peak = det.loc[det["flux"].idxmax(), "mjd"]
    m = det["mjd"].to_numpy()
    lo = hi = np.searchsorted(m, peak)
    while lo > 0 and m[lo] - m[lo - 1] < 200:
        lo -= 1
    hi = min(hi, len(m) - 1)
    while hi < len(m) - 1 and m[hi + 1] - m[hi] < 200:
        hi += 1
    return peak, m[lo], m[hi]


def baseline(t: pd.DataFrame, window) -> pd.DataFrame:
    """Subtract, per reference image, the median flux of epochs outside the flare (padded by
    60 days). References built from images taken during the flare would otherwise bias it."""
    t = t.copy()
    if window is None:
        return t.assign(baseline=0.0)
    _, start, end = window
    quiet = (t["mjd"] < start - 60) | (t["mjd"] > end + 200)
    for ref, g in t.groupby("ref"):
        q = g[quiet.loc[g.index]]
        if len(q) >= 10:
            off = np.median(q["flux"])
            t.loc[g.index, "flux"] -= off
            t.loc[g.index, "baseline"] = off
    return t


def episodes(t: pd.DataFrame, snr=5.0, gap=200.0):
    """Groups of >= 2 points at >= snr separated by >= gap days without such points."""
    det = t[t["flux"] / t["flux_err"] >= snr].sort_values("mjd")
    if det.empty:
        return []
    groups, cur = [], [det.iloc[0]]
    for _, r in det.iloc[1:].iterrows():
        if r["mjd"] - cur[-1]["mjd"] >= gap:
            groups.append(cur)
            cur = []
        cur.append(r)
    groups.append(cur)
    return [(g[0]["mjd"], g[-1]["mjd"], len(g)) for g in groups if len(g) >= 2]


def as_detections(oid, t, snr=5.0):
    """Forced points at >= snr, in the alert-style format the feature extractor expects."""
    d = t[t["flux"] / t["flux_err"] >= snr].copy()
    d["mag"] = 23.9 - 2.5 * np.log10(d["flux"])
    d["mag_err"] = 1.0857 * d["flux_err"] / d["flux"]
    d["isdiffpos"] = 1
    d["distnr"] = d["dnearestrefsrc"] if "dnearestrefsrc" in d else np.nan
    d["oid"] = oid
    return d[["oid", "mjd", "band", "mag", "mag_err", "isdiffpos", "distnr", "flux", "flux_err"]]


def plot(oid, t, window, eps, path):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for b, g in t.groupby("band"):
        ax.errorbar(g["mjd"], g["flux"], g["flux_err"], fmt=".", ms=3, lw=0.5, color=COLOURS[b],
                    alpha=0.7, label=f"ZTF {b}")
    if window:
        ax.axvspan(window[1], window[2], color="0.9", zorder=0, label="main flare")
    for s, e, n in eps:
        ax.axvline(s, color="0.5", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("MJD"); ax.set_ylabel("difference flux (microjansky)")
    ax.set_title(f"{oid}: ZTF forced photometry, {len(eps)} separate episode(s) at 5 sigma", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    cfg = load_config("config.yaml")
    targets = pd.read_csv("data/search/forced_phot_targets.csv")
    files = sorted(glob.glob(str(DIR / "**" / "*lc.txt"), recursive=True))
    if not files:
        raise SystemExit(f"No ZFPS *_lc.txt files under {DIR}/")
    params = median_params(Path("outputs/best_params_lgbm.json"))
    model = final_model(build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                                      max_peak_mag=cfg.dataset.max_peak_mag,
                                      min_detections=cfg.dataset.min_detections), params, cfg.cv.seed)
    fkw = {"min_points": cfg.features.min_points_per_band, "color_window": cfg.features.color_pair_window_days,
           "slope_window": cfg.features.color_slope_window_days, "t0_fixed": cfg.features.decay_t0_days}
    (DIR / "plots").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        ra, dec, raw = read_zfps(Path(f))
        sep = angular_sep_arcsec(ra, dec, targets["ra"].to_numpy(), targets["dec"].to_numpy())
        if sep.min() > 2:
            log.warning("%s matches no target (nearest %.1f\")", f, sep.min())
            continue
        oid = targets["oid"].iloc[int(np.argmin(sep))]
        if any(r["oid"] == oid for r in rows):          # the same light curve saved twice
            continue
        t = clean(raw)
        if t.empty:
            log.warning("%s (%s): no epochs pass the quality cuts (%d before)", oid, f, len(raw))
            rows.append(dict(oid=oid, n_epochs=0))
            continue
        window = main_flare(t)
        t = baseline(t, window)
        window = main_flare(t)
        eps = episodes(t)
        res = dict(oid=oid, n_epochs=len(t), n_5sigma=int((t["flux"] / t["flux_err"] >= 5).sum()),
                   n_episodes=len(eps), episodes=json.dumps([[round(s), round(e), n] for s, e, n in eps]))
        if window:
            peak, start, end = window
            pre = t[t["mjd"] < start - 60]
            pre_det = pre[pre["flux"] / pre["flux_err"] >= 5].groupby("band").size()
            res.update(peak_mjd=peak, flare_days=end - start, pre_flare_epochs=len(pre),
                       pre_flare_5sigma_max_per_band=int(pre_det.max()) if len(pre_det) else 0)
            res["pre_flare_active"] = res["pre_flare_5sigma_max_per_band"] >= 3
        det = as_detections(oid, t)
        feats, _ = extract_features(det, **fkw)
        res.update({k: feats.get(k) for k in ("g_rise_time", "g_decay_index", "peak_gr", "color_slope")})
        if feats.get("n_det", 0) >= cfg.dataset.min_detections:
            res["p_tde_forced"] = float(model.predict_proba(pd.DataFrame([feats])[FEATURE_COLUMNS].astype(float))[:, 1][0])
        plot(oid, t, window, eps, DIR / "plots" / f"{oid}.png")
        t.to_parquet(DIR / f"{oid}.parquet", index=False)
        rows.append(res)
    out = pd.DataFrame(rows).merge(targets[["oid", "tier"]], on="oid", how="left")
    out.to_csv(DIR / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
