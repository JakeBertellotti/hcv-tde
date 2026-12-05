"""Rubin transfer: train on labelled ZTF light curves resampled onto real Rubin cadences,
evaluate honestly, test on real TNS-classified Rubin objects, and rank Rubin candidates.

    python scripts/rubin_train.py        (after scripts/rubin_fetch.py)

Two models, because Rubin alerts don't report a host offset directly:
  with_offset  all nine features (the offset would come from a galaxy-catalogue match)
  no_offset    light curve only (what Rubin photometry alone supports)
Baseline: the ZTF-trained model applied to the same Rubin-resampled light curves, untouched.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from hcv_tde.config import TransferConfig
from hcv_tde.transfer import build_template
from tdeclf.config import load_config
from tdeclf.dataset import build_dataset
from tdeclf.features import FLARE_COLUMNS as FEATURE_COLUMNS, extract_features  # simulated single flares: no history
from tdeclf.labels import angular_sep_arcsec, is_tde_type
from tdeclf.metrics import precision_at_k
from tdeclf.models import pos_weight
from tdeclf.plots import plot_lightcurve
from tdeclf.rubin import cadences, resample, to_ztf_format
from tdeclf.search import final_model, median_params

import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rubin")
cfg = load_config("config.yaml")
out = Path("data/rubin")
rng = np.random.default_rng(cfg.cv.seed)
fkw = {"min_points": cfg.features.min_points_per_band, "color_window": cfg.features.color_pair_window_days,
       "slope_window": cfg.features.color_slope_window_days, "t0_fixed": cfg.features.decay_t0_days}
NO_OFFSET = [c for c in FEATURE_COLUMNS if c != "host_offset"]
TDE_COPIES, MAX_NON_TDE = 2000, 8000

# 1. Real Rubin cadences (extragalactic objects only; the TNS-matched ones are kept for testing).
src = pd.read_parquet(out / "sources.parquet")
ext = pd.read_parquet(out / "extragalactic_objects.parquet")
tns_obj = pd.read_parquet(out / "tns_objects.parquet")
cad = cadences(src[src["diaObjectId"].isin(set(ext["diaObjectId"]) - set(tns_obj["diaObjectId"]))])
log.info("Rubin cadences: %d objects (median %d detections, bands %s)", len(cad),
         int(np.median([len(c) for c in cad])), pd.concat(cad)["band"].value_counts().to_dict())

# 2. ZTF templates from the labelled training set.
table = build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                      max_peak_mag=cfg.dataset.max_peak_mag, min_detections=cfg.dataset.min_detections).table
tcfg = TransferConfig()
tpls = []
for r in table.itertuples():
    lc = pd.read_parquet(Path(cfg.paths.cache_dir) / f"{r.oid}.parquet")
    t = build_template(lc, r.oid, "TDE" if r.is_tde else "other", tcfg)
    if t is not None:
        tpls.append((t, float(r.host_offset) if np.isfinite(r.host_offset) else np.nan))
tde_t = [x for x in tpls if x[0].label == "TDE"]
oth_t = [x for x in tpls if x[0].label != "TDE"]
if len(oth_t) > MAX_NON_TDE:
    oth_t = [oth_t[i] for i in rng.choice(len(oth_t), MAX_NON_TDE, replace=False)]
log.info("Templates: %d TDE, %d other (used)", len(tde_t), len(oth_t))


def make_copies(items, n_total, label):
    rows, i, attempts = [], 0, 0
    while len(rows) < n_total and attempts < 30 * n_total:
        tpl, off = items[i % len(items)]
        attempts += 1
        lc, m_peak = resample(tpl, cad[rng.integers(len(cad))], rng, distnr=off)
        if lc is None:
            continue
        f, _ = extract_features(lc, **fkw)
        if f["n_det"] < cfg.dataset.min_detections or not np.isfinite([f["g_peak_mag"], f["r_peak_mag"]]).any():
            continue
        rows.append({"group": tpl.oid, "is_tde": label, "peak_mag_sim": m_peak, **f})
        i += 1
    return rows


rows = make_copies(tde_t, TDE_COPIES, 1) + make_copies(oth_t, len(oth_t), 0)
ts = pd.DataFrame(rows)
ts.to_parquet(out / "transfer_set.parquet", index=False)
log.info("Rubin-resampled training set: %d light curves (%d TDE copies of %d objects, %d other)",
         len(ts), int(ts["is_tde"].sum()), ts.loc[ts["is_tde"] == 1, "group"].nunique(), int((ts["is_tde"] == 0).sum()))

# 3. Grouped CV: transfer models vs the untouched ZTF model.
params = median_params(Path("outputs/best_params_lgbm.json"))
y, groups = ts["is_tde"].to_numpy(), ts["group"].to_numpy()
oof = {"with_offset": np.zeros(len(ts)), "no_offset": np.zeros(len(ts))}
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=cfg.cv.seed).split(ts, y, groups):
    for name, cols in (("with_offset", FEATURE_COLUMNS), ("no_offset", NO_OFFSET)):
        m = lgb.LGBMClassifier(**params, subsample_freq=1, scale_pos_weight=pos_weight(y[tr]),
                               random_state=cfg.cv.seed, verbose=-1).fit(ts[cols].iloc[tr].astype(float), y[tr])
        oof[name][va] = m.predict_proba(ts[cols].iloc[va].astype(float))[:, 1]
ztf_train = build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                          max_peak_mag=cfg.dataset.max_peak_mag, min_detections=cfg.dataset.min_detections)
ztf_model = final_model(ztf_train, params, cfg.cv.seed)
oof["ztf_model_untouched"] = ztf_model.predict_proba(ts[FEATURE_COLUMNS].astype(float))[:, 1]


def summary(p, yy, gg):
    po = pd.DataFrame({"y": yy, "p": p, "g": gg}).groupby("g").agg(y=("y", "max"), p=("p", "mean"))
    return dict(average_precision=float(average_precision_score(yy, p)), roc_auc=float(roc_auc_score(yy, p)),
                per_object_average_precision=float(average_precision_score(po["y"], po["p"])),
                per_object_base_rate=float(po["y"].mean()), recall_at_0_5=float((p[yy == 1] >= 0.5).mean()),
                false_alarm_rate_at_0_5=float((p[yy == 0] >= 0.5).mean()))


report = {"n": int(len(ts)), "base_rate": float(y.mean()),
          "cv": {k: summary(v, y, groups) for k, v in oof.items()}}
log.info("Rubin-resampled CV:\n%s", pd.DataFrame(report["cv"]).round(3).to_string())

# 4. Fully real test: Rubin objects with a TNS classification.
final = {name: lgb.LGBMClassifier(**params, subsample_freq=1, scale_pos_weight=pos_weight(y), random_state=cfg.cv.seed,
                                  verbose=-1).fit(ts[cols].astype(float), y)
         for name, cols in (("with_offset", FEATURE_COLUMNS), ("no_offset", NO_OFFSET))}
tns = pd.read_csv("data/tns_public_objects.csv", skiprows=1, low_memory=False,
                  usecols=["name_prefix", "name", "ra", "declination", "type"])
tns = tns[tns["type"].notna()]


def real_features(ids):
    rows = []
    for oid, g in src[src["diaObjectId"].isin(ids)].groupby("diaObjectId"):
        lc = to_ztf_format(oid, g["mjd"], g["band"], g["flux_njy"], g["flux_err_njy"])
        f, _ = extract_features(lc, **fkw)
        if f["n_det"] >= cfg.dataset.min_detections and np.isfinite([f["g_peak_mag"], f["r_peak_mag"]]).any():
            rows.append({"diaObjectId": oid, **f})
    return pd.DataFrame(rows)


matches = []
for r in tns_obj.itertuples():
    near = tns[(abs(tns["declination"] - r.dec) < 0.001)]
    if len(near):
        sep = angular_sep_arcsec(r.ra, r.dec, near["ra"].to_numpy(), near["declination"].to_numpy())
        j = int(np.argmin(sep))
        if sep[j] <= 2.0:
            matches.append((r.diaObjectId, f"{near['name_prefix'].iloc[j]} {near['name'].iloc[j]}", near["type"].iloc[j]))
lab = pd.DataFrame(matches, columns=["diaObjectId", "tns_name", "tns_type"])
real = real_features(lab["diaObjectId"]).merge(lab, on="diaObjectId")
real["tde"] = real["tns_type"].map(is_tde_type).astype(int)
for name, cols in (("no_offset", NO_OFFSET),):
    real[f"p_{name}"] = final[name].predict_proba(real[cols].astype(float))[:, 1]
real["p_ztf_model_untouched"] = ztf_model.predict_proba(real[FEATURE_COLUMNS].astype(float))[:, 1]
real.to_parquet(out / "real_test_scores.parquet", index=False)
rt = {"n_tns_classified_with_lightcurves": int(len(real)), "n_tde": int(real["tde"].sum()),
      "types": real["tns_type"].value_counts().head(10).to_dict()}
if real["tde"].sum() and real["tde"].sum() < len(real):
    for k in ("p_no_offset", "p_ztf_model_untouched"):
        rt[k] = dict(average_precision=float(average_precision_score(real["tde"], real[k])),
                     precision_at_10=precision_at_k(real["tde"].to_numpy(), real[k].to_numpy(), 10),
                     tde_ranks=[int(x) for x in (real[k].rank(ascending=False)[real["tde"] == 1]).tolist()])
report["real_rubin_test"] = rt
log.info("Real Rubin test: %s", json.dumps(rt))

# 5. Rubin candidates: extragalactic objects without a TNS classification.
cand_ids = set(ext["diaObjectId"]) - set(lab["diaObjectId"])
cand = real_features(cand_ids).merge(ext, on="diaObjectId")
cand["p_tde"] = final["no_offset"].predict_proba(cand[NO_OFFSET].astype(float))[:, 1]
cand = cand.sort_values("p_tde", ascending=False).reset_index(drop=True)
cand.insert(0, "rank", np.arange(1, len(cand) + 1))
cand.to_csv(out / "rubin_candidates.csv", index=False)
report["candidates"] = {"n_scored": int(len(cand)), "n_p_ge_0_5": int((cand["p_tde"] >= 0.5).sum())}
(out / "rubin_report.json").write_text(json.dumps(report, indent=2))
plots = out / "plots"
plots.mkdir(exist_ok=True)
for f in plots.glob("*.png"):
    f.unlink()
for r in cand.head(20).itertuples():
    g = src[src["diaObjectId"] == r.diaObjectId]
    lc = to_ztf_format(r.diaObjectId, g["mjd"], g["band"], g["flux_njy"], g["flux_err_njy"])
    plot_lightcurve(lc, f"#{r.rank} Rubin {r.diaObjectId}  P(TDE)={r.p_tde:.3f}", plots / f"{r.rank:02d}_{r.diaObjectId}.png", **fkw)
log.info("Candidates: %d scored, %d with P(TDE) >= 0.5 -> %s", len(cand), report["candidates"]["n_p_ge_0_5"],
         out / "rubin_candidates.csv")
