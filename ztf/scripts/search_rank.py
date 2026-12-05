"""Score the faint-regime TNS test set and the unclassified ALeRCE transient pool with one
LightGBM trained on the full labelled set; write the ranked candidate list and plots.

    python scripts/search_rank.py        (after scripts/search_download.py)

Outputs in data/search/:
  test_scores.parquet, test_report.json   honest test: TNS-classified, never trained on
  candidates.csv                          unclassified pool, ranked by P(TDE)
  plots/NN_<oid>.png                      light curves of the top candidates
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tdeclf.config import load_config
from tdeclf.dataset import build_dataset
from tdeclf.features import FEATURE_COLUMNS
from tdeclf.labels import angular_sep_arcsec
from tdeclf.lightcurves import LightCurveStore
from tdeclf.metrics import precision_at_k
from tdeclf.plots import plot_lightcurve
from tdeclf.search import featurize, final_model, median_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("search")
cfg = load_config("config.yaml")
out = Path("data/search")
fkw = {"min_points": cfg.features.min_points_per_band, "color_window": cfg.features.color_pair_window_days,
       "slope_window": cfg.features.color_slope_window_days, "t0_fixed": cfg.features.decay_t0_days}
NUCLEAR_ARCSEC = 1.0      # ZTF astrometry ~0.1-0.3"; confirmed TDEs had a median host offset of 0.20"

# 1. Final model: the full labelled training set, median of the per-fold Optuna settings.
train = build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                      max_peak_mag=cfg.dataset.max_peak_mag, min_detections=cfg.dataset.min_detections)
params = median_params(Path("outputs/best_params_lgbm.json"))
model = final_model(train, params, cfg.cv.seed)
thr = float(np.median(pd.read_parquet("outputs/oof_lgbm.parquet")["threshold"].unique()))
log.info("Final model: %d objects (%d TDEs); decision threshold %.3f (median of the CV folds)",
         len(train), int(train.y.sum()), thr)

store = LightCurveStore(cfg.paths.cache_dir)
pool = pd.read_parquet(out / "pool_labelled.parquet")
test = pd.read_parquet(out / "tns_test.parquet")

# 2. Honest test: TNS-classified transients the model never trained on (mostly fainter than BTS).
lcs = store.load_many(test["oid"])
tf = featurize(test["oid"], lcs, fkw, cfg.dataset.min_detections).merge(test, on="oid")
tf["p_tde"] = model.predict_proba(tf[FEATURE_COLUMNS].astype(float))[:, 1]
tf.to_parquet(out / "test_scores.parquet", index=False)
y, p = tf["tde"].astype(int).to_numpy(), tf["p_tde"].to_numpy()
report = {
    "n": int(len(tf)), "n_tde": int(y.sum()), "base_rate": float(y.mean()),
    "average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
    "precision_at_20": precision_at_k(y, p, 20), "precision_at_50": precision_at_k(y, p, 50),
    "threshold": thr, "recall_at_threshold": float((p[y == 1] >= thr).mean()),
    "false_alarms_at_threshold": int(((p >= thr) & (y == 0)).sum()),
    "precision_at_threshold": float(y[p >= thr].mean()) if (p >= thr).any() else float("nan"),
    "n_test_excluded_by_quality_cuts": int(len(test) - len(tf)),
    "top_false_alarm_types": tf[(p >= thr) & (y == 0)]["type"].value_counts().head(8).to_dict(),
}
(out / "test_report.json").write_text(json.dumps(report, indent=2))
log.info("Faint-regime test: %s", json.dumps({k: v for k, v in report.items() if k != "top_false_alarm_types"}))

# 3. The unclassified pool.
cand_ids = pool.loc[~pool["in_training"] & pool["tns_type"].isna(), "oid"]
# ZTF sometimes gives one transient two object IDs (ZTF22aafujzv = ZTF22aadesap = TDE 2022fpx):
# drop candidates sitting on a labelled object, which the oid check above misses.
labelled = pd.read_parquet("data/work/labels.parquet").dropna(subset=["ra", "dec"])
pos = pool.set_index("oid").loc[cand_ids, ["ra", "dec"]]
twin = {}
for o, r in pos.iterrows():
    sep = angular_sep_arcsec(r.ra, r.dec, labelled["ra"].to_numpy(), labelled["dec"].to_numpy())
    nearest = labelled["oid"].iloc[int(np.argmin(sep))]
    if sep.min() <= cfg.labels.match_radius_arcsec and nearest != o:
        twin[o] = nearest
log.info("Dropped %d candidates that duplicate a labelled object: %s", len(twin), twin)
cand_ids = cand_ids[~cand_ids.isin(twin)]
lcs = store.load_many(cand_ids)
cf = featurize(cand_ids, lcs, fkw, cfg.dataset.min_detections).merge(pool, on="oid")
if cf.empty:
    raise SystemExit("No candidate light curves available yet: run scripts/search_download.py first")
cf["p_tde"] = model.predict_proba(cf[FEATURE_COLUMNS].astype(float))[:, 1]
cf["nuclear"] = cf["host_offset"] <= NUCLEAR_ARCSEC
cf["above_threshold"] = cf["p_tde"] >= thr
cf = cf.sort_values("p_tde", ascending=False).reset_index(drop=True)
cf.insert(0, "rank", np.arange(1, len(cf) + 1))
lead = ["rank", "oid", "p_tde", "above_threshold", "nuclear", "host_offset", "alerce_top_tde", "alerce_tde_prob",
        "g_rise_time", "g_decay_index", "peak_gr", "color_slope", "g_peak_mag", "r_peak_mag", "n_det", "ra", "dec",
        "firstmjd"]
cf = cf[[c for c in lead if c in cf] + [c for c in cf.columns if c not in lead]]
cf.to_csv(out / "candidates.csv", index=False)
n_avail = sum(1 for o in cand_ids if o in lcs and not lcs[o].empty)
log.info("Pool: %d unclassified, %d with ALeRCE light curves, %d pass quality cuts; %d above threshold "
         "(%d of them nuclear, %d also ALeRCE-top TDE)", len(cand_ids), n_avail, len(cf),
         int(cf["above_threshold"].sum()), int((cf["above_threshold"] & cf["nuclear"]).sum()),
         int((cf["above_threshold"] & cf["alerce_top_tde"]).sum()))

plots = out / "plots"
plots.mkdir(exist_ok=True)
for f in plots.glob("*.png"):
    f.unlink()
for r in cf.head(50).itertuples():
    title = (f"#{r.rank} {r.oid}  P(TDE)={r.p_tde:.3f}  offset {r.host_offset:.2f}\""
             f"{'  ALeRCE: TDE' if r.alerce_top_tde else ''}")
    plot_lightcurve(lcs[r.oid], title, plots / f"{r.rank:02d}_{r.oid}.png", **fkw)
log.info("Wrote %s and %d plots", out / "candidates.csv", min(50, len(cf)))
