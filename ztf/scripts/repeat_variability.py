"""Does the classifier learn that TDEs flare once? A controlled comparison.

Forced photometry showed AGN and variable stars scoring P(TDE) > 0.9: the features only
describe the fitted flare window, and the training set (BTS + TNS TDEs) has no AGN or
variable stars to learn from. Two fixes, tried separately and together:

  history    add n_episodes, pre_flare_det, det_span (computed on the whole light curve)
  negatives  add TNS-classified repeat variables (AGN, QSO, CV, Varstar, M dwarf) as non-TDEs

Configurations (LightGBM, median of the tuned settings, the same 5 stratified folds):
  A  current features, current data          D  history + negatives
  B  history only                             E  history + negatives, without peak magnitudes
  C  negatives only                           F  as D, without det_span (long TDE tails)

The new negatives skip the 18.5 mag cut (AGN variability is mostly fainter), so a model
could learn "faint => not a TDE"; E drops the peak magnitudes to test whether that matters.

Reports out-of-fold AP and precision@50 on the original labelled set (must not get worse),
the scores the repeat variables get, and re-scores the 36 shortlist candidates from their
ZTF forced photometry.

    python scripts/repeat_variability.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from tdeclf.config import load_config
from tdeclf.dataset import build_dataset
from tdeclf.features import FLARE_COLUMNS, HISTORY_COLUMNS, extract_features, history_features
from tdeclf.lightcurves import LightCurveStore
from tdeclf.metrics import precision_at_k
from tdeclf.models import pos_weight
from tdeclf.search import median_params

sys.path.insert(0, str(Path(__file__).parent))
from forced_phot import as_detections  # noqa: E402

REPEATER_TYPES = ["AGN", "QSO", "CV", "Varstar", "M dwarf"]
ZTF_ID_RE = re.compile(r"ZTF\d{2}[a-z]{7}")
OUT = Path("outputs/repeat_variability")
NO_MAG = [c for c in FLARE_COLUMNS if not c.endswith("_peak_mag")]
CONFIGS = {
    "A": (FLARE_COLUMNS, False),
    "B": (FLARE_COLUMNS + HISTORY_COLUMNS, False),
    "C": (FLARE_COLUMNS, True),
    "D": (FLARE_COLUMNS + HISTORY_COLUMNS, True),
    "E": (NO_MAG + HISTORY_COLUMNS, True),
    "F": (FLARE_COLUMNS + ["n_episodes", "pre_flare_det"], True),
}


def repeat_negatives(tns_csv: str, exclude: set) -> pd.DataFrame:
    """TNS objects of a repeat-variable type with a ZTF name, not already labelled."""
    tns = pd.read_csv(tns_csv, skiprows=1, low_memory=False,
                      usecols=["name_prefix", "name", "type", "internal_names", "ra", "declination"])
    tns = tns[tns["type"].isin(REPEATER_TYPES)]
    tns["oid"] = tns["internal_names"].astype(str).map(lambda s: (ZTF_ID_RE.findall(s) or [None])[0])
    tns = tns[tns["oid"].notna() & ~tns["oid"].isin(exclude)].drop_duplicates("oid")
    return pd.DataFrame({"oid": tns["oid"], "iau_name": tns["name_prefix"] + " " + tns["name"],
                         "ra": tns["ra"], "dec": tns["declination"], "bts_type": None,
                         "tns_type": tns["type"], "source": "tns_neg", "is_tde": False})


def fit(X, y, params, seed):
    m = lgb.LGBMClassifier(**params, subsample_freq=1, scale_pos_weight=pos_weight(y),
                           random_state=seed, verbose=-1, n_jobs=2)
    return m.fit(X, y)


def main():
    cfg = load_config("config.yaml")
    store = LightCurveStore(cfg.paths.cache_dir)
    fkw = {"min_points": cfg.features.min_points_per_band, "color_window": cfg.features.color_pair_window_days,
           "slope_window": cfg.features.color_slope_window_days, "t0_fixed": cfg.features.decay_t0_days}
    OUT.mkdir(parents=True, exist_ok=True)

    base = build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                         max_peak_mag=cfg.dataset.max_peak_mag, min_detections=cfg.dataset.min_detections).table
    hist = pd.DataFrame([{"oid": o, **history_features(store.get(o))} for o in base["oid"]])
    base = base.merge(hist, on="oid")

    neg = repeat_negatives(cfg.paths.tns_csv, set(pd.read_parquet("data/work/labels.parquet")["oid"]))
    rows = []
    for o in neg["oid"]:
        if store.has(o):
            f, _ = extract_features(store.get(o), **fkw)
            rows.append({"oid": o, **f})
    neg = neg.merge(pd.DataFrame(rows), on="oid")
    neg = neg[(neg["n_det"] >= cfg.dataset.min_detections)
              & neg[["g_peak_mag", "r_peak_mag"]].notna().any(axis=1)]
    print(f"original set: {len(base)} objects ({int(base['is_tde'].sum())} TDEs); "
          f"repeat-variable negatives added: {len(neg)}")
    print(neg["tns_type"].value_counts().to_string())

    data = pd.concat([base, neg], ignore_index=True)
    data["is_rep"] = data["source"] == "tns_neg"
    y = data["is_tde"].astype(int).to_numpy()
    strat = y + 2 * data["is_rep"].to_numpy()          # keep TDEs and repeaters spread over folds
    params = median_params(Path("outputs/best_params_lgbm.json"))

    oof = {k: np.zeros(len(data)) for k in CONFIGS}
    for seed in (0, 1, 2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(data, strat):
            for k, (cols, with_neg) in CONFIGS.items():
                tr_k = tr if with_neg else tr[~data["is_rep"].to_numpy()[tr]]
                m = fit(data.loc[tr_k, cols].astype(float), y[tr_k], params, seed)
                oof[k][te] += m.predict_proba(data.loc[te, cols].astype(float))[:, 1] / 3

    orig = ~data["is_rep"].to_numpy()
    rep = data["is_rep"].to_numpy()
    summary = []
    for k in CONFIGS:
        s = oof[k]
        summary.append({"config": k, "features": len(CONFIGS[k][0]), "with_negatives": CONFIGS[k][1],
                        "AP_original": average_precision_score(y[orig], s[orig]),
                        "P@50_original": precision_at_k(y[orig], s[orig], 50),
                        "AP_with_repeaters": average_precision_score(y, s),
                        "P@50_with_repeaters": precision_at_k(y, s, 50),
                        "repeaters_median_score": float(np.median(s[rep])),
                        "repeaters_above_0.5": float(np.mean(s[rep] > 0.5)),
                        "TDEs_above_0.5": float(np.mean(s[y == 1] > 0.5))})
    summary = pd.DataFrame(summary)
    data.assign(**{f"oof_{k}": v for k, v in oof.items()}).drop(columns=["iau_name"]).to_parquet(
        OUT / "oof.parquet", index=False)

    # Re-score the shortlist from forced photometry, with each configuration trained on all data.
    targets = pd.read_csv("data/search/forced_phot_targets.csv")
    fp = pd.read_csv("data/forced_phot/summary.csv")
    feats = []
    for oid in targets["oid"]:
        p = Path(f"data/forced_phot/{oid}.parquet")
        if p.exists():
            f, _ = extract_features(as_detections(oid, pd.read_parquet(p)), **fkw)
            if f.get("n_det", 0) >= cfg.dataset.min_detections:
                feats.append({"oid": oid, **f})
    feats = pd.DataFrame(feats)
    for k, (cols, with_neg) in CONFIGS.items():
        rows_k = np.ones(len(data), bool) if with_neg else orig
        m = fit(data.loc[rows_k, cols].astype(float), y[rows_k], params, 0)
        feats[f"p_{k}"] = m.predict_proba(feats[cols].astype(float))[:, 1]
    short = feats[["oid", "n_episodes", "pre_flare_det", "det_span"] + [f"p_{k}" for k in CONFIGS]].merge(
        fp[["oid", "n_episodes", "pre_flare_active"]].rename(columns={"n_episodes": "fp_episodes"}), on="oid")
    short.to_csv(OUT / "shortlist_rescored.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary.to_dict("records"), indent=2))

    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print(short.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
