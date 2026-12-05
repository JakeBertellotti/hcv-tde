"""Do known TDEs with long fading tails lose score because the history features misread them?

The first history features (n_episodes, pre_flare_det, det_span) count seasonal gaps in a fading
tail as new episodes and treat a multi-year tail as long-lived variability. A second version:

  n_rebright     later groups (after >= 200 quiet days) whose peak flux is >= 1.5x the flux at
                 which the previous group ended: a fading tail resumed after a seasonal gap is not
                 an outburst, an AGN or CV flare is
  pre_flare_nights  distinct nights with detections more than 150 days before the peak
  rise_span      first detection to peak [days]: a long tail after a TDE is normal, a long history
                 before its peak is not

Compares, on the same folds (LightGBM, median tuned settings, 3 seeds x 5 folds):
  A  flare features only, no repeat-variable negatives (the old classifier)
  D  + history v1, + negatives (the current production classifier)
  G  + history v2, + negatives

    python scripts/history_v2_check.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from tdeclf.config import load_config
from tdeclf.dataset import build_dataset
from tdeclf.features import FLARE_COLUMNS, HISTORY_COLUMNS, extract_features
from tdeclf.lightcurves import LightCurveStore
from tdeclf.metrics import precision_at_k
from tdeclf.search import median_params

sys.path.insert(0, str(Path(__file__).parent))
from forced_phot import as_detections  # noqa: E402
from repeat_variability import fit  # noqa: E402

V2 = ["n_rebright", "pre_flare_nights", "rise_span"]
GAP, REBRIGHT = 200.0, 1.5
DROPPED = ["ZTF22abegjtx", "ZTF19aaniqrr", "ZTF20abwtifz", "ZTF21aanxhjv", "ZTF18aabdajx",
           "ZTF22aadesap", "ZTF23abgnxfv", "ZTF21abhrchb"]
OUT = Path("outputs/repeat_variability")


def history_v2(lc: pd.DataFrame) -> dict:
    pos = lc[lc["flux"] > 0].sort_values("mjd")
    if pos.empty:
        return dict.fromkeys(V2, np.nan)
    t, f = pos["mjd"].to_numpy(), pos["flux"].to_numpy()
    t_peak = t[np.argmax(f)]
    cuts = np.where(np.diff(t) >= GAP)[0] + 1
    groups = [g for g in np.split(np.arange(len(t)), cuts) if len(g) >= 2]
    n = 1 if groups else 0
    for prev, cur in zip(groups, groups[1:]):
        if f[cur].max() >= REBRIGHT * f[prev[-1]]:
            n += 1
    pre = t[t < t_peak - 150]
    return {"n_rebright": n, "pre_flare_nights": int(len(np.unique(np.floor(pre)))),
            "rise_span": float(t_peak - t[0])}


def main():
    cfg = load_config("config.yaml")
    store = LightCurveStore(cfg.paths.cache_dir)
    fkw = {"min_points": cfg.features.min_points_per_band, "color_window": cfg.features.color_pair_window_days,
           "slope_window": cfg.features.color_slope_window_days, "t0_fixed": cfg.features.decay_t0_days}
    data = build_dataset(pd.read_parquet("data/work/features.parquet"), None,
                         max_peak_mag=cfg.dataset.max_peak_mag, min_detections=cfg.dataset.min_detections).table
    data = data.merge(pd.DataFrame([{"oid": o, **history_v2(store.get(o))} for o in data["oid"]]), on="oid")
    rep = (data["source"] == "tns_neg").to_numpy()
    y = data["is_tde"].astype(int).to_numpy()
    configs = {"A": (FLARE_COLUMNS, False), "D": (FLARE_COLUMNS + HISTORY_COLUMNS, True),
               "G": (FLARE_COLUMNS + V2, True)}
    params = median_params(Path("outputs/best_params_lgbm.json"))

    oof = {k: np.zeros(len(data)) for k in configs}
    for seed in (0, 1, 2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(data, y + 2 * rep):
            for k, (cols, with_neg) in configs.items():
                tr_k = tr if with_neg else tr[~rep[tr]]
                m = fit(data.loc[tr_k, cols].astype(float), y[tr_k], params, seed)
                oof[k][te] += m.predict_proba(data.loc[te, cols].astype(float))[:, 1] / 3

    rows = []
    for k, s in oof.items():
        rows.append({"config": k, "AP_original": average_precision_score(y[~rep], s[~rep]),
                     "P@50_original": precision_at_k(y[~rep], s[~rep], 50),
                     "AP_with_repeaters": average_precision_score(y, s),
                     "repeaters_above_0.5": float(np.mean(s[rep] > 0.5)),
                     "TDEs_above_0.5": float(np.mean(s[y == 1] > 0.5)),
                     "TDE_median_score": float(np.median(s[y == 1]))})
    summary = pd.DataFrame(rows)

    tdes = data.assign(**{f"p_{k}": v for k, v in oof.items()})
    dropped = tdes[tdes["oid"].isin(DROPPED)][["oid", "n_episodes", "n_rebright", "det_span", "rise_span",
                                                "pre_flare_det", "pre_flare_nights", "p_A", "p_D", "p_G"]]

    # The forced-photometry shortlist, each configuration trained on all data.
    targets = pd.read_csv("data/search/forced_phot_targets.csv")
    feats = []
    for oid in targets["oid"]:
        p = Path(f"data/forced_phot/{oid}.parquet")
        if p.exists():
            det = as_detections(oid, pd.read_parquet(p))
            f, _ = extract_features(det, **fkw)
            if f.get("n_det", 0) >= cfg.dataset.min_detections:
                feats.append({"oid": oid, **f, **history_v2(det)})
    feats = pd.DataFrame(feats)
    for k, (cols, with_neg) in configs.items():
        rows_k = np.ones(len(data), bool) if with_neg else ~rep
        m = fit(data.loc[rows_k, cols].astype(float), y[rows_k], params, 0)
        feats[f"p_{k}"] = m.predict_proba(feats[cols].astype(float))[:, 1]
    short = feats[["oid", "n_episodes", "n_rebright", "p_A", "p_D", "p_G"]]

    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "history_v2_summary.csv", index=False)
    short.to_csv(OUT / "history_v2_shortlist.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print(dropped.round(2).to_string(index=False))
    print(short.sort_values("p_G", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
