"""Search every HCV light curve for the shape of HCV 67315167: a flat baseline over several
visits, then one brightening, then a fade.

Per filter, points are merged into visits (within 3 days). A source matches when, in some filter:
  * >= 2 baseline visits before the flare, at least 30 days earlier, flat (rms < 0.05 mag
    or consistent with the errors)
  * the peak visit is >= 0.3 mag and >= 5 sigma brighter than the baseline
  * a later visit (within 300 days) is >= 0.2 mag fainter than the peak: it fades
  * no visit outside the flare (peak to peak + 300 days) is > 3 sigma brighter than the baseline

    python scripts/find_lookalikes.py     -> data/lookalikes/lookalikes.csv
"""
import numpy as np
import pandas as pd

VISIT_DAYS, MIN_GAP, FLARE_DAYS = 3.0, 30.0, 300.0
MIN_RISE, MIN_SIG, MIN_FADE, FLAT_RMS = 0.3, 5.0, 0.2, 0.05


def visits(g):
    g = g.sort_values("mjd")
    vid = np.cumsum(np.r_[0, np.diff(g["mjd"].to_numpy()) > VISIT_DAYS])
    w = 1 / g["mag_err"].to_numpy() ** 2
    d = pd.DataFrame({"v": vid, "t": g["mjd"].to_numpy(), "m": g["mag"].to_numpy(), "w": w})
    return d.groupby("v").apply(lambda x: pd.Series({
        "t": x.t.mean(), "m": np.average(x.m, weights=x.w), "e": 1 / np.sqrt(x.w.sum())}), include_groups=False)


def match(v):
    if len(v) < 4:
        return None
    t, m, e = v["t"].to_numpy(), v["m"].to_numpy(), v["e"].to_numpy()
    best = None
    for p in range(2, len(v) - 1):
        base = t < t[p] - MIN_GAP
        if base.sum() < 2:
            continue
        bw = 1 / e[base] ** 2
        b = np.average(m[base], weights=bw)
        rms = m[base].std()
        if rms > FLAT_RMS and np.any(np.abs(m[base] - b) > 3 * e[base]):
            continue
        be = np.sqrt(1 / bw.sum() + e[p] ** 2)
        rise = b - m[p]
        if rise < MIN_RISE or rise / be < MIN_SIG:
            continue
        flare = (t >= t[p]) & (t <= t[p] + FLARE_DAYS)
        after = flare & (t > t[p])
        if not after.any() or (m[after].max() - m[p]) < MIN_FADE:
            continue
        if np.any((b - m[~flare & ~base]) > 3 * e[~flare & ~base]) or (m[p] > m[flare]).any():
            continue
        fade_days = t[after][np.argmax(m[after])] - t[p]
        cand = dict(base_mag=b, base_rms=rms, n_base=int(base.sum()), peak_mag=m[p], rise_mag=rise,
                    rise_sig=rise / be, fade_mag=m[after].max() - m[p], fade_days=fade_days,
                    quiet_years=(t[p] - t[base].min()) / 365.25, peak_mjd=t[p], n_visits=len(v))
        if best is None or cand["rise_sig"] > best["rise_sig"]:
            best = cand
    return best


def main():
    lc = pd.read_parquet("data/hcv_lightcurves.parquet")
    rows = []
    for (mid, f), g in lc.groupby(["match_id", "filter"], sort=False):
        if g["mjd"].nunique() < 4:
            continue
        r = match(visits(g))
        if r:
            rows.append({"match_id": mid, "filter": f, **r})
    out = pd.DataFrame(rows).sort_values("rise_sig", ascending=False)
    out.to_parquet("data/lookalikes/raw_matches.parquet", index=False)
    out = out.drop_duplicates("match_id")
    cat = pd.read_parquet("data/hcv_catalog.parquet")[["match_id", "ra", "dec"]]
    v = pd.read_parquet("data/funnel_v1_backup/funnel_verdicts.parquet")[["match_id", "ci", "verdict", "reason", "check"]]
    m2 = pd.read_parquet("data/funnel_noperiodic/hsc_morphology.parquet")[["match_id", "ci"]].rename(columns={"ci": "ci2"})
    out = out.merge(cat, on="match_id").merge(v, on="match_id", how="left").merge(m2, on="match_id", how="left")
    out["ci"] = out["ci"].fillna(out.pop("ci2"))
    out.to_csv("data/lookalikes/lookalikes.csv", index=False)
    print(len(out), "matches")


if __name__ == "__main__":
    main()
