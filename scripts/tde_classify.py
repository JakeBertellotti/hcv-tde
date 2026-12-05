r"""Final sparse-light-curve TDE classifier for HCV flares on galaxies.

    .\.venv\Scripts\python.exe -W ignore scripts\tde_classify.py      (after rescreen_flares.py, uv_colours.py)

Model = gates (evidence that is not light-curve shape) + a TDE-vs-SN score that includes temperature:
  gates (data/rescreen/objects.csv from scripts/rescreen_flares.py)
    known      SIMBAD/NED/Asiago SN or AGN, Milliquas, See Change SNe          -> 'known SN' / 'known AGN'
    artifact   one image bright while a same-visit filter is flat              -> 'artifact'
    untested   flare in a single image / single filter only                    -> 'untested'
    centre     NED galaxy within 0.7" (deep fields) or nucleus                 -> else 'off-centre'
    colour     a two-filter visit cooler than 15 kK at 2 sigma                 -> 'SN-like (cool)'
               a two-filter visit bluer than any blackbody                     -> 'not a continuum'
  score  hcv_tde.sparse with host z, distance, UV-aware templates and an SLSN class (rsh.library(uv=True, slsn=True)),
         per-filter HCV error floor (data/sparse/hcv_error_floor.csv) and model_frac 0.2:
         real ZTF g/r light curves + real Swift rest-UV departures per class (TDEs UV-bright, SNe Ia
         UV-suppressed); ln B(TDE vs rest).
         Thresholds THR_CAND / THR_WEAK = 2% / 5% SN false-positive rate on held-out real Swift draws
         (data/sparse/model_frac_draws.parquet, model_frac 0.2), else 'SN-like (model)'.
         Stochastic (DRW) preferred over every flare class -> 'AGN-like variability'.
Writes data/rescreen/tde_classification.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from hcv_tde import sparse as sb                              # noqa: E402
from hcv_tde.lightcurve import filter_wavelength_nm as lamf   # noqa: E402
import run_sparse_hcv as rsh                                  # noqa: E402

THR_CAND, THR_WEAK = 0.80, 0.51       # 2% / 5% SN (incl. SLSN) false-positive rate, held-out Swift draws (data/sparse/slsn_eval_draws.parquet)
MODEL_FRAC = 0.2                       # template-mismatch error, chosen by scripts/calibrate_model_frac.py
EDGE_COVER, EDGE_SHARE = 0.9, 0.8      # detector-edge gate (data/profile_movies frames)


def error_floor():
    """Per-filter, per-magnitude systematic floor of HCV photometry (data/sparse/hcv_error_floor.csv):
    20th percentile over HCV light curves of sqrt(robust scatter^2 - median quoted error^2), min 0.02 mag."""
    t = pd.read_csv(REPO / "data" / "sparse" / "hcv_error_floor.csv")

    def floor(filt, mag):
        out = np.full(len(filt), 0.02)
        for f in np.unique(filt):
            s = filt == f
            m = np.median(mag[s])
            row = t[(t["filter"] == f) & (t.mag_lo < m) & (t.mag_hi >= m)]
            if len(row):
                out[s] = float(row.floor.iloc[0])
        return out
    return floor


def edge_flags():
    """Objects whose significantly bright frames (z <= -3) mostly have the object near an image edge
    (coverage within 3" < EDGE_COVER) while the quiet frames are covered: brightening tied to the detector,
    not the sky.  From scripts/profile_movies.py frames_*.csv; missing movies give no flag."""
    out = {}
    for f in (REPO / "data" / "profile_movies").glob("*/frames_*.csv"):
        d = pd.read_csv(f)
        m = int(f.parent.name)
        out.setdefault(m, []).append(d)
    flags = {}
    for m, ds in out.items():
        d = pd.concat(ds)
        b, q = d[d.z <= -3], d[d.z > -3]
        flags[m] = bool(len(b) and (b.coverage_3arcsec < EDGE_COVER).mean() >= EDGE_SHARE
                        and q.coverage_3arcsec.median() - b.coverage_3arcsec.median() > 0.05)
    return flags


def score_all(obj, lib, n_jobs=16):
    from astropy.cosmology import Planck18
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(obj.match_id) & (lc.mag_err <= 0.5)]

    floor = error_floor()

    def one(r):
        g = lc[lc.match_id == r.match_id]
        fl = floor(g["filter"].to_numpy().astype(str), g.mag.to_numpy())
        z = r.z_host if np.isfinite(r.z_host) else None
        d = Planck18.luminosity_distance(z).value if z else None
        s = sb.score(g.mjd.values, g.mag.values, g.mag_err.values, g["filter"].values, lib, lamf, z=z, dist_mpc=d,
                     sys_floor_mag=fl, model_frac=MODEL_FRAC, **rsh.KW)
        return dict(match_id=r.match_id, **{k: s[k] for k in ("lnB_TDE_vs_rest", "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN",
                                                              "P_SLSN", "P_Stochastic", "lnB_Stochastic", "lnB_TDE")})
    return pd.DataFrame(Parallel(n_jobs=n_jobs, backend="threading")(delayed(one)(r) for r in obj.itertuples()))


def label(r):
    v = str(r.verdict)
    if v.startswith("known"):
        return v
    if getattr(r, "edge", False):
        return "artifact (detector edge)"
    if v.startswith("artifact"):
        return "artifact"
    if v.startswith(("untested", "unconfirmed")):
        return "untested (single image / filter)"
    if not r.centre:
        return "off-centre"
    cc = str(r.colour_classes)
    if "cool" in cc:
        return "SN-like (cool flare)"
    if "spike" in cc and "hot" not in cc and "ambiguous" not in cc:
        return "not a continuum (colour)"
    if r.P_Stochastic > max(r.P_TDE, r.P_SNIa, r.P_SNII, r.P_OtherSN, getattr(r, "P_SLSN", 0.0)):
        return "AGN-like variability"
    s = r.lnB_TDE_vs_rest
    tag = "" if np.isfinite(r.z_host) else " (no redshift)"
    if s > THR_CAND:
        return "TDE candidate" + tag
    if s > THR_WEAK:
        return "weak TDE candidate" + tag
    return "SN-like (model)" + tag


def main():
    obj = pd.read_csv(REPO / "data" / "rescreen" / "objects.csv")
    sc_ = score_all(obj, rsh.library(uv=True, slsn=True))
    out = obj.drop(columns=[c for c in sc_.columns if c in obj.columns and c != "match_id"]).merge(sc_, on="match_id", how="left")
    ef = edge_flags()
    out["edge"] = out.match_id.map(ef).fillna(False).astype(bool)
    out["label"] = [label(r) for r in out.itertuples()]
    cols = ["match_id", "label", "edge", "z_host", "known_name", "lnB_TDE_vs_rest", "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN",
            "P_SLSN", "P_Stochastic", "confirmed", "colour_classes", "T_bb_median", "centre", "bright_filters", "verdict"]
    out[cols].to_csv(REPO / "data" / "rescreen" / "tde_classification.csv", index=False)
    print(out.label.value_counts().to_string())
    return out[cols]


if __name__ == "__main__":
    main()
