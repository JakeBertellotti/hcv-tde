"""Build our own HCV-style variable catalogue from HSC v3 for one field (pilot: GOODS-North).

Data access: the public MAST catalogs API (no CasJobs).  The HSC v3 `detailed` table
answers cone searches (ra, dec, radius in deg) selected on the *match* position, so every
detection of a MatchID arrives in one response.  We tile the field into square cells,
query a cone circumscribing each cell, and keep only MatchIDs whose MatchRA/MatchDec fall
inside the cell (deduplication).  The `summary/magaper2` cone gives NumImages per MatchID,
which must equal the number of detailed rows (completeness check).

Method (adapted from Bonanos et al. 2019, A&A 630, A92, Sects. 3-4):
  subgroup = instrument/detector + filter (the field is one HSC group);
  light curve = one MatchID in one subgroup.
  1. quality cuts: CI < 5, MagAper2 < 31, MagAuto < 35, Flags < 4, no nulls
     (MagerrAper2 and SE_flags are not served by the API, so those cuts are skipped).
  2. robust per-LC level, magnitude-dependent scatter sigma(m) per subgroup;
     3-sigma outlier points; 'potential outliers' from anomalous D or CI or Aper2-Auto
     (HCV synthetic-error idea, judged against the subgroup distribution, because a
     2-point LC cannot judge itself).
  3. bad visits: an image where > 20 % of its (>= 10 multi-epoch) sources are outliers is dropped.
  4. local zero point: per detection, median residual of non-outlier neighbours within
     20 arcsec in the same image is subtracted.
  5. variability: MAD of the cleaned LC vs median magnitude; 20 overlapping magnitude bins
     (30 % overlap); variable if MAD > median(MAD) + 5 sigma_clip(MAD) in its bin, and
     chi2_red > 3 using sigma(m) as the per-point error (no SExtractor errors in the API).
     Run separately for n >= 5 (HCV rule) and for n = 2, 3, 4 (sparse extension; MAD
     distributions depend on n, so each n is thresholded against its own population).

Usage (inside the persistent kernel; see HSC_HCV.md):
    import sys; sys.path.insert(0, r'<repo>/scripts'); import hsc_variables as hv
    hv.main()
"""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "hsc_hcv"
TILES = OUT / "tiles"
API = "https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3"

# GOODS-N box (HCV GOODS-N sources span RA 188.90-189.51, Dec 62.12-62.39)
FIELD = dict(name="GOODS-N", ra_min=188.80, ra_max=189.60, dec_min=62.05, dec_max=62.40)
CELL_DEC = 0.035  # deg
DET_COLS = ["CatID", "MemID", "MatchID", "MatchRA", "MatchDec", "SourceID", "ImageID", "SourceRA", "SourceDec",
            "D", "DSigma", "ImageName", "Instrument", "Detector", "Filter", "ExposureTime",
            "StartMJD", "StopMJD", "MagAper2", "MagAuto", "CI", "KronRadius", "Flags", "PropID"]

# ----------------------------------------------------------------------------- download

def cells(field=FIELD, cell_dec=CELL_DEC):
    dec_edges = np.arange(field["dec_min"], field["dec_max"] + 1e-9, cell_dec)
    if dec_edges[-1] < field["dec_max"]:
        dec_edges = np.append(dec_edges, field["dec_max"])
    out = []
    for j in range(len(dec_edges) - 1):
        d0, d1 = dec_edges[j], dec_edges[j + 1]
        cosd = np.cos(np.deg2rad(0.5 * (d0 + d1)))
        cell_ra = cell_dec / cosd
        ra_edges = np.arange(field["ra_min"], field["ra_max"] + 1e-9, cell_ra)
        if ra_edges[-1] < field["ra_max"]:
            ra_edges = np.append(ra_edges, field["ra_max"])
        for i in range(len(ra_edges) - 1):
            r0, r1 = ra_edges[i], ra_edges[i + 1]
            rac, decc = 0.5 * (r0 + r1), 0.5 * (d0 + d1)
            # cos(dec) at the low-|dec| edge is larger -> use the min-|dec| edge for safety
            half_diag = np.hypot(0.5 * (r1 - r0) * np.cos(np.deg2rad(min(abs(d0), abs(d1)))),
                                 0.5 * (d1 - d0))
            out.append(dict(cell=f"{j:02d}_{i:02d}", ra=rac, dec=decc, radius=half_diag + 3e-4,
                            ra0=r0, ra1=r1, dec0=d0, dec1=d1))
    return pd.DataFrame(out)


def _get(table, params, tries=4):
    p = dict(params, pagesize=500000, format="csv")
    for k in range(tries):
        try:
            r = requests.get(f"{API}/{table}.csv", params=p, timeout=900)
            r.raise_for_status()
            txt = r.text
            if not txt.strip():
                return pd.DataFrame()
            return pd.read_csv(io.StringIO(txt), comment="#", low_memory=False)
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def _inside(df, c):
    return df[(df.MatchRA >= c.ra0) & (df.MatchRA < c.ra1) &
              (df.MatchDec >= c.dec0) & (df.MatchDec < c.dec1)]


def fetch_cell(c):
    """Download summary + detailed for one cell; cache to parquet; return a log row."""
    fs, fd = TILES / f"{c.cell}_summary.parquet", TILES / f"{c.cell}_detailed.parquet"
    if fs.exists() and fd.exists() and "CatID" in pd.read_parquet(fd).columns:
        s, d = pd.read_parquet(fs), pd.read_parquet(fd, columns=["MatchID"])
        return dict(cell=c.cell, n_match=len(s), n_det=len(d), cached=True)
    t0 = time.time()
    q = dict(ra=c.ra, dec=c.dec, radius=c.radius)
    s = _get("summary/magaper2", q)
    if len(s):
        s = _inside(s, c)
    if len(s) == 0:
        d = pd.DataFrame(columns=DET_COLS)
    else:
        d = _get("detailed", q)
        d = _inside(d, c)[DET_COLS]
    TILES.mkdir(parents=True, exist_ok=True)
    d.to_parquet(fd, index=False)
    s.to_parquet(fs, index=False)
    return dict(cell=c.cell, n_match=len(s), n_det=len(d), cached=False, sec=round(time.time() - t0, 1))


def download(n_threads=4):
    cs = cells()
    with ThreadPoolExecutor(n_threads) as ex:
        log = list(ex.map(fetch_cell, [c for c in cs.itertuples()]))
    log = pd.DataFrame(log)
    OUT.mkdir(parents=True, exist_ok=True)
    log.merge(cs, on="cell").to_csv(OUT / "download_log.csv", index=False)
    return log


def assemble():
    """Concatenate cell caches, deduplicate, check completeness vs summary NumImages."""
    cs = cells()
    S = pd.concat([pd.read_parquet(TILES / f"{c}_summary.parquet") for c in cs.cell], ignore_index=True)
    D = pd.concat([pd.read_parquet(TILES / f"{c}_detailed.parquet") for c in cs.cell], ignore_index=True)
    S = S.drop_duplicates("MatchID")
    # NB: ImageID/SourceID refer to the white-light detection image and are shared by the
    # per-filter measurements; the unique key of a detailed row is CatID (= MatchID+MemID).
    n_dup = D.duplicated(["CatID"]).sum()
    D = D.drop_duplicates(["CatID"])
    cnt = D.groupby("MatchID").size()
    chk = S.set_index("MatchID").NumImages.to_frame().join(cnt.rename("n_detailed"))
    chk["n_detailed"] = chk.n_detailed.fillna(0).astype(int)
    comp = dict(n_summary=len(S), n_match_detailed=int(cnt.size), n_detections=len(D),
                n_duplicate_rows_dropped=int(n_dup),
                n_match_complete=int((chk.NumImages == chk.n_detailed).sum()),
                n_match_incomplete=int((chk.NumImages != chk.n_detailed).sum()))
    D.to_parquet(OUT / "hsc_detailed_goodsn.parquet", index=False)
    S.to_parquet(OUT / "hsc_summary_goodsn.parquet", index=False)
    (OUT / "completeness.json").write_text(json.dumps(comp, indent=1))
    return S, D, comp


# ----------------------------------------------------------------------------- preprocessing

def quality_cuts(D):
    n0 = len(D)
    D = D.dropna(subset=["MagAper2", "MagAuto", "CI", "D", "StartMJD", "Flags"])
    D = D[(D.CI < 5) & (D.MagAper2 < 31) & (D.MagAuto < 35) & (D.Flags < 4)].copy()
    D["sub"] = D.Instrument + "_" + D.Filter          # HCV naming, e.g. ACS_F814W
    D["aa"] = D.MagAper2 - D.MagAuto
    D["mag"] = D.MagAper2.astype(float)
    return D, dict(n_in=n0, n_after_cuts=len(D))


def _lc_median(D, col):
    return D.groupby(["sub", "MatchID"])[col].transform("median")


def _scatter_curve(stats, sub_col="sub", mag_col="m0", sig_col="sig_lc", bw=0.25, min_per_bin=15):
    """Median robust LC scatter vs magnitude, per subgroup (from n>=5 LCs) -> dict of (grid, value)."""
    curves = {}
    for sub, g in stats.groupby(sub_col):
        g = g.dropna(subset=[mag_col, sig_col])
        if len(g) < 30:
            continue
        lo, hi = np.floor(g[mag_col].min()), np.ceil(g[mag_col].max())
        grid, val = [], []
        for m in np.arange(lo, hi + bw, bw):
            sel = g[(g[mag_col] > m - 2 * bw) & (g[mag_col] <= m + 2 * bw)]
            if len(sel) >= min_per_bin:
                grid.append(m); val.append(np.median(sel[sig_col]))
        if len(grid) >= 2:
            val = np.maximum.accumulate(np.array(val))  # scatter does not decrease towards faint mags
            curves[sub] = (np.array(grid), np.maximum(val, 0.005))
    return curves


def sigma_m(curves, sub, mag):
    mag = np.asarray(mag, float)
    out = np.full(mag.shape, np.nan)
    if sub in curves:
        g, v = curves[sub]
        out = np.interp(mag, g, v)  # flat extrapolation at the ends
    return out


def _apply_sigma(D, curves, mag_col):
    s = np.full(len(D), np.nan)
    for sub, idx in D.groupby("sub").indices.items():
        s[idx] = sigma_m(curves, sub, D[mag_col].values[idx])
    return s


def _robust_scale(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def _binned_z(D, col, mag_col="m0", bw=0.5, centred=True):
    """z-score of `col` against its own distribution in (sub, magnitude bin)."""
    z = np.full(len(D), np.nan)
    mb = np.floor(D[mag_col].values / bw)
    keys = pd.Series(list(zip(D["sub"].values, mb)))
    for _, idx in keys.groupby(keys).indices.items():
        x = D[col].values[idx]
        c = np.median(x) if centred else 0.0
        sc = _robust_scale(x) if centred else 1.4826 * np.median(np.abs(x))
        if np.isfinite(sc) and sc > 0 and len(idx) >= 20:
            z[idx] = (x - c) / sc
    return z


def lc_stats(D, mag_col="mag"):
    g = D.groupby(["sub", "MatchID"])
    st = g[mag_col].agg(n="size", m0="median")
    st["mad"] = g[mag_col].agg(lambda x: np.median(np.abs(x - np.median(x))))
    st["amp"] = g[mag_col].agg(lambda x: x.max() - x.min())
    st["t_span"] = g["StartMJD"].agg(lambda x: x.max() - x.min())
    st["sig_lc"] = 1.4826 * st["mad"]
    return st.reset_index()


def preprocess(D, log):
    """HCV-like cleaning.  Returns cleaned detections with columns mag_c (ZP-corrected)."""
    from scipy.spatial import cKDTree
    D = D.copy()
    n = D.groupby(["sub", "MatchID"]).MatchID.transform("size")
    D = D[n >= 2].copy()
    log["n_det_in_multi_epoch_lcs"] = len(D)
    # -- magnitude-dependent scatter from n>=5 LCs (first pass)
    D["m0"] = _lc_median(D, "mag")
    st = lc_stats(D)
    curves = _scatter_curve(st[st.n >= 5])
    D["sig_m"] = _apply_sigma(D, curves, "m0")
    D = D[np.isfinite(D.sig_m)].copy()
    log["subgroups_with_scatter_curve"] = sorted(curves)
    D["r"] = D.mag - D.m0
    # -- potential outliers (HCV 'synthetic error' quantities judged against the subgroup)
    D["dCI"] = D.CI - _lc_median(D, "CI")
    D["dAA"] = D.aa - _lc_median(D, "aa")
    D["zci"] = _binned_z(D, "dCI"); D["zaa"] = _binned_z(D, "dAA"); D["zd"] = _binned_z(D, "D")
    # Calibrated on the points the published HCV dropped from its GOODS-N light curves:
    # D z>5 points were 99 % HCV-rejected, while 5-sigma CI or Aper2-Auto flags were only ~20 %
    # HCV-rejected.  So: astrometric mismatch, or CI and Aper2-Auto both > 10 sigma.
    D["pot_out"] = (D.zd > 5) | ((np.abs(D.zci) > 10) & (np.abs(D.zaa) > 10))
    # -- self outliers (HCV: > 3 sigma' of the LC's own robust scatter); only defined for n>=5
    nn = D.groupby(["sub", "MatchID"]).MatchID.transform("size")
    sig_self = np.maximum(1.4826 * D.groupby(["sub", "MatchID"]).r.transform(lambda x: np.median(np.abs(x))), D.sig_m)
    D["self_out"] = (nn >= 5) & (np.abs(D.r) > 3 * sig_self)
    # -- bad visits: images where > 20 % of >= 10 multi-epoch sources deviate > 3 sigma(m)
    D["dev"] = np.abs(D.r) > 3 * D.sig_m
    vis = D.groupby(["sub", "ImageName"]).agg(n_src=("dev", "size"), f_dev=("dev", "mean"))
    bad = vis[(vis.n_src >= 10) & (vis.f_dev > 0.20)].reset_index()
    log["n_images"] = int(len(vis)); log["n_bad_images"] = int(len(bad))
    bad.to_csv(OUT / "bad_images.csv", index=False)
    D["bad_vis"] = D.set_index(["sub", "ImageName"]).index.isin(bad.set_index(["sub", "ImageName"]).index)
    # -- local zero point: median residual of clean neighbours within 20" in the same image
    good = ~(D.pot_out | D.self_out | D.bad_vis | D.dev)
    zp = np.zeros(len(D)); nnb = np.zeros(len(D), int)
    ra, de, r = D.SourceRA.values, D.SourceDec.values, D.r.values
    cosd = np.cos(np.deg2rad(np.nanmedian(de)))
    for (_, _), idx in D.groupby(["sub", "ImageName"]).indices.items():
        gi = idx[good.values[idx]]
        if len(gi) < 6:
            continue
        xy = np.c_[ra[gi] * cosd, de[gi]] * 3600.0
        tree = cKDTree(xy)
        q = np.c_[ra[idx] * cosd, de[idx]] * 3600.0
        nb = tree.query_ball_point(q, 20.0)
        for k, lst in zip(idx, nb):
            vals = [r[gi[j]] for j in lst if gi[j] != k]
            if len(vals) >= 5:
                zp[k] = np.median(vals); nnb[k] = len(vals)
    D["zp"] = zp; D["n_zp_nb"] = nnb
    D["mag_c"] = D.mag - D.zp
    log["frac_det_with_local_zp"] = float((nnb >= 5).mean())
    log["n_pot_out"] = int(D.pot_out.sum()); log["n_self_out"] = int(D.self_out.sum())
    log["n_bad_vis_det"] = int(D.bad_vis.sum())
    return D


# ----------------------------------------------------------------------------- variability

def _overlap_bins(n, nbins=20, overlap=0.3):
    b = n / (1 + (nbins - 1) * (1 - overlap))
    starts = (np.arange(nbins) * b * (1 - overlap)).astype(int)
    return [(s, min(n, int(np.ceil(s + b)))) for s in starts]


def mad_threshold_flags(st, nsig=5.0, nbins_max=20, min_per_bin=25):
    """HCV MAD rule within one population (one sub x n-class).  Adds thr, mad_sig, var_mad."""
    from astropy.stats import sigma_clipped_stats
    st = st.sort_values("m0").copy()
    st["thr"] = np.nan; st["mad_sig"] = np.nan; st["var_mad"] = False; st["in_range"] = False
    lo, hi = st.m0.min() + 0.5, st.m0.max() - 0.2       # HCV: drop 0.5 mag brightest, 0.2 faintest
    ok = st.index[(st.m0 >= lo) & (st.m0 <= hi)]
    st.loc[ok, "in_range"] = True
    sub = st.loc[ok]
    nb = int(min(nbins_max, max(1, len(sub) // min_per_bin)))
    if len(sub) < min_per_bin:
        return st
    for s, e in _overlap_bins(len(sub), nb):
        b = sub.iloc[s:e]
        med = np.median(b.mad)
        _, _, sd = sigma_clipped_stats(b.mad.values, sigma=3, maxiters=10)
        sd = max(sd, 1e-4)
        thr = med + nsig * sd
        sig = (b.mad - med) / sd
        st.loc[b.index, "thr"] = np.fmin(st.loc[b.index, "thr"].fillna(np.inf), thr)
        st.loc[b.index, "mad_sig"] = np.fmax(st.loc[b.index, "mad_sig"].fillna(-np.inf), sig)
        st.loc[b.index[b.mad.values > thr], "var_mad"] = True
    return st


def variability(Dc, which="noclip"):
    """Per-LC statistics on cleaned photometry and the MAD + chi2 selection."""
    keep = ~(Dc.pot_out | Dc.bad_vis)
    if which == "clean":                  # HCV-like: also drop 3-sigma self outliers (n>=5)
        keep &= ~Dc.self_out
    X = Dc[keep].copy()
    st = lc_stats(X, "mag_c")
    curves = _scatter_curve(st[st.n >= 5])
    X["m0c"] = X.groupby(["sub", "MatchID"]).mag_c.transform("median")
    X["sig"] = _apply_sigma(X, curves, "m0c")
    X["wm"] = X.groupby(["sub", "MatchID"]).mag_c.transform("mean")
    X["c2"] = ((X.mag_c - X.wm) / X.sig) ** 2
    # flare-sensitive columns (not used by the MAD selection): brightening of each point
    # relative to the LC median in units of sigma(m); MAD ignores 1-2 flared points by design.
    X["bz"] = (X.m0c - X.mag_c) / X.sig
    X["b3"] = X.bz > 3
    c2 = X.groupby(["sub", "MatchID"]).agg(chi2=("c2", "sum"), sig_m=("sig", "median"),
                                           peak_sig=("bz", "max"), n_bright3=("b3", "sum"),
                                           ra=("MatchRA", "first"), dec=("MatchDec", "first"),
                                           ci=("CI", "median"))
    st = st.merge(c2.reset_index(), on=["sub", "MatchID"])
    st = st[st.n >= 2].copy()
    st["chi2_red"] = st.chi2 / (st.n - 1)
    st["nclass"] = np.where(st.n >= 5, "5+", st.n.astype(str))
    parts = [mad_threshold_flags(g) for _, g in st.groupby(["sub", "nclass"])]
    st = pd.concat(parts, ignore_index=True)
    st["var"] = st.var_mad & (st.chi2_red > 3)
    st["selection"] = which
    return st


def shared_image_flag(Dc, st):
    """For each variable LC, the image holding its brightest point, and how many variable LCs
    (any n) share that brightest-point image.  Many candidates peaking in one image suggests an
    image problem (e.g. WFC3/IR persistence, bad calibration) rather than real variability."""
    X = Dc[~(Dc.pot_out | Dc.bad_vis)]
    V = st.loc[st["var"], ["sub", "MatchID"]]
    XV = X.merge(V, on=["sub", "MatchID"])
    pk = XV.sort_values("mag_c").groupby(["sub", "MatchID"]).head(1)[["sub", "MatchID", "ImageName", "StartMJD"]]
    pk = pk.rename(columns={"ImageName": "peak_image", "StartMJD": "peak_mjd"})
    pk["n_cand_same_image"] = pk.groupby(["sub", "peak_image"]).MatchID.transform("size")
    return st.merge(pk, on=["sub", "MatchID"], how="left")


def source_table(st):
    v = st[st["var"]]
    g = v.groupby("MatchID")
    src = g.agg(ra=("ra", "first"), dec=("dec", "first"), n_var_filters=("sub", "size"),
                var_filters=("sub", lambda x: ",".join(sorted(x))), n_max=("n", "max"),
                max_mad_sig=("mad_sig", "max"), max_amp=("amp", "max"), ci=("ci", "median"),
                max_n_cand_same_image=("n_cand_same_image", "max"),
                max_peak_sig=("peak_sig", "max"), max_n_bright3=("n_bright3", "max"))
    src["class"] = np.where(src.n_var_filters > 1, "MFVC", "SFVC")
    src["epoch_class"] = np.where(src.n_max >= 5, "5+", "2-4")
    return src.reset_index()


# ----------------------------------------------------------------------------- comparison

def hcv_field(field=FIELD):
    cat = pd.read_parquet(REPO / "data" / "hcv_catalog.parquet")
    f = cat[cat.ra.between(field["ra_min"], field["ra_max"]) & cat.dec.between(field["dec_min"], field["dec_max"])]
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(f.match_id)]
    return f, lc


def compare(st, src, Dq, f, lc):
    hl = lc.groupby(["match_id", "filter"]).agg(n_hcv=("mag", "size"), m_hcv=("mag", "median"),
                                                mad_hcv=("mag", lambda x: np.median(np.abs(x - np.median(x)))))
    hl = hl.reset_index().rename(columns={"match_id": "MatchID", "filter": "sub"})
    raw = Dq.groupby(["sub", "MatchID"]).size().rename("n_raw").reset_index()
    J = (hl.merge(raw, on=["MatchID", "sub"], how="left")
           .merge(st[["MatchID", "sub", "n", "m0", "mad", "thr", "mad_sig", "chi2_red", "var_mad", "var", "in_range"]],
                  on=["MatchID", "sub"], how="left"))

    def reason(r):
        if pd.isna(r.n_raw): return "no HSC detections in subgroup"
        if pd.isna(r.n): return "all points removed by cleaning"
        if r.n < 5 and r["var"] is True: return "n<5 after cleaning (sparse variable)"
        if r.n < 5: return "n<5 after cleaning"
        if not r.in_range: return "outside MAD magnitude range"
        if pd.isna(r.thr): return "population too small"
        if not r.var_mad: return "MAD below 5 sigma"
        if not r["var"]: return "chi2_red <= 3"
        return "variable"
    J["lc_status"] = J.apply(reason, axis=1)
    order = ["variable", "n<5 after cleaning (sparse variable)", "chi2_red <= 3", "MAD below 5 sigma",
             "n<5 after cleaning", "outside MAD magnitude range", "population too small",
             "all points removed by cleaning", "no HSC detections in subgroup"]
    rank = {k: i for i, k in enumerate(order)}
    J["rank"] = J.lc_status.map(rank)
    best = J.sort_values(["rank", "mad_sig"], ascending=[True, False]).groupby("MatchID").head(1)
    s5 = set(src[src.epoch_class == "5+"].MatchID); sall = set(src.MatchID)
    C = f[["match_id", "ra", "dec", "filters", "auto_class", "expert_class"]].rename(columns={"match_id": "MatchID"})
    C = C.merge(best[["MatchID", "sub", "n_hcv", "n", "mad_hcv", "mad", "thr", "mad_sig", "chi2_red", "lc_status"]]
                .rename(columns={"sub": "best_sub", "n": "n_ours"}), on="MatchID", how="left")
    C["hcv_type"] = C.auto_class.map({1: "SFVC", 2: "MFVC"})
    C["recovered_5plus"] = C.MatchID.isin(s5)
    C["recovered_any"] = C.MatchID.isin(sall)
    C["status"] = np.where(C.recovered_5plus, "recovered (>=5 epochs)",
                  np.where(C.recovered_any, "recovered only as sparse (2-4 after cleaning)",
                           "missed: " + C.lc_status.fillna("not in HSC download")))
    ours = src.copy()
    ours["in_hcv"] = ours.MatchID.isin(set(f.match_id))
    return J.drop(columns="rank"), C, ours


def main(redownload=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if redownload or not (OUT / "hsc_detailed_goodsn.parquet").exists():
        download()
        assemble()
    D = pd.read_parquet(OUT / "hsc_detailed_goodsn.parquet")
    log = {}
    Dq, log0 = quality_cuts(D); log.update(log0)
    Dc = preprocess(Dq, log)
    st = variability(Dc, "noclip")
    st = shared_image_flag(Dc, st)
    src = source_table(st)
    src["image_flag"] = src.max_n_cand_same_image >= 5
    f, lc = hcv_field()
    J, C, ours = compare(st, src, Dq, f, lc)
    keep = ["CatID", "MatchID", "sub", "ImageName", "StartMJD", "StopMJD", "mag", "mag_c", "zp", "n_zp_nb",
            "sig_m", "CI", "D", "zci", "zaa", "zd", "pot_out", "self_out", "bad_vis"]
    Dc[keep].to_parquet(OUT / "hsc_cleaned_photometry.parquet", index=False)
    st.to_parquet(OUT / "variability_per_lc.parquet", index=False)
    ours.to_csv(OUT / "our_variables.csv", index=False)
    C.to_csv(OUT / "hcv_comparison.csv", index=False)
    J.to_csv(OUT / "hcv_comparison_per_lc.csv", index=False)
    log["n_lc"] = st.groupby("nclass").size().to_dict()
    log["n_var_lc"] = st[st["var"]].groupby("nclass").size().to_dict()
    log["sources"] = {f"{a}|{b}": int(v) for (a, b), v in ours.groupby(["epoch_class", "class"]).size().items()}
    (OUT / "run_log.json").write_text(json.dumps(log, indent=1, default=str))
    return dict(D=D, Dq=Dq, Dc=Dc, st=st, src=src, f=f, lc=lc, J=J, C=C, ours=ours, log=log)


# ----------------------------------------------------------------------------- figures

def make_figures(res, sub="ACS_F814W"):
    import re
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    st, C, ours, Dc = res["st"], res["C"], res["ours"], res["Dc"]
    hcv = set(res["f"].match_id)
    cH, cN, cM, grey = "#1f5fa8", "#d9822b", "#555555", "#888888"
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.62, 0.95], wspace=0.32)

    def madpanel(ax, ncl, title):
        g = st[(st["sub"] == sub) & (st.nclass == ncl)].sort_values("m0")
        ax.scatter(g.m0, g.mad, s=1.5, c="#bbbbbb", lw=0, rasterized=True, label="all light curves")
        t = g.dropna(subset=["thr"])
        ax.plot(t.m0, t.thr, c="k", lw=0.8, label="5σ MAD threshold (per magnitude bin)")
        v = g[g["var"] & ~g.MatchID.isin(hcv)]
        ax.scatter(v.m0, v.mad, s=6, c=cN, lw=0, label="new variables")
        h = g[g.MatchID.isin(hcv)]
        ax.scatter(h[h["var"]].m0, h[h["var"]].mad, s=9, c=cH, lw=0, label="HCV source, recovered")
        ax.scatter(h[~h["var"]].m0, h[~h["var"]].mad, s=9, facecolors="none", edgecolors=cH, lw=0.6,
                   label="HCV source, not selected in this filter")
        ax.set_yscale("log"); ax.set_ylim(2e-3, 1.0); ax.margins(0.04)
        ax.set_xlabel(f"{sub.replace('_', ' ')} median mag"); ax.set_title(title, loc="left")
        return ax
    a1 = madpanel(fig.add_subplot(gs[0]), "5+", "≥5 epochs (HCV rule)"); a1.set_ylabel("MAD (mag)")
    a2 = madpanel(fig.add_subplot(gs[1]), "2", "2 epochs (sparse extension)")
    nb = ((st["sub"] == sub) & (st.nclass == "2") & (st.mad < 2e-3)).sum()
    a2.text(0.03, 0.03, f"{nb:,} pairs with MAD < 0.002\nbelow axis", transform=a2.transAxes, fontsize=6, color=cM)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.40, 0.05), markerscale=1.8)
    a3 = fig.add_subplot(gs[3])
    new5 = (~ours.in_hcv) & (ours.epoch_class == "5+"); new24 = (~ours.in_hcv) & (ours.epoch_class == "2-4")
    cats = [("recovered, ≥5 epochs", (C.status == "recovered (>=5 epochs)").sum(), cH, 0),
            ("recovered, 2–4 epochs only", C.status.str.startswith("recovered only").sum(), cH, 0),
            ("missed: MAD < 5σ", (C.status == "missed: MAD below 5 sigma").sum(), cM, 0),
            ("missed: χ²_red ≤ 3", (C.status == "missed: chi2_red <= 3").sum(), cM, 0),
            ("missed: <5 points left", (C.status == "missed: n<5 after cleaning").sum(), cM, 0),
            ("new, ≥5 epochs", new5.sum(), cN, (new5 & ours.image_flag).sum()),
            ("new, 2–4 epochs", new24.sum(), cN, (new24 & ours.image_flag).sum())]
    y = np.arange(len(cats))[::-1]
    for yi, (lab, v, c, fv) in zip(y, cats):
        a3.barh(yi, v, color=c, height=0.7)
        if fv:
            a3.barh(yi, fv, left=v - fv, color="white", alpha=0.55, hatch="////", edgecolor=c, height=0.7, lw=0)
        a3.text(v + 8, yi, str(v), va="center", fontsize=6)
    a3.set_yticks(y); a3.set_yticklabels([c[0] for c in cats], fontsize=6)
    a3.set_xlabel("sources"); a3.set_xlim(0, max(c[1] for c in cats) * 1.22)
    a3.set_title("HCV recovery, new candidates", loc="left")
    a3.text(0.98, 0.52, "hatched: ≥5 candidates\npeak in the same image", transform=a3.transAxes, ha="right", va="center", fontsize=6)
    for ax, lt in zip([a1, a2, a3], "abc"):
        ax.text(-0.12, 1.06, lt, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(OUT / "hsc_hcv_comparison.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # example light curves
    nmax = st[st["var"]].groupby("MatchID").n.max()
    pick = lambda d: d.sort_values(["n_var_filters", "max_mad_sig"], ascending=False).iloc[0].MatchID
    nn = ours[~ours.in_hcv & ~ours.image_flag]
    ex = {"HCV recovered (MFVC)": pick(ours[ours.in_hcv & (ours["class"] == "MFVC")]),
          "HCV missed (MAD < 5σ)": C[C.status == "missed: MAD below 5 sigma"].sort_values("mad_hcv", ascending=False).iloc[0].MatchID,
          "new, ≥5 epochs": pick(nn[nn.epoch_class == "5+"])}
    for k in (2, 3, 4):
        ex[f"new, {k} epochs"] = pick(nn[nn.MatchID.isin(nmax[nmax == k].index) & (nn.epoch_class == "2-4")])
    wl = lambda s: (lambda v: v * 10 if v < 200 else v)(int(re.search(r"F(\d+)", s).group(1)))
    subs = sorted(Dc["sub"].unique(), key=wl)
    cmap = plt.get_cmap("plasma"); fcol = {s: cmap(0.9 * i / (len(subs) - 1)) for i, s in enumerate(subs)}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4)); used = set()
    for ax, (title, mid) in zip(axs.flat, ex.items()):
        g = Dc[Dc.MatchID == mid]; vs = set(st[(st.MatchID == mid) & st["var"]]["sub"])
        for s in sorted(g["sub"].unique(), key=wl):
            hh = g[g["sub"] == s]; ok = hh[~(hh.pot_out | hh.bad_vis)]; bad = hh[hh.pot_out | hh.bad_vis]; isv = s in vs
            ax.errorbar(ok.StartMJD, ok.mag_c, yerr=ok.sig_m, fmt="o" if isv else "s", ms=3.2 if isv else 2.4,
                        color=fcol[s], mfc=fcol[s] if isv else "none", lw=0.6, capsize=0)
            if len(bad):
                ax.scatter(bad.StartMJD, bad.mag_c, marker="x", s=10, c=grey, lw=0.7, zorder=5)
            used.add(s)
        ax.invert_yaxis(); ax.margins(0.08); ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_title(f"{title}\nHSC {mid}", loc="left", fontsize=7)
    for ax in axs[1]: ax.set_xlabel("MJD")
    for ax in axs[:, 0]: ax.set_ylabel("MagAper2, ZP-corrected")
    hs = [Line2D([], [], marker="o", ls="", color=fcol[s], ms=4) for s in subs if s in used]
    ls = [s.replace("_", " ") for s in subs if s in used]
    hs += [Line2D([], [], marker="o", ls="", color="k", ms=4), Line2D([], [], marker="s", ls="", mfc="none", color="k", ms=3),
           Line2D([], [], marker="x", ls="", color=grey, ms=4)]
    ls += ["filled circle: variable in this filter", "open square: not variable in this filter",
           "rejected point (D/shape outlier or bad image)"]
    fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "example_lightcurves.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    return ex


if __name__ == "__main__":
    res = main()
    make_figures(res)
