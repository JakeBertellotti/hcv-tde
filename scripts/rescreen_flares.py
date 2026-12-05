r"""Re-screen every HCV sparse flare that sits on a galaxy, with evidence beyond light-curve shape.

    .\.venv\Scripts\python.exe -W ignore scripts\rescreen_flares.py

Input: the 880 flares of data/sparse/hcv_sparse_scores.parquet (lnB_flare_vs_null > 3.29) joined with
data/classify/hcv_hosts.parquet. Kept: deep-field flares on / near a galaxy or without a host match, and any
flare at a nearby-galaxy nucleus (Milky Way stars and nearby-galaxy disks cannot be TDEs).

Per object, from HSC v3 per-image photometry (40" cone; image zero-points from neighbours):
  1. confirmed   flare seen at >= 3 sigma in >= 2 filters of one visit, or in >= 2 images within 3 days
  2. colour      per visit with >= 2 filters: colour of the added flux with 1-sigma errors, compared with a
                 blackbody at the host z:  'spike' (bluer than Rayleigh-Jeans by > 2 sigma: not a continuum),
                 'cool' (redder than a 15 kK blackbody by > 2 sigma), 'hot-compatible' otherwise; logT estimate
  3. centre      NED galaxy within 0.7" (deep fields) or host-table relation 'nucleus'
  4. fade        excess flux at the first later epoch (> 5 rest-frame days after the flare) relative to the
                 flare, with the rest-frame delay; compared with real ZTF TDEs and SNe in tde_evidence_eval.py
Single-filter flares are labelled 'untested', not rejected.
Writes data/rescreen/{images.parquet, visits.csv, objects.csv}.
"""
import functools
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "rescreen"
sys.path.insert(0, str(REPO / "scripts"))
import settle_candidates as sc                                      # noqa: E402

FLARE_THR = 3.29
T_HOT = 1.5e4


@functools.lru_cache(maxsize=None)
def cone(ra, dec, radius_arcsec=40.0):
    for k in range(3):
        try:
            return sc.hsc_cone(ra, dec, radius_arcsec)
        except Exception:
            if k == 2:
                raise


def select_flares():
    s = pd.read_parquet(REPO / "data" / "sparse" / "hcv_sparse_scores.parquet")
    h = pd.read_parquet(REPO / "data" / "classify" / "hcv_hosts.parquet")
    f = s[s.lnB_flare_vs_null > FLARE_THR].merge(h, on="match_id", how="left", suffixes=("", "_h"))
    deep = (f.field_type == "Deep field / galaxy cluster") & f.relation.isin(["on galaxy", "near galaxy", "none", "nucleus"])
    f = f[deep | (f.relation == "nucleus")].reset_index(drop=True)
    return add_known(f)


def add_known(f):
    """Known SNe / AGN from the funnel's SIMBAD/NED/Asiago/Milliquas check, plus See Change SNe
    (Hayden+2021 table, data/known/seechange_sne.csv; <= 1.5"), whose redshift fills a missing host z."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ver = pd.read_parquet(REPO / "data" / "sparse" / "sparse_funnel_verdicts.parquet").set_index("match_id")
    kc = f.match_id.map(ver.known_class).astype(object)
    agn = f.match_id.map(ver.known_agn).fillna(False).astype(bool)
    f["known"] = np.where(kc.astype(str).str.contains("SN"), "SN", np.where(agn, "AGN", ""))
    f["known_name"] = np.where(f.known == "SN", kc.astype(str), np.where(agn, f.match_id.map(ver.agn_evidence).astype(str), ""))
    f["known_z"] = np.nan
    p = REPO / "data" / "known" / "seechange_sne.csv"
    if p.exists():
        s = pd.read_csv(p)
        cc = SkyCoord(s.ra, s.dec, unit=(u.hourangle, u.deg))
        i, d2, _ = SkyCoord(f.ra.values, f.dec.values, unit="deg").match_to_catalog_sky(cc)
        hit = d2.arcsec <= 1.5
        f.loc[hit, "known"] = "SN"
        f.loc[hit, "known_name"] = [f"See Change {n} (z {z}, {t})" for n, z, t in zip(s.sn.values[i[hit]], s.z.values[i[hit]], s.ztype.values[i[hit]])]
        f.loc[hit, "known_z"] = s.z.values[i[hit]].astype(float)
    return f


def image_table(c, lc):
    """All HSC images of the candidate with zero-point-corrected deviation, noise and z-score;
    plus flare epochs (HCV points > 0.1 mag and > 3 sigma above the filter median, grouped within 2 d)."""
    det = cone(round(float(c.ra), 7), round(float(c.dec), 7), float(getattr(c, "cone_radius", 40.0)))
    det = det[(det.MagAper2 > 0) & (det.MagAper2 < 30)].drop_duplicates("CatID").copy()
    det["band"] = det["Detector"].astype(str) + "_" + det["Filter"].astype(str)
    me = det[det.MatchID == c.match_id].copy()
    if me.empty:
        return me, []
    nb = det[det.MatchID != c.match_id].copy()
    nb["dev"] = nb.MagAper2 - nb.groupby(["MatchID", "band"]).MagAper2.transform("median")
    nb["n"] = nb.groupby(["MatchID", "band"]).MagAper2.transform("size")
    nb["sig"] = nb.groupby(["MatchID", "band"]).dev.transform(lambda x: 1.4826 * np.median(np.abs(x)))
    nb = nb[(nb.n >= 5) & (nb.MagAper2 < me.MagAper2.median() + 1.5)]
    off = nb.groupby("ImageName").agg(img_offset=("dev", "median"), n_neigh=("dev", "size"))
    nb = nb.join(off, on="ImageName")
    nb["zz"] = (nb.dev - nb.img_offset) / nb.sig.clip(lower=0.02)
    frac = nb.groupby("ImageName").zz.apply(lambda z: float((z < -3).mean()))
    me = me.join(off, on="ImageName").join(frac.rename("frac_neigh_bright"), on="ImageName")
    me["corr"] = me.MagAper2 - me.img_offset.fillna(0)
    me["dev"] = me["corr"] - me.groupby("band")["corr"].transform("median")
    # flare epochs from the HCV light curve
    fl = []
    for _, g in lc.groupby("filter"):
        dm = np.median(g.mag) - g.mag
        fl += list(g[(dm > 0.1) & (dm > 3 * np.hypot(g.mag_err, 0.02))].mjd)
    ev = []
    for t in sorted(fl):
        if ev and t - ev[-1][-1] <= 2.0:
            ev[-1].append(t)
        else:
            ev.append([t])
    t_fl = [float(np.mean(e)) for e in ev]
    # noise: neighbours of similar brightness in the band; else the candidate's own scatter away from flares
    nbs = nb.groupby(["MatchID", "band"]).agg(sig=("sig", "first"), mag=("MagAper2", "median")).reset_index()
    far = np.ones(len(me), bool)
    for t in t_fl:
        far &= (me.StartMJD - t).abs().to_numpy() > 10
    sig = []
    for i, r in enumerate(me.itertuples()):
        g = nbs[(nbs.band == r.band) & ((nbs.mag - r.MagAper2).abs() < 0.75)]
        s = float(np.median(g.sig)) if len(g) >= 3 else np.nan
        if not np.isfinite(s):
            own = me.dev[(me.band == r.band).to_numpy() & far]
            s = 1.4826 * float(np.median(np.abs(own - own.median()))) if len(own) >= 3 else 0.05
        sig.append(max(0.02, s))
    me["sig"] = sig
    me["z"] = me.dev / me.sig
    me["filt"] = me.band.str.split("_").str[-1]
    me["visit"] = me.ImageName.str.split("_").str[1:3].str.join("_")
    me["match_id"] = c.match_id
    return me, t_fl


def visit_colours(me, t_fl, zhost, host_mag):
    """Colour of the added flux for each visit within 3 d of a flare epoch that has >= 2 filters."""
    rows = []
    zz = zhost if np.isfinite(zhost) else 0.0
    for t0 in t_fl:
        near = me[(me.StartMJD - t0).abs() <= 3.0]
        for v, d in near.groupby("visit"):
            d = d.drop_duplicates("filt").sort_values("filt", key=lambda s: s.map(sc.PIVOT_A).fillna(1e5))
            d = d[d.filt.isin(sc.PIVOT_A)]
            for i in range(len(d) - 1):
                b1, b2 = d.iloc[i], d.iloc[i + 1]
                if max(-b1.z, -b2.z) < 3:
                    continue
                r1, r2 = 10 ** (-0.4 * b1.dev) - 1, 10 ** (-0.4 * b2.dev) - 1
                s1, s2 = 0.921 * (1 + r1) * b1.sig, 0.921 * (1 + r2) * b2.sig
                hc = host_mag.get(b1.filt, np.nan) - host_mag.get(b2.filt, np.nan)
                l1, l2 = sc.PIVOT_A[b1.filt] / (1 + zz), sc.PIVOT_A[b2.filt] / (1 + zz)
                rj = -5 * np.log10(sc.PIVOT_A[b2.filt] / sc.PIVOT_A[b1.filt])
                c_hot = sc.bb_colour(T_HOT, l1, l2)
                col = lambda a, b: hc - 2.5 * np.log10(a / b) if a > 0 and b > 0 else (-np.inf if b <= 0 < a else np.inf)
                c0 = col(r1, r2)
                c_red = col(max(r1 - 2 * s1, 1e-6), r2 + 2 * s2)       # reddest colour allowed at 2 sigma
                c_blue = col(r1 + 2 * s1, max(r2 - 2 * s2, 1e-6))     # bluest
                if c_red < rj:
                    cls = "spike"            # bluer than any blackbody even at 2 sigma
                elif c_red < c_hot:
                    cls = "hot"              # hotter than 15 kK even at the reddest 2-sigma colour
                elif c_blue > c_hot:
                    cls = "cool"             # cooler than 15 kK even at the bluest 2-sigma colour
                else:
                    cls = "ambiguous"
                T = np.nan
                if np.isfinite(c0) and sc.bb_colour(1e6, l1, l2) < c0 < sc.bb_colour(1e3, l1, l2):
                    from scipy.optimize import brentq
                    T = brentq(lambda t: sc.bb_colour(t, l1, l2) - c0, 1e3, 1e6)
                rows.append(dict(match_id=me.match_id.iloc[0], flare_mjd=round(t0, 2), visit=v,
                                 bands=f"{b1.filt}-{b2.filt}", dev1=b1.dev, dev2=b2.dev, z1=b1.z, z2=b2.z,
                                 both_3sig=bool(b1.z <= -3 and b2.z <= -3), flare_colour=c0,
                                 colour_red_2sig=c_red, colour_blue_2sig=c_blue, rj_limit=rj,
                                 colour_15kK=c_hot, T_bb=T, z_used=zz, colour_class=cls))
    return rows


def fade(me, t_fl, zhost):
    """Excess flux at the first later epoch (> 5 rest d) in the flare's brightest filter."""
    zz = zhost if np.isfinite(zhost) else 0.0
    out = []
    for t0 in t_fl:
        near = me[(me.StartMJD - t0).abs() <= 3.0]
        if near.empty or near.z.min() > -3:
            continue
        pk = near.loc[near.z.idxmin()]
        later = me[(me.band == pk.band) & ((me.StartMJD - pk.StartMJD) / (1 + zz) > 5)].sort_values("StartMJD")
        if later.empty:
            continue
        l = later.iloc[0]
        e_pk, e_l = 10 ** (-0.4 * pk.dev) - 1, 10 ** (-0.4 * l.dev) - 1
        out.append(dict(match_id=pk.match_id, flare_mjd=round(t0, 2), band=pk.band,
                        dt_rest=float((l.StartMJD - pk.StartMJD) / (1 + zz)),
                        excess_left=float(e_l / e_pk) if e_pk > 0 else np.nan,
                        excess_left_err=float(0.921 * (1 + e_l) * l.sig / e_pk) if e_pk > 0 else np.nan))
    return out


def screen(c, lc):
    me, t_fl = image_table(c, lc)
    if me.empty:
        return me, [], [], dict(match_id=c.match_id, status="not in HSC cone")
    zhost = float(c.ned_z) if pd.notna(c.ned_z) else (float(c.host_z) if pd.notna(c.host_z) else np.nan)
    if not np.isfinite(zhost) and np.isfinite(getattr(c, "known_z", np.nan)):
        zhost = float(c.known_z)
    host_mag = me.groupby("filt").MagAper2.median().to_dict()
    vc = visit_colours(me, t_fl, zhost, host_mag)
    fd = fade(me, t_fl, zhost)
    nearall = pd.concat([me[(me.StartMJD - t).abs() <= 3.0] for t in t_fl]) if t_fl else me.iloc[:0]
    bright = nearall[nearall.z <= -3].drop_duplicates("ImageName")
    multi_visit = any(r["both_3sig"] for r in vc)
    two_images = len(bright) >= 2 and (bright.StartMJD.max() - bright.StartMJD.min() <= 3.0 or len(bright.visit.unique()) >= 2)
    classes = {r["colour_class"] for r in vc}
    has_pair = len(vc) > 0
    o = dict(match_id=c.match_id, z_host=zhost, known=c.known, known_name=c.known_name, relation=c.relation,
             ned_sep_arcsec=c.ned_galaxy_sep_arcsec, n_hsc_images=len(me), n_flare_epochs=len(t_fl),
             n_bright_images=len(bright), bright_filters=",".join(sorted(bright.filt.unique())),
             confirmed=bool(multi_visit or two_images), colour_tested=has_pair,
             colour_classes=",".join(sorted(classes)),
             T_bb_median=float(np.nanmedian([r["T_bb"] for r in vc])) if vc and np.isfinite([r["T_bb"] for r in vc]).any() else np.nan,
             centre=bool((c.relation == "nucleus") or (pd.notna(c.ned_galaxy_sep_arcsec) and c.ned_galaxy_sep_arcsec <= 0.7)),
             fade_dt_rest=fd[0]["dt_rest"] if fd else np.nan, fade_excess_left=fd[0]["excess_left"] if fd else np.nan,
             fade_excess_err=fd[0]["excess_left_err"] if fd else np.nan,
             lnB_TDE_vs_rest=c.lnB_TDE_vs_rest)
    if c.known:
        o["verdict"] = f"known {c.known}"
    elif not o["confirmed"] and not has_pair:
        o["verdict"] = "untested: single image / single filter"
    elif "spike" in classes and not multi_visit:
        o["verdict"] = "artifact: single-filter spike"
    elif not o["confirmed"]:
        o["verdict"] = "unconfirmed"
    elif "hot" in classes and "cool" not in classes:
        o["verdict"] = "confirmed, hot" + (" at galaxy centre" if o["centre"] else " (off-centre)")
    elif "cool" in classes:
        o["verdict"] = "confirmed, cool (SN-like)"
    elif "ambiguous" in classes:
        o["verdict"] = "confirmed, colour ambiguous"
    elif "spike" in classes:
        o["verdict"] = "confirmed, colour bluer than any blackbody"
    else:
        o["verdict"] = "confirmed, colour untested"
    return me, vc, fd, o


def main(n_threads=6):
    OUT.mkdir(parents=True, exist_ok=True)
    cand = select_flares()
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(cand.match_id) & (lc.mag_err <= 0.5)]

    def one(c):
        try:
            return screen(c, lc[lc.match_id == c.match_id])
        except Exception as e:
            return pd.DataFrame(), [], [], dict(match_id=c.match_id, status=f"error: {str(e)[:120]}")
    with ThreadPoolExecutor(n_threads) as ex:
        res = list(ex.map(one, list(cand.itertuples())))
    imgs = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    vis = pd.DataFrame([v for r in res for v in r[1]])
    obj = pd.DataFrame([r[3] for r in res])
    imgs[["match_id", "ImageName", "visit", "band", "filt", "StartMJD", "MagAper2", "img_offset", "n_neigh",
          "frac_neigh_bright", "dev", "sig", "z"]].to_parquet(OUT / "images.parquet", index=False)
    vis.to_csv(OUT / "visits.csv", index=False)
    obj.to_csv(OUT / "objects.csv", index=False)
    return obj, vis, imgs


# ---------------------------------------------------------------- model checks on the re-screened set
PHI = np.arange(-20, 61, 1.0)


def fade_bf(lib, dt_rest, q, qe, lam_rest_nm):
    """ln BF (TDE vs mean SN class) for the excess flux left after dt_rest rest days (q +/- qe, relative to
    the flare epoch), from real ZTF templates at rest wavelength lam_rest_nm. The flare epoch may be any
    phase -20..+60 d where the template is >= 30% of its peak."""
    L = {}
    for c, tps in lib.templates.items():
        ls = []
        for tp in tps:
            m0 = tp.evaluate(PHI, np.full(PHI.shape, lam_rest_nm))
            m1 = tp.evaluate(PHI + dt_rest, np.full(PHI.shape, lam_rest_nm))
            s0 = 10 ** (-0.4 * (m0 - tp.peak_mag))
            s1 = np.nan_to_num(10 ** (-0.4 * (m1 - tp.peak_mag)), nan=0.0)
            ok = np.isfinite(s0) & (s0 >= 0.3 * np.nanmax(s0))
            if ok.any():
                e = np.hypot(qe, 0.05)
                ls.append(np.mean(np.exp(-0.5 * ((q - s1[ok] / s0[ok]) / e) ** 2) / e))
        L[c] = np.mean(ls) if ls else 0.0
    sn = np.mean([L[c] for c in L if c != "TDE"])
    return float(np.log(L["TDE"] / sn)) if L["TDE"] > 0 and sn > 0 else np.nan


def model_checks(obj, imgs, cand):
    """Sparse-model scores without / with host redshift (opt-in z in hcv_tde.sparse.score) and fade BFs."""
    from astropy.cosmology import Planck18
    from joblib import Parallel, delayed
    import run_sparse_hcv as rsh
    sys.path.insert(0, str(REPO / "src"))
    from hcv_tde import sparse as sb
    from hcv_tde.lightcurve import filter_wavelength_nm as lamf
    lib = rsh.library()
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(cand.match_id) & (lc.mag_err <= 0.5)]
    zmap = obj.set_index("match_id").z_host.to_dict()

    def rescore(mid):
        g = lc[lc.match_id == mid]
        z = zmap.get(mid, np.nan)
        out = dict(match_id=mid, z=z)
        args = (g.mjd.values, g.mag.values, g.mag_err.values, g["filter"].values, lib, lamf)
        modes = {"noz": {}}
        if np.isfinite(z):
            modes.update(z=dict(z=z), z_d=dict(z=z, dist_mpc=Planck18.luminosity_distance(z).value))
        for mode, kw in modes.items():
            r = sb.score(*args, **kw, **rsh.KW)
            out.update({f"{k}_{mode}": r[k] for k in ("lnB_TDE_vs_rest", "lnB_flare_vs_null", "P_TDE", "P_SNIa",
                                                       "P_SNII", "P_OtherSN", "P_Stochastic")})
        return out
    ms = pd.DataFrame(Parallel(n_jobs=16, backend="threading")(delayed(rescore)(m) for m in cand.match_id))
    fr = []
    for r in obj[np.isfinite(obj.fade_dt_rest)].itertuples():
        im = imgs[imgs.match_id == r.match_id]
        pk = im.loc[im.z.idxmin()]
        zz = r.z_host if np.isfinite(r.z_host) else 0.0
        fr.append(dict(match_id=r.match_id, lnBF_fade_TDE_vs_SN=fade_bf(lib, r.fade_dt_rest, r.fade_excess_left,
                                                                         r.fade_excess_err, sc.PIVOT_A.get(pk.filt, np.nan) / 10 / (1 + zz))))
    ms = ms.merge(pd.DataFrame(fr), on="match_id", how="left").merge(obj[["match_id", "known", "known_name", "verdict"]], on="match_id")
    ms.to_csv(OUT / "model_checks.csv", index=False)
    return ms


if __name__ == "__main__":
    o, v, im = main()
    model_checks(o, im, select_flares())
