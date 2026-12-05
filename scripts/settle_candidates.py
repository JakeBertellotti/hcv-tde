"""Settle the sparse-flare TDE survivors: artifacts, AGN evidence, known supernovae, host redshift quality.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\settle_candidates.py

Input: data/sparse/sparse_funnel_survivors.csv (14 sources). For each:

1. Artifact check (HSC per-image photometry, MAST catalogs API cone of 40"):
   every HSC source in the same images gives the image's photometric offset (median deviation of the
   neighbours from their own medians). In each flare image (HCV bright point: > 3 sigma and > 0.1 mag above
   the filter median), report the candidate's brightening after removing that offset, its significance, the
   fraction of neighbours that also brighten by > 3 sigma, and how many independent images (distinct HSC
   images / filters within 2 days) show the flare.
2. AGN evidence: X-ray (Chandra Source Catalog 2.2, 5XMM-DR15, CDF-S 7 Ms, ECDF-S, CDF-N 2 Ms, C-COSMOS,
   XMM-COSMOS, NuSTAR-COSMOS), radio (VLA GOODS-N, COSMOS 3 GHz, ECDF-S, CDF-S), Milliquas, AllWISE AGN
   catalogue (all via HEASARC TAP); mid-IR colours from AllWISE (W1-W2 >= 0.8, Stern+2012) and Spitzer SEIP
   IRAC (Donley+2012 wedge) via IRSA TAP. A deep survey "covers" a candidate when it has a source within 5'.
   X-ray luminosity from the host redshift: L_X > 1e42 erg/s is AGN-like.
3. Host redshift quality: NED redshift table of the host (spectroscopic vs photometric entries).
4. Known supernovae: NED/SIMBAD/TNS were checked by sparse_funnel.py; published deep-field SN tables
   (Strolger+2004, Dahlen+2012, Graur+2014, ...) need VizieR, which was down in November 2026.

Writes data/settle/settle_summary.csv (one row per candidate), artifact_images.csv, multiwavelength.csv,
ned_redshifts.csv. Network: catalogs.mast.stsci.edu, heasarc.gsfc.nasa.gov, irsa.ipac.caltech.edu,
ned.ipac.caltech.edu.
"""
import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "settle"
MAST_DETAILED = "https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/detailed.csv"
HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP"
log = logging.getLogger("settle")

# table: (kind, match radius arcsec, flux column, flux band in keV or label)
HEASARC = {
    "csc": ("X-ray", 3.0, "b_flux_ap", "CSC 2.2 broad"), "xmmssc": ("X-ray", 5.0, "ep_flux", "5XMM-DR15 EPIC"),
    "chandfs7ms": ("X-ray", 2.0, "fb_flux", "CDF-S 7Ms 0.5-7"), "ecdfscxo": ("X-ray", 2.0, "fb_flux", "ECDF-S 0.5-8"),
    "cdfn2msnew": ("X-ray", 2.0, "fb_flux", "CDF-N 2Ms 0.5-8"), "ccosmoscat": ("X-ray", 2.0, "flux", "C-COSMOS"),
    "xmmcosmos": ("X-ray", 4.0, "hb_flux", "XMM-COSMOS 2-10"), "nucosmosfc": ("X-ray", 10.0, "bb_flux", "NuSTAR-COSMOS"),
    "vlagoodsn": ("radio", 2.0, "flux_1p4_ghz", "VLA GOODS-N 1.4GHz"), "vlacos3ghz": ("radio", 2.0, "flux_3_ghz", "VLA-COSMOS 3GHz"),
    "vlaecdfs1p4": ("radio", 2.0, "flux_1p4_ghz", "VLA ECDF-S 1.4GHz"), "vlacdfscat": ("radio", 2.0, "flux_20_cm", "VLA CDF-S 20cm"),
    "milliquas": ("AGN catalogue", 2.0, "rmag", "Milliquas v8"), "allwiseagn": ("AGN catalogue", 3.0, "w1w2_color", "AllWISE AGN"),
}
DEEP = {"chandfs7ms", "ecdfscxo", "cdfn2msnew", "ccosmoscat", "xmmcosmos", "nucosmosfc", "vlagoodsn", "vlacos3ghz",
        "vlaecdfs1p4", "vlacdfscat"}


def _tap(url):
    import pyvo
    return pyvo.dal.TAPService(url)


def _cone(svc, table, cols, ra, dec, r_arcsec):
    q = (f"SELECT {cols} FROM {table} "
         f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r_arcsec / 3600})) = 1")
    if "ra" not in [c.strip() for c in cols.split(",")]:
        q = q.replace(f"SELECT {cols}", f"SELECT {cols}, ra, dec")
    for k in range(3):
        try:
            t = svc.search(q).to_table().to_pandas()
            t["sep_arcsec"] = np.hypot((t["ra"].astype(float) - ra) * np.cos(np.radians(dec)),
                                       t["dec"].astype(float) - dec) * 3600
            return t
        except Exception as e:
            log.warning("%s: %s (retry %d)", table, str(e)[:80], k + 1)
            time.sleep(3 * (k + 1))
    return None


def multiwavelength(c):
    """X-ray / radio / AGN catalogue matches and deep-survey coverage for one candidate."""
    hz = _tap(HEASARC_TAP)
    rows = []
    for tab, (kind, rad, fcol, label) in HEASARC.items():
        m = _cone(hz, tab, f"name, ra, dec, {fcol}", c.ra, c.dec, rad)
        covered = None
        if tab in DEEP:
            near = _cone(hz, tab, "name", c.ra, c.dec, 300)
            covered = near is not None and len(near) > 0
        if m is None:
            rows.append(dict(match_id=c.match_id, table=tab, kind=kind, label=label, status="query failed"))
            continue
        if len(m):
            b = m.sort_values("sep_arcsec").iloc[0]
            rows.append(dict(match_id=c.match_id, table=tab, kind=kind, label=label, status="match", covered=covered,
                             name=str(b["name"]), sep_arcsec=float(b["sep_arcsec"]), value=b[fcol], value_col=fcol))
        else:
            rows.append(dict(match_id=c.match_id, table=tab, kind=kind, label=label,
                             status="no match" if covered is not False else "not covered", covered=covered))
    irsa = _tap(IRSA_TAP)
    w = _cone(irsa, "allwise_p3as_psd", "designation, ra, dec, w1mpro, w2mpro, w1snr, w2snr", c.ra, c.dec, 3.0)
    if w is not None and len(w):
        b = w.sort_values("sep_arcsec").iloc[0]
        ok = (b.w1snr >= 5) & (b.w2snr >= 5)
        rows.append(dict(match_id=c.match_id, table="allwise_p3as_psd", kind="mid-IR", label="AllWISE W1-W2",
                         status="match", name=str(b.designation), sep_arcsec=float(b.sep_arcsec),
                         value=float(b.w1mpro - b.w2mpro) if ok else np.nan, value_col="W1-W2 (snr>=5)",
                         note="" if ok else f"low S/N (w1snr={b.w1snr}, w2snr={b.w2snr}): colour unusable"))
    else:
        rows.append(dict(match_id=c.match_id, table="allwise_p3as_psd", kind="mid-IR", label="AllWISE W1-W2",
                         status="no match" if w is not None else "query failed"))
    s = _cone(irsa, "slphotdr4", "objid, ra, dec, i1_f_ap1, i2_f_ap1, i3_f_ap1, i4_f_ap1", c.ra, c.dec, 2.0)
    if s is not None and len(s):
        b = s.sort_values("sep_arcsec").iloc[0]
        f = [b.get(k) for k in ("i1_f_ap1", "i2_f_ap1", "i3_f_ap1", "i4_f_ap1")]
        donley = np.nan
        if all(pd.notna(x) and x > 0 for x in f):
            x, y = np.log10(f[2] / f[0]), np.log10(f[3] / f[1])
            donley = bool(x >= 0.08 and y >= 0.15 and y >= 1.21 * x - 0.27 and y <= 1.21 * x + 0.27
                          and f[1] > f[0] and f[2] > f[1] and f[3] > f[2])
        rows.append(dict(match_id=c.match_id, table="slphotdr4", kind="mid-IR", label="Spitzer IRAC (Donley wedge)",
                         status="match", name=str(b.objid), sep_arcsec=float(b.sep_arcsec), value=donley,
                         value_col="in Donley+2012 AGN wedge (all 4 bands)",
                         note=(f"[4.5]/[3.6]={f[1] / f[0]:.2f} ({'rising: power-law-like' if f[1] > f[0] else 'falling: starlight-like'})"
                               if pd.notna(f[0]) and pd.notna(f[1]) and f[0] > 0 else "")))
    else:
        rows.append(dict(match_id=c.match_id, table="slphotdr4", kind="mid-IR", label="Spitzer IRAC (Donley wedge)",
                         status="no match" if s is not None else "query failed"))
    return rows


def ned_redshifts(name):
    from astroquery.ipac.ned import Ned
    try:
        t = Ned.get_table(name, table="redshifts").to_pandas()
    except Exception as e:
        return pd.DataFrame([dict(ned_name=name, error=str(e)[:100])])
    t = t.assign(ned_name=name)
    q = t["Qualifiers"].astype(str).str.upper()
    unc = pd.to_numeric(t["Published Redshift Uncertainty"], errors="coerce")
    t["kind"] = np.where(q.str.contains("PHOT"), "photometric",
                         np.where((unc > 0) & (unc < 0.01), "spectroscopic (with uncertainty)", "unclear"))
    return t[["ned_name", "Published Redshift", "Published Redshift Uncertainty", "Refcode", "Qualifiers", "kind"]]


def hsc_cone(ra, dec, radius_arcsec=40.0):
    r = requests.get(MAST_DETAILED, params=dict(ra=ra, dec=dec, radius=radius_arcsec / 3600, pagesize=500000), timeout=300)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), comment="#")


def artifact_check(c, lc):
    """Per flare image: candidate brightening after removing the image offset measured from its neighbours."""
    det = hsc_cone(c.ra, c.dec)
    det = det[(det.MagAper2 > 0) & (det.MagAper2 < 30)].drop_duplicates("CatID")
    det["band"] = det["Detector"].astype(str) + "_" + det["Filter"].astype(str)
    me = det[det.MatchID == c.match_id]
    if me.empty:
        return [dict(match_id=c.match_id, status="candidate not in HSC cone")]
    # neighbours: other sources with >= 5 measurements in the band and not much fainter than the candidate
    nb = det[det.MatchID != c.match_id].copy()
    nb["dev"] = nb.MagAper2 - nb.groupby(["MatchID", "band"]).MagAper2.transform("median")
    nb["n"] = nb.groupby(["MatchID", "band"]).MagAper2.transform("size")
    nb["sig"] = nb.groupby(["MatchID", "band"]).dev.transform(lambda x: 1.4826 * np.median(np.abs(x)))
    nb = nb[(nb.n >= 5) & (nb.MagAper2 < me.MagAper2.median() + 1.5)]
    off = nb.groupby("ImageName").agg(img_offset=("dev", "median"), n_neigh=("dev", "size"))
    nb = nb.join(off, on="ImageName")
    nb["z"] = (nb.dev - nb.img_offset) / nb.sig.clip(lower=0.02)
    frac = nb.groupby("ImageName").z.apply(lambda z: float((z < -3).mean()))
    me = me.join(off, on="ImageName").join(frac.rename("frac_neigh_bright"), on="ImageName")
    me["corr"] = me.MagAper2 - me.img_offset.fillna(0)
    me["dev"] = me["corr"] - me.groupby("band")["corr"].transform("median")
    # noise: the candidate's own scatter is inflated by the flare, so use neighbours of similar brightness
    # in the same band (median of their robust scatter), floor 0.02 mag
    nb_sig = nb.groupby(["MatchID", "band"]).agg(sig=("sig", "first"), mag=("MagAper2", "median")).reset_index()
    def _noise(row):
        g = nb_sig[(nb_sig.band == row.band) & ((nb_sig.mag - row.MagAper2).abs() < 0.75)]
        return float(np.median(g.sig)) if len(g) >= 3 else float(nb_sig[nb_sig.band == row.band].sig.median())
    me["sig"] = [max(0.02, _noise(r)) if np.isfinite(_noise(r)) else np.nan for r in me.itertuples()]
    me["z"] = me.dev / me.sig
    # flare epochs from the HCV light curve
    flares = []
    for f, g in lc.groupby("filter"):
        dm = np.median(g.mag) - g.mag
        b = g[(dm > 0.1) & (dm > 3 * np.hypot(g.mag_err, 0.02))]
        flares += list(b.mjd)
    # one event per group of flare epochs closer than 2 days
    ev, rows = [], []
    for t in sorted(flares):
        if ev and t - ev[-1][-1] <= 2.0:
            ev[-1].append(t)
        else:
            ev.append([t])
    for t0 in [round(float(np.mean(e)), 2) for e in ev]:
        near = me[(me.StartMJD - t0).abs() <= 3.0]
        n_indep = int((near.z < -3).sum())
        bands = ",".join(sorted(set(near.loc[near.z < -3, "band"])))
        for _, x in near.iterrows():
            rows.append(dict(match_id=c.match_id, flare_mjd=t0, image=x.ImageName, band=x.band, mjd=x.StartMJD,
                             dev_mag=x.dev, z=x.z, img_offset=x.img_offset, n_neigh=x.n_neigh,
                             frac_neigh_bright=x.frac_neigh_bright, n_images_bright_within_2d=n_indep,
                             bands_bright=bands))
    return rows or [dict(match_id=c.match_id, status="no flare epoch matched in HSC")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sv = pd.read_csv(REPO / "data" / "sparse" / "sparse_funnel_survivors.csv")
    ver = pd.read_parquet(REPO / "data" / "sparse" / "sparse_funnel_verdicts.parquet").set_index("match_id")
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(sv.match_id) & (lc.mag_err <= 0.5)]
    def one(c):
        log.info("HCV %s", c.match_id)
        a_, n_ = [], None
        try:
            a_ = artifact_check(c, lc[lc.match_id == c.match_id])
        except Exception as e:
            a_ = [dict(match_id=c.match_id, status=f"error: {str(e)[:100]}")]
        m_ = multiwavelength(c)
        name = ver.loc[c.match_id, "ned_galaxy"] if "ned_galaxy" in ver else None
        if isinstance(name, str) and name and name != "nan":
            n_ = ned_redshifts(name).assign(match_id=c.match_id)
        return a_, m_, n_

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(one, list(sv.itertuples())))
    art = [r for a_, _, _ in res for r in a_]
    mw = [r for _, m_, _ in res for r in m_]
    nz = [n_ for _, _, n_ in res if n_ is not None]
    art, mw = pd.DataFrame(art), pd.DataFrame(mw)
    nz = pd.concat(nz, ignore_index=True) if nz else pd.DataFrame()
    art.to_csv(OUT / "artifact_images.csv", index=False)
    mw.to_csv(OUT / "multiwavelength.csv", index=False)
    nz.to_csv(OUT / "ned_redshifts.csv", index=False)

    # one row per candidate
    from astropy.cosmology import Planck18
    rows = []
    for c in sv.itertuples():
        a = art[(art.match_id == c.match_id) & art.get("z", pd.Series(dtype=float)).notna()] if "z" in art else pd.DataFrame()
        m = mw[mw.match_id == c.match_id]
        xr = m[(m.kind == "X-ray") & (m.status == "match")]
        rad = m[(m.kind == "radio") & (m.status == "match")]
        agncat = m[(m.kind == "AGN catalogue") & (m.status == "match")]
        wise = m[(m.table == "allwise_p3as_psd") & (m.status == "match")]
        irac = m[(m.table == "slphotdr4") & (m.status == "match")]
        deep_x = m[(m.kind == "X-ray") & (m.covered == True)].label.tolist()        # noqa: E712
        z = c.ned_z if pd.notna(c.ned_z) else np.nan
        lx = np.nan
        if len(xr) and np.isfinite(z):
            fx = pd.to_numeric(xr.value, errors="coerce").max()
            if np.isfinite(fx) and fx > 0:
                d = Planck18.luminosity_distance(z).to("cm").value
                lx = float(4 * np.pi * d ** 2 * fx)
        zk = nz[nz.match_id == c.match_id]["kind"].value_counts().to_dict() if len(nz) else {}
        best = a.sort_values("z").head(1) if len(a) else pd.DataFrame()
        rows.append(dict(
            match_id=c.match_id, ned_z=z, z_kinds=", ".join(f"{k}: {v}" for k, v in zk.items()),
            flare_abs_mag=c.flare_abs_mag,
            artifact_max_sigma=float(-best.z.iloc[0]) if len(best) else np.nan,
            artifact_n_images_bright=int(a.n_images_bright_within_2d.max()) if len(a) else 0,
            artifact_bands_bright=best.bands_bright.iloc[0] if len(best) else "",
            artifact_frac_neigh_bright_in_flare_image=float(best.frac_neigh_bright.iloc[0]) if len(best) else np.nan,
            xray_match=", ".join(f"{r.label} ({r.sep_arcsec:.1f}\")" for r in xr.itertuples()),
            xray_deep_coverage_no_match=", ".join(sorted(set(deep_x) - set(xr.label))),
            log_LX=np.log10(lx) if np.isfinite(lx) and lx > 0 else np.nan,
            radio_match=", ".join(f"{r.label} ({r.sep_arcsec:.1f}\")" for r in rad.itertuples()),
            agn_catalogue=", ".join(f"{r.label} {r.name}" for r in agncat.itertuples()),
            wise_w1w2=float(wise.value.iloc[0]) if len(wise) and pd.notna(wise.value.iloc[0]) else np.nan,
            irac_donley_agn=irac.value.iloc[0] if len(irac) else None,
            wise_note=wise.note.iloc[0] if len(wise) and "note" in wise else "",
            irac_note=irac.note.iloc[0] if len(irac) and "note" in irac else ""))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "settle_summary.csv", index=False)
    return s, art, mw, nz


# ---------------------------------------------------------------- flare colour test
PIVOT_A = {"F435W": 4329, "F475W": 4747, "F555W": 5361, "F606W": 5889, "F625W": 6311, "F775W": 7693,
           "F814W": 8045, "F850LP": 9033, "F105W": 10552, "F125W": 12486, "F140W": 13923, "F160W": 15369}


def bb_colour(T, l1, l2):
    """AB colour m(l1) - m(l2) of a blackbody at temperature T (rest wavelengths in Angstrom)."""
    h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    B = lambda lam: (c / (lam * 1e-8)) ** 3 / np.expm1(h * c / (lam * 1e-8 * k * T))
    return -2.5 * np.log10(B(l1) / B(l2))


def flare_colours(art, host_mags, z_by_id):
    """For each visit with >= 2 filters and at least one >=3 sigma image: colour of the added (flare) flux.

    dev_mag in each filter gives flare/host flux ratio r = 10**(-0.4 dev) - 1; flare colour =
    host colour - 2.5 log10(r1 / r2). Compared with a 1.5-4e4 K blackbody (optical TDEs) at the host z.
    A spike in one filter with a simultaneous flat filter gives a colour bluer than any blackbody.
    """
    from scipy.optimize import brentq
    a = art[art.get("z").notna()].copy()
    a["visit"] = a.image.str.split("_").str[1:3].str.join("_")
    a["f"] = a.band.str.split("_").str[-1]
    out = []
    for (mid, visit), d in a.groupby(["match_id", "visit"]):
        d = d.drop_duplicates("image").sort_values("f", key=lambda s: s.map(PIVOT_A))
        if len(d) < 2 or not (d.z <= -3).any():
            continue
        zz = z_by_id.get(mid, np.nan)
        zz = 0.0 if not np.isfinite(zz) else zz
        for i in range(len(d) - 1):
            b1, b2 = d.iloc[i], d.iloc[i + 1]
            hc = host_mags[mid].get(b1.f, np.nan) - host_mags[mid].get(b2.f, np.nan)
            r1, r2 = 10 ** (-0.4 * b1.dev_mag) - 1, 10 ** (-0.4 * b2.dev_mag) - 1
            fc = hc - 2.5 * np.log10(r1 / r2) if r1 > 0 and r2 > 0 else np.nan
            l1, l2 = PIVOT_A[b1.f] / (1 + zz), PIVOT_A[b2.f] / (1 + zz)
            T = np.nan
            if np.isfinite(fc) and bb_colour(1e6, l1, l2) < fc < bb_colour(1e3, l1, l2):
                T = brentq(lambda t: bb_colour(t, l1, l2) - fc, 1e3, 1e6)
            out.append(dict(match_id=mid, visit=visit, bands=f"{b1.f}-{b2.f}", dev1=b1.dev_mag, dev2=b2.dev_mag,
                            host_colour=hc, flare_colour=fc, z_used=zz, T_bb=T,
                            tde_colour_hot=bb_colour(4e4, l1, l2), tde_colour_cool=bb_colour(1.5e4, l1, l2),
                            rayleigh_jeans_limit=-5 * np.log10(PIVOT_A[b2.f] / PIVOT_A[b1.f])))
    return pd.DataFrame(out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
