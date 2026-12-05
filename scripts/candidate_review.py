"""Everything needed to vet sparse-flare TDE candidates by eye, one folder per candidate.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\candidate_review.py [--csv data\\sparse\\sparse_tde_shortlist.csv] [--jobs 4]

Per candidate, data/candidate_review/<match_id>/ gets:
  - HST per-visit cutouts (FITS), per-filter GIF movies (image | image minus median of all visits),
    open_in_ds9_<filter>.bat (all visits locked on WCS, blinking), marks.reg, summary.png (median image +
    between-visit variability map)  -- from scripts/photocenter_movies.run_source
  - lightcurve.csv / lightcurve.png: the HCV photometry, points > 3 sigma and 0.1 mag above the filter
    median highlighted, and the sparse model's best TDE peak time
  - legacy_survey.jpg: ground-based colour image (Legacy Surveys DR10, 64" across)
  - catalogs.txt / catalogs.json: SIMBAD (5"), NED (10"), HyperLEDA (30"), Milliquas (3"), GLADE+ (10"),
    Gaia DR3 (2"), VSX (5"), Chandra CSC 2 (5") around the source
  - README.txt: scores and what each number means
and data/candidate_review/index.csv summarises all candidates. Re-running resumes (cutouts are kept).
Needs network access to MAST (mast.stsci.edu, catalogs.mast.stsci.edu, hla.stsci.edu), CDS
(vizier / simbad .cds.unistra.fr), ned.ipac.caltech.edu and www.legacysurvey.org.
"""
import argparse
import json
import logging
import sys
import types
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
log = logging.getLogger("review")

VIZIER = {   # name: (catalogue, radius arcsec)
    "HyperLEDA": ("VII/237/pgc", 30), "Milliquas": ("VII/294/catalog", 3), "GLADE+": ("VII/291/gladep", 10),
    "Gaia DR3": ("I/355/gaiadr3", 2), "VSX": ("B/vsx/vsx", 5), "Chandra CSC2": ("IX/57/csc2master", 5),
}
LEGACY = "https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra}&dec={dec}&layer=ls-dr10&pixscale=0.25&size=256"
# CDS Strasbourg (vizier/simbad.cds.unistra.fr) went offline in November 2026; these are its official CfA
# mirrors. Switch back to "vizier.cds.unistra.fr" / "simbad.cds.unistra.fr" once CDS is restored.
VIZIER_SERVER = "vizier.cfa.harvard.edu"
SIMBAD_SERVER = "simbad.harvard.edu"


def catalogs(ra, dec):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier
    c = SkyCoord(ra, dec, unit="deg")
    out = {}
    v = Vizier(columns=["**", "+_r"], row_limit=20, vizier_server=VIZIER_SERVER)
    for name, (cat, rad) in VIZIER.items():
        try:
            t = v.query_region(c, radius=rad * u.arcsec, catalog=cat)
            out[name] = t[0].to_pandas().head(10) if len(t) else pd.DataFrame()
        except Exception as e:
            out[name] = f"query failed: {e}"
    try:
        from astroquery.simbad import Simbad, conf as simbad_conf
        simbad_conf.server = SIMBAD_SERVER
        s = Simbad()
        s.add_votable_fields("otype", "rvz_redshift")
        t = s.query_region(c, radius=5 * u.arcsec)
        out["SIMBAD"] = t.to_pandas() if t is not None else pd.DataFrame()
    except Exception as e:
        out["SIMBAD"] = f"query failed: {e}"
    try:
        from astroquery.ipac.ned import Ned
        t = Ned.query_region(c, radius=10 * u.arcsec)
        out["NED"] = t.to_pandas()[[k for k in ("Object Name", "Type", "Redshift", "Separation") if k in t.colnames]]
    except Exception as e:
        out["NED"] = f"query failed: {e}"
    return out


def write_catalogs(folder, cats):
    lines, js = [], {}
    for k, v in cats.items():
        lines.append(f"=== {k}")
        if isinstance(v, str):
            lines.append(v); js[k] = v
        elif v.empty:
            lines.append("(nothing within the search radius)"); js[k] = []
        else:
            lines.append(v.to_string(index=False, max_colwidth=40)); js[k] = json.loads(v.to_json(orient="records"))
        lines.append("")
    (folder / "catalogs.txt").write_text("\n".join(lines), encoding="utf-8")
    (folder / "catalogs.json").write_text(json.dumps(js, indent=1, default=str), encoding="utf-8")


def cat_summary(cats, ra=None, dec=None):
    def n(k):
        v = cats.get(k)
        return np.nan if isinstance(v, str) or v is None else len(v)
    s = {f"n_{k.replace(' ', '_').replace('+', 'plus')}": n(k) for k in cats}
    v = cats.get("SIMBAD")
    if isinstance(v, pd.DataFrame) and len(v) and ra is not None:
        from astropy.coordinates import SkyCoord
        sep = SkyCoord(ra, dec, unit="deg").separation(SkyCoord(v["ra"].to_numpy(), v["dec"].to_numpy(), unit="deg")).arcsec
        i = int(np.argmin(sep))
        s.update(simbad_nearest=str(v["main_id"].iloc[i]), simbad_nearest_type=str(v["otype"].iloc[i]),
                 simbad_nearest_sep_arcsec=float(sep[i]))
    v = cats.get("NED")
    if isinstance(v, pd.DataFrame) and len(v) and "Separation" in v:
        v = v.assign(sep_arcsec=pd.to_numeric(v["Separation"], errors="coerce") * 60).sort_values("sep_arcsec")  # arcmin -> arcsec
        r = v.iloc[0]
        s.update(ned_nearest=str(r["Object Name"]), ned_nearest_type=str(r["Type"]),
                 ned_nearest_sep_arcsec=float(r["sep_arcsec"]),
                 ned_nearest_redshift=float(pd.to_numeric(r["Redshift"], errors="coerce")))
    v = cats.get("Gaia DR3")
    if isinstance(v, pd.DataFrame) and len(v):
        r = v.iloc[0]
        s["gaia_parallax_over_error"] = float(r.get("Plx", np.nan) / r.get("e_Plx", np.nan)) if "Plx" in v else np.nan
        s["gaia_pm"] = float(np.hypot(r.get("pmRA", np.nan), r.get("pmDE", np.nan))) if "pmRA" in v else np.nan
    return s


def lightcurve(folder, d, row):
    d = d.sort_values("mjd").copy()
    d["bright_point"] = False
    for f, g in d.groupby("filter"):
        dm = np.median(g.mag) - g.mag
        d.loc[g.index, "bright_point"] = (dm > 0.1) & (dm > 3 * np.hypot(g.mag_err, 0.02))
    d.to_csv(folder / "lightcurve.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for f, g in d.groupby("filter"):
        p = ax.errorbar(g.mjd, g.mag, g.mag_err, fmt="o", ms=3, lw=0.8, label=f"{f} ({len(g)})")
        b = g[g.bright_point]
        ax.plot(b.mjd, b.mag, "o", ms=9, mfc="none", mec=p[0].get_color(), mew=1.3)
    if np.isfinite(row.get("TDE_t0_map", np.nan)):
        ax.axvline(row["TDE_t0_map"], color="k", ls=":", lw=1, label="best TDE peak time")
    ax.invert_yaxis(); ax.set_xlabel("MJD"); ax.set_ylabel("HCV magnitude")
    ax.set_title(f"HCV {int(row['match_id'])}: open circles = > 3 sigma and > 0.1 mag above filter median", fontsize=9)
    ax.legend(fontsize=7, ncol=3, frameon=False)
    fig.savefig(folder / "lightcurve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return int(d.bright_point.sum())


def legacy_image(folder, ra, dec):
    f = folder / "legacy_survey.jpg"
    if f.exists():
        return True
    try:
        with urllib.request.urlopen(LEGACY.format(ra=ra, dec=dec), timeout=60) as r:
            f.write_bytes(r.read())
        return True
    except Exception as e:
        log.warning("legacy image failed: %s", e)
        return False


README = """HCV {match_id}   RA {ra:.6f}  Dec {dec:+.6f}
Triage before review: {triage}

Sparse Bayesian model (hcv_tde.sparse; ln B = natural-log Bayes factor)
  ln B flare vs no flare (constant or random-walk variability): {lnB_flare_vs_null:.2f}   (> 3.29 = significant; 1% false alarms on simulations)
  ln B TDE vs mean of other classes (SN Ia, SN II, other SN, random walk, constant): {lnB_TDE_vs_rest:.2f}
     caution: on real ZTF light curves cut to <= 5 points this ranking was at chance (ROC AUC ~0.5)
  P(TDE) {P_TDE:.2f}  P(SN Ia) {P_SNIa:.2f}  P(SN II) {P_SNII:.2f}  P(other SN) {P_OtherSN:.2f}  P(random walk) {P_Stochastic:.2f}  P(constant) {P_Constant:.2f}
  best TDE peak: MJD {TDE_t0_map:.1f}, peak mag {TDE_peak_mag_map:.2f}
Light curve: {n_points} good points, {n_filters} filters, {span:.0f} d span, {n_bright} bright points
Funnel verdict (light-curve checks): {reason}
HST concentration index: {ci}   (> 2.26 = extended; funnel calibration on catalogued variable stars)

Files
  lightcurve.png / .csv            HCV photometry; open circles = bright points
  movie_<filter>.gif               each visit: image | image minus median of all visits
  open_in_ds9_<filter>.bat         same visits in DS9, WCS-locked, blinking (needs SAOImage DS9)
  summary.png                      median image and between-visit variability map, photocentre marked
  legacy_survey.jpg                ground-based colour image (64" across, north up)
  catalogs.txt / .json             SIMBAD, NED, HyperLEDA, Milliquas, GLADE+, Gaia DR3, VSX, Chandra CSC2
"""


def one(r, out_root, size):
    import photocenter_movies as pm
    folder = out_root / str(int(r["match_id"]))
    folder.mkdir(parents=True, exist_ok=True)
    res = {"match_id": int(r["match_id"])}
    ns = types.SimpleNamespace(match_id=int(r["match_id"]), ra=r["ra"], dec=r["dec"], host_pgc=np.nan,
                               nucleus_offset_arcsec=np.nan, ci=r.get("ci", np.nan), disk_name=None,
                               reason=r.get("reason", ""))
    try:
        s = pm.run_source(ns, None, out_root, size, 0.3) or {}
        res.update({k: s.get(k) for k in ("n_images", "band", "n_frames", "source_to_photocentre_arcsec",
                                          "variability_peak_to_photocentre_arcsec")})
    except Exception as e:
        res["hst_error"] = str(e)[:200]
    try:
        cats = catalogs(r["ra"], r["dec"])
        write_catalogs(folder, cats)
        res.update(cat_summary(cats, r["ra"], r["dec"]))
    except Exception as e:
        res["catalog_error"] = str(e)[:200]
    res["legacy_image"] = legacy_image(folder, r["ra"], r["dec"])
    res["n_movies"] = len(list(folder.glob("movie_*.gif")))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO / "data" / "sparse" / "sparse_tde_shortlist.csv"))
    ap.add_argument("--triage", default=str(REPO / "data" / "sparse" / "shortlist_triage.csv"))
    ap.add_argument("--out", default=str(REPO / "data" / "candidate_review"))
    ap.add_argument("--jobs", type=int, default=4, help="parallel sources (MAST rate-limits above ~4)")
    ap.add_argument("--size", type=int, default=250, help="HST cutout size in pixels")
    a = ap.parse_args()
    run(pd.read_csv(a.csv), Path(a.out), a.jobs, a.size,
        pd.read_csv(a.triage) if Path(a.triage).exists() else None)


def run(cands, out_root, jobs=4, size=250, triage=None):
    from joblib import Parallel, delayed
    out_root.mkdir(parents=True, exist_ok=True)
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.match_id.isin(cands.match_id) & (lc.mag_err <= 0.5)]
    tri = dict(zip(triage.match_id, triage.triage)) if triage is not None else {}
    rows = [r for _, r in cands.iterrows()]
    nb = {}
    for r in rows:
        folder = out_root / str(int(r["match_id"]))
        folder.mkdir(parents=True, exist_ok=True)
        nb[int(r["match_id"])] = lightcurve(folder, lc[lc.match_id == r["match_id"]], r)
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(r, out_root, size) for r in rows)
    res = pd.DataFrame(res)
    for r in rows:
        mid = int(r["match_id"])
        vals = {k: (r[k] if pd.notna(r.get(k, np.nan)) else np.nan) for k in r.index}
        vals.update(n_bright=nb[mid], triage=tri.get(mid, ""), ci=r.get("ci") if pd.notna(r.get("ci")) else "not measured")
        txt = README
        for k in ("lnB_flare_vs_null", "lnB_TDE_vs_rest", "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN", "P_Stochastic",
                  "P_Constant", "TDE_t0_map", "TDE_peak_mag_map", "span"):
            vals[k] = float(vals.get(k, np.nan))
        (out_root / str(mid) / "README.txt").write_text(txt.format(**vals), encoding="utf-8")
    keep = ["match_id", "ra", "dec", "n_points", "span", "n_filters", "lnB_flare_vs_null", "lnB_TDE_vs_rest",
            "P_TDE", "ci", "label", "reason"]
    idx = cands[[k for k in keep if k in cands]].merge(res, on="match_id", how="left")
    idx.insert(1, "triage", idx.match_id.map(tri))
    idx["n_bright"] = idx.match_id.map(nb)
    idx.sort_values("lnB_TDE_vs_rest", ascending=False).to_csv(out_root / "index.csv", index=False)
    return idx


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
