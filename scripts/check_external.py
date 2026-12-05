"""Check the physics-rule star types against independent variable-star catalogues.

Cepheids in nearby galaxies:
  SH0ES (Hoffmann et al. 2016, J/ApJ/830/10, 19 hosts), M101 (Shappee & Stanek 2011, J/ApJ/733/124),
  NGC 4258 (Macri et al. 2006, J/ApJ/652/1133).
Bulge (Baade's window, incl. SWEEPS):
  OGLE-IV eclipsing + ellipsoidal binaries (Soszynski et al. 2016, J/AcA/66/405),
  OGLE-IV RR Lyrae (Soszynski et al. 2014, J/AcA/64/177).

Uses the Harvard VizieR mirror (Strasbourg times out). Downloads are cached in data/external/.
Matching: nearest neighbour within 2" gives a per-group astrometric offset (median, needs >= 5 pairs),
then a 0.5" match after removing it. Chance matches are estimated by repeating the match with the
catalogue shifted by 10" (4 directions, averaged).

Writes data/classify/external_matches.csv and data/classify/external_checks.json. Run with -I.
"""
import json
import os

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
import io
import time

import requests
from astropy.io.votable import parse

SERVER = "vizier.cfa.harvard.edu"
EXT = "data/external"
C = "data/classify"
R_MATCH = 0.5
os.makedirs(f"{EXT}/cepheids", exist_ok=True)
os.makedirs(f"{EXT}/ogle", exist_ok=True)



def cached(path, fn):
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = fn()
    df.to_parquet(path, index=False)
    return df


def viz(params, tries=8, empty_ok=False):
    """VizieR ASU query on the mirror. One of the mirror's back-end servers answers with no table at all,
    so a reply without a TABLE element is retried; a table with zero rows is a real empty answer."""
    p = {"-out.max": "unlimited", "-out.all": "", **params}
    for k in range(tries):
        try:
            r = requests.post(f"https://{SERVER}/viz-bin/votable", data=p, timeout=300)
            if b"<TABLE" in r.content:
                with __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    return parse(io.BytesIO(r.content)).get_first_table().to_table().to_pandas()
        except Exception as e:
            print("  retry after", type(e).__name__, flush=True)
        time.sleep(1 + k)
    if empty_ok:     # a name that is not in the table also comes back without a TABLE element
        return pd.DataFrame()
    raise RuntimeError(f"no table from {SERVER} for {params.get('-source')}")


def table(cat):
    print("downloading", cat, flush=True)
    return viz({"-source": cat})


def radec(df):
    if pd.api.types.is_numeric_dtype(df.RAJ2000):
        return SkyCoord(df.RAJ2000.values.astype(float) * u.deg, df.DEJ2000.values.astype(float) * u.deg)
    return SkyCoord(df.RAJ2000.astype(str).values, df.DEJ2000.astype(str).values, unit=(u.hourangle, u.deg))


# ------------------------------------------------------------------ downloads
ceph = []
for cat, name, per in [("J/ApJ/830/10/table5", "SH0ES (Hoffmann+16)", "Per"),
                       ("J/ApJ/733/124/cepheids", "M101 (Shappee+11)", "Per"),
                       ("J/ApJ/652/1133/cep", "NGC4258 (Macri+06)", "Per")]:
    t = cached(f"{EXT}/cepheids/{cat.replace('/', '_')}.parquet", lambda: table(cat))
    sc = radec(t)
    ceph.append(pd.DataFrame({"ext_ra": sc.ra.deg, "ext_dec": sc.dec.deg, "ext_period": t[per].astype(float),
                              "ext_type": "Cepheid", "ext_cat": name,
                              "ext_id": t.iloc[:, t.columns.get_loc("ID") if "ID" in t else 0].astype(str)}))
ceph = pd.concat(ceph, ignore_index=True)
print("catalogue Cepheids:", ceph.ext_cat.value_counts().to_dict())

h = pd.read_parquet(f"{C}/hcv_classes.parquet", columns=["match_id", "ra", "dec", "group_id", "field_type", "target"])
r = pd.read_parquet(f"{C}/star_rule_types.parquet",
                    columns=["match_id", "catalogue_type", "rule_type", "tier", "rule_period", "P", "alias"])
h = h.merge(r, on="match_id", how="left")
h["rule_type"] = h.rule_type.fillna("not analysed (low variability or not a star)")

gc = h.groupby("group_id").agg(ra=("ra", "median"), dec=("dec", "median"), field=("field_type", "first"))
gal = SkyCoord(gc.ra.values * u.deg, gc.dec.values * u.deg).galactic
gc["l"], gc["b"] = gal.l.wrap_at(180 * u.deg).deg, gal.b.deg
bulge = gc[(gc.l.abs() < 12) & (gc.b.abs() < 10) & gc.field.str.startswith("Milky")]


def ogle_region(gid):
    m = h[h.group_id == gid]
    cen = SkyCoord(np.median(m.ra) * u.deg, np.median(m.dec) * u.deg)
    rad = cen.separation(SkyCoord(m.ra.values * u.deg, m.dec.values * u.deg)).max() + 5 * u.arcsec
    out = []
    for cat, typ in [("J/AcA/66/405/ident", "eclipsing binary"), ("J/AcA/64/177/ident", "RR Lyrae")]:
        t = viz({"-source": cat, "-c": f"{cen.ra.deg} {cen.dec.deg:+}", "-c.rs": f"{rad.to(u.arcsec).value:.1f}"})
        if len(t):
            t["ext_type"] = typ
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


og = []
for gid in bulge.index:
    t = cached(f"{EXT}/ogle/ident_{gid}.parquet", lambda: ogle_region(gid))
    if len(t):
        og.append(t)
og = pd.concat(og, ignore_index=True).drop_duplicates("Star")
print("OGLE stars in the bulge groups:", og.ext_type.value_counts().to_dict(), " subtypes:", og.Type.value_counts().to_dict())


# periods: the mirror only answers single-name queries, so fetch them only for OGLE stars that have an
# HCV source within 2.5 arcsec (before the astrometric offset is removed)
_sc = radec(og)
_hb = h[h.group_id.isin(bulge.index)]
_i, _d2, _ = _sc.match_to_catalog_sky(SkyCoord(_hb.ra.values * u.deg, _hb.dec.values * u.deg))
og["Star"] = og.Star.astype(str)
near_names = og.Star[_d2 < 2.5 * u.arcsec].tolist()
print("OGLE stars with an HCV source within 2.5 arcsec:", len(near_names), flush=True)


def one(name):
    if "ECL" in name:
        for cat in ["J/AcA/66/405/ecl", "J/AcA/66/405/ell"]:
            t = viz({"-source": cat, "Star": name}, tries=3, empty_ok=True)
            if len(t):
                return {"Star": name, "Imag": float(t.Imag.iloc[0]), "Porb": float(t.Porb.iloc[0])}
    else:
        t = viz({"-source": "J/AcA/64/177/rrabc", "Star": name}, tries=3, empty_ok=True)
        if len(t):
            ic = [c for c in t.columns if "Imag" in c][0]
            return {"Star": name, "Imag": float(t[ic].iloc[0]), "Porb": float(t.Per.iloc[0])}
    return {"Star": name, "Imag": np.nan, "Porb": np.nan}


pp_path = f"{EXT}/ogle/params.parquet"
pp = pd.read_parquet(pp_path) if os.path.exists(pp_path) else pd.DataFrame(columns=["Star", "Imag", "Porb"])
todo = [n for n in near_names if n not in set(pp.Star)]
if todo:
    for k in range(0, len(todo), 25):
        pp = pd.concat([pp, pd.DataFrame([one(n) for n in todo[k:k + 25]])], ignore_index=True)
        pp.to_parquet(pp_path, index=False)
        print("  periods fetched:", len(pp), flush=True)
pp = pp.drop_duplicates("Star")
og = og.merge(pp, on="Star", how="left")
sc = radec(og)
ogle = pd.DataFrame({"ext_ra": sc.ra.deg, "ext_dec": sc.dec.deg, "ext_period": og.Porb.astype(float),
                     "ext_type": np.where(og.Type.astype(str).str.upper().str.startswith("ELL"), "ellipsoidal binary",
                                          og.ext_type),
                     "ext_cat": "OGLE-IV", "ext_id": og.Star.astype(str), "ext_Imag": og.Imag.astype(float)})


# ------------------------------------------------------------------ matching
def match(hs, ext, shift=None):
    """per-group offset, then R_MATCH match; returns hs rows with ext columns (NaN when unmatched)."""
    e = ext.copy()
    if shift is not None:
        e["ext_dec"] = e.ext_dec + shift[1] / 3600
        e["ext_ra"] = e.ext_ra + shift[0] / 3600 / np.cos(np.deg2rad(e.ext_dec))
    ce = SkyCoord(e.ext_ra.values * u.deg, e.ext_dec.values * u.deg)
    out = []
    for gid, g in hs.groupby("group_id"):
        cg = SkyCoord(g.ra.values * u.deg, g.dec.values * u.deg)
        i, d2, _ = cg.match_to_catalog_sky(ce)
        near = d2 < 2 * u.arcsec
        dra = dde = 0.0
        if near.sum() >= 5:
            dra = np.median(((ce.ra[i] - cg.ra) * np.cos(cg.dec.rad)).to(u.arcsec).value[near])
            dde = np.median((ce.dec[i] - cg.dec).to(u.arcsec).value[near])
        cg2 = SkyCoord(cg.ra + dra * u.arcsec / np.cos(cg.dec.rad), cg.dec + dde * u.arcsec)
        i, d2, _ = cg2.match_to_catalog_sky(ce)
        ok = d2 < R_MATCH * u.arcsec
        gg = g.copy()
        gg["sep"] = np.where(ok, d2.to(u.arcsec).value, np.nan)
        for col in ["ext_type", "ext_cat", "ext_id", "ext_period"] + (["ext_Imag"] if "ext_Imag" in e else []):
            gg[col] = np.where(ok, e[col].values[i], None if e[col].dtype == object else np.nan)
        gg["offset_arcsec"] = np.hypot(dra, dde)
        out.append(gg)
    return pd.concat(out)


def chance(hs, ext):
    shifts = [(10, 0), (-10, 0), (0, 10), (0, -10)]
    return np.mean([match(hs, ext, s).ext_type.notna().sum() for s in shifts])


def period_agree(p, q):
    r = p / q
    return pd.Series(np.select([np.abs(r - 1) < 0.02, (np.abs(r - 2) < 0.04) | (np.abs(r - 0.5) < 0.01)],
                               ["same", "half/double"], "different"), index=p.index).where(p.notna() & q.notna())


report = {}
rows = []
TYPED = ["RR Lyrae", "Cepheid", "eclipsing binary", "long-period / Mira", "short-period pulsator"]

for label, ext, fields in [("Cepheids, nearby galaxies", ceph, ["Nearby galaxy"]),
                           ("OGLE bulge", ogle, None)]:
    hs = h[h.field_type.isin(fields)] if fields else h[h.group_id.isin(bulge.index)]
    m = match(hs, ext)
    # only groups the catalogue actually covers
    cover = m.groupby("group_id").ext_type.apply(lambda s: s.notna().sum())
    covered = cover[cover >= 3].index
    m = m[m.group_id.isin(covered)]
    hs_c = hs[hs.group_id.isin(covered)]
    n_chance = chance(hs_c, ext)
    m["period_check"] = period_agree(m.rule_period, m.ext_period)
    mm = m[m.ext_type.notna()]
    print(f"\n===== {label}: {len(covered)} Hubble groups covered, {len(hs_c)} HCV sources, "
          f"{len(mm)} matched within {R_MATCH}\" (chance matches expected: {n_chance:.1f})")
    print("matched catalogue stars, by HCV rule type:\n", pd.crosstab(mm.rule_type, mm.ext_type).to_string())
    rep = {"groups": int(len(covered)), "hcv_sources": int(len(hs_c)), "matched": int(len(mm)),
           "chance_expected": round(float(n_chance), 1),
           "matched_by_rule_type": pd.crosstab(mm.rule_type, mm.ext_type).to_dict()}
    for t in TYPED:
        for tiers in [("secure",), ("secure", "probable"), ("secure", "probable", "possible")]:
            called = m[(m.rule_type == t) & m.tier.isin(tiers)]
            if not len(called):
                continue
            hit = called.ext_type.notna()
            same_type = (called.ext_type == t) | ((t == "eclipsing binary") & (called.ext_type == "ellipsoidal binary"))
            pc = called[same_type].period_check.value_counts().to_dict()
            key = f"{t} [{'+'.join(tiers)}]"
            rep[key] = {"called": int(len(called)), "in_catalogue": int(hit.sum()), "same_type": int(same_type.sum()),
                        "period": pc}
            print(f"  {key:45s} called {len(called):4d}  in catalogue {hit.sum():4d}  same type {same_type.sum():4d}"
                  f"  periods {pc}")
    # how the rules treat catalogue stars Hubble sees
    rep["catalogue_stars_seen"] = mm.groupby("ext_type").rule_type.value_counts().unstack(fill_value=0).to_dict()
    report[label] = rep
    if "ext_Imag" in mm:
        print("OGLE I mag of matched stars:", mm.ext_Imag.describe().round(2).to_dict())
    rows.append(mm.assign(check=label))

out = pd.concat(rows)
out.to_csv(f"{C}/external_matches.csv", index=False)
json.dump(report, open(f"{C}/external_checks.json", "w"), indent=1, default=str)





