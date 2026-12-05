"""Real labels for HCV sources by positional cross-match with catalogs of known objects.

    VSX (B/vsx/vsx)            variable stars  -> "Periodic", "Nova/CV", or SN types
    Milliquas (VII/294)        quasars / AGN   -> "AGN"
    Asiago SN (B/sn/sncat)     supernovae      -> "SNIa", "SNII"

Queries go to VizieR in chunks of many positions at once and are cached per chunk.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from .config import Paths
from .data import _angsep_arcsec

log = logging.getLogger(__name__)

CATALOGS = {
    "VSX": ("B/vsx/vsx", ["Name", "RAJ2000", "DEJ2000", "Type", "Period"]),
    "Milliquas": ("VII/294/catalog", ["Name", "RAJ2000", "DEJ2000", "Type", "z"]),
    "AsiagoSN": ("B/sn/sncat", ["SN", "RAJ2000", "DEJ2000", "Type"]),
}
PRIORITY = ["AsiagoSN", "Milliquas", "VSX"]   # a supernova/AGN match beats a variable-star match

# VSX type codes (https://www.aavso.org/vsx/index.php?view=about.vartypes)
_VSX_PERIODIC = re.compile(r"^(RR|CEP|DCEP|CW|RV|M$|SR|EA|EB|EW|ELL|DSCT|HADS|GDOR|ROT|BY|ACV|BCEP|SPB|ZZ|LPV)")
_VSX_NOVA_CV = re.compile(r"^(N|NA|NB|NC|NR|UG|CV|NL|ZAND|AM|DQ)")


def vsx_class(t: str) -> str | None:
    t = (t or "").strip().upper()
    if not t or ":" in t or "|" in t:      # uncertain or multiple types: don't use as a label
        return None
    if t.startswith("SN"):
        return "SNIa" if "IA" in t else ("SNII" if "II" in t else None)
    if _VSX_PERIODIC.match(t):
        return "Periodic"
    if _VSX_NOVA_CV.match(t):
        return "Nova/CV"
    return None


def milliquas_class(t: str) -> str | None:
    t = (t or "").strip().upper()
    return "AGN" if t and t[0] in "QABKN" else None   # QSO, AGN, BL Lac, type-2 QSO, NLAGN


def asiago_class(t: str) -> str | None:
    t = (t or "").strip()
    if t.startswith("Ia"):
        return "SNIa"
    if t.startswith("II"):
        return "SNII"
    return None


CLASSIFY = {"VSX": vsx_class, "Milliquas": milliquas_class, "AsiagoSN": asiago_class}


def _query_chunk(cat_id: str, cols: list[str], ra, dec, radius_arcsec: float) -> pd.DataFrame:
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    v = Vizier(columns=cols + ["_q"], row_limit=-1, timeout=600)
    res = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius_arcsec * u.arcsec, catalog=cat_id)
    if len(res) == 0:
        return pd.DataFrame(columns=cols + ["_q"])
    t = res[0]
    df = t.to_pandas()
    # Sexagesimal (Asiago) or degrees (VSX, Milliquas): normalise to degrees.
    c = SkyCoord(t["RAJ2000"], t["DEJ2000"], unit=(u.hourangle, u.deg)) \
        if t["RAJ2000"].dtype.kind in "US" else SkyCoord(t["RAJ2000"], t["DEJ2000"], unit="deg")
    df["ra_cat"], df["dec_cat"] = c.ra.deg, c.dec.deg
    return df


def find_nuclear(sources: pd.DataFrame, paths: Paths, radius_arcsec: float = 3.0,
                 chunk: int = 2000) -> pd.DataFrame:
    """HCV sources within ``radius_arcsec`` of a catalogued galaxy centre (HyperLEDA).

    TDEs happen at galaxy nuclei. HyperLEDA positions are good to ~1-2", so 3" catches a
    nucleus without reaching far into the disk. Batched like ``crossmatch`` (one VizieR query
    per ``chunk`` positions, cached). One row per nuclear source, nearest centre:
    match_id, host_pgc, nucleus_offset_arcsec, host_d25_arcsec.
    """
    from .config import VIZIER_HYPERLEDA

    cache = paths.cache / "crossmatch"
    cache.mkdir(parents=True, exist_ok=True)
    src = sources[["match_id", "ra", "dec"]].reset_index(drop=True)
    hits = []
    for start in range(0, len(src), chunk):
        f = cache / f"HyperLEDA_{len(src)}_{start:07d}_{radius_arcsec:.1f}.parquet"
        part = src.iloc[start:start + chunk]
        if f.exists():
            df = pd.read_parquet(f)
        else:
            log.info("HyperLEDA: positions %d-%d of %d", start, start + len(part), len(src))
            df = _query_chunk(VIZIER_HYPERLEDA, ["PGC", "RAJ2000", "DEJ2000", "logD25"],
                              part["ra"].to_numpy(), part["dec"].to_numpy(), radius_arcsec)
            df.to_parquet(f, index=False)
        if df.empty:
            continue
        row = part.iloc[df["_q"].to_numpy(int) - 1]
        logd = pd.to_numeric(df["logD25"], errors="coerce").to_numpy(float)
        hits.append(pd.DataFrame({
            "match_id": row["match_id"].to_numpy(),
            "host_pgc": df["PGC"].to_numpy(),
            "nucleus_offset_arcsec": _angsep_arcsec(row["ra"].to_numpy(), row["dec"].to_numpy(),
                                                    df["ra_cat"].to_numpy(), df["dec_cat"].to_numpy()),
            "host_d25_arcsec": 6.0 * 10 ** logd,      # logD25 is in units of 0.1 arcmin
        }))
    cols = ["match_id", "host_pgc", "nucleus_offset_arcsec", "host_d25_arcsec"]
    if not hits:
        return pd.DataFrame(columns=cols)
    best = pd.concat(hits).sort_values("nucleus_offset_arcsec").drop_duplicates("match_id")
    log.info("Nuclear sources (within %.1f\" of a HyperLEDA centre): %d", radius_arcsec, len(best))
    return best[cols].reset_index(drop=True)


def _nearest_batched(sources: pd.DataFrame, paths: Paths, name: str, cat_id: str, cols: list[str],
                     radius_arcsec: float, chunk: int = 2000) -> pd.DataFrame:
    """Nearest ``cat_id`` row within ``radius_arcsec`` of each source (batched, cached per chunk)."""
    cache = paths.cache / "crossmatch"
    cache.mkdir(parents=True, exist_ok=True)
    src = sources[["match_id", "ra", "dec"]].reset_index(drop=True)
    hits = []
    for start in range(0, len(src), chunk):
        f = cache / f"{name}_{len(src)}_{start:07d}_{radius_arcsec:.1f}.parquet"
        part = src.iloc[start:start + chunk]
        if f.exists():
            df = pd.read_parquet(f)
        else:
            log.info("%s: positions %d-%d of %d", name, start, start + len(part), len(src))
            df = _query_chunk(cat_id, cols, part["ra"].to_numpy(), part["dec"].to_numpy(), radius_arcsec)
            df.to_parquet(f, index=False)
        if df.empty:
            continue
        row = part.iloc[df["_q"].to_numpy(int) - 1]
        df = df.assign(match_id=row["match_id"].to_numpy(),
                       sep_arcsec=_angsep_arcsec(row["ra"].to_numpy(), row["dec"].to_numpy(),
                                                 df["ra_cat"].to_numpy(), df["dec_cat"].to_numpy()))
        hits.append(df)
    if not hits:
        return pd.DataFrame(columns=["match_id", "sep_arcsec"] + cols)
    return pd.concat(hits).sort_values("sep_arcsec").drop_duplicates("match_id").reset_index(drop=True)


def host_properties(sources: pd.DataFrame, paths: Paths, radius_arcsec: float = 5.0) -> pd.DataFrame:
    """GLADE+ (VII/291) host for each source: luminosity distance (Mpc), stellar mass
    (1e10 Msun) and whether GLADE+ lists it as a quasar (Type 'Q', from SDSS DR16Q)."""
    g = _nearest_batched(sources, paths, "GLADEplus", "VII/291/gladep",
                         ["PGC", "RAJ2000", "DEJ2000", "Type", "dL", "M*", "zcmb"], radius_arcsec)
    return pd.DataFrame({
        "match_id": g["match_id"],
        "glade_pgc": pd.to_numeric(g["PGC"], errors="coerce"),
        "glade_sep_arcsec": g["sep_arcsec"],
        "dist_mpc": pd.to_numeric(g["dL"], errors="coerce"),
        "stellar_mass_1e10": pd.to_numeric(g["M*"], errors="coerce"),
        "glade_quasar": g["Type"].astype(str).str.strip().eq("Q"),
    })


def wise_colours(sources: pd.DataFrame, paths: Paths, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """AllWISE (II/328) W1 - W2 colour. W1 - W2 >= 0.8 (Vega; Stern et al. 2012) marks the
    hot dust of an AGN, the main impostor among nuclear transients."""
    w = _nearest_batched(sources, paths, "AllWISE", "II/328/allwise",
                         ["AllWISE", "RAJ2000", "DEJ2000", "W1mag", "W2mag", "snr1", "snr2"], radius_arcsec)
    w1, w2 = pd.to_numeric(w["W1mag"], errors="coerce"), pd.to_numeric(w["W2mag"], errors="coerce")
    return pd.DataFrame({
        "match_id": w["match_id"],
        "wise_w1_w2": w1 - w2,
        "wise_snr_ok": (pd.to_numeric(w["snr1"], errors="coerce") >= 5)
                       & (pd.to_numeric(w["snr2"], errors="coerce") >= 5),
    })


def enclosing_galaxy(sources: pd.DataFrame, paths: Paths, search_arcmin: float = 15.0) -> pd.DataFrame:
    """Largest HyperLEDA galaxy whose optical disk (radius D25/2) contains each source: one
    batched VizieR query for all positions. Columns: match_id, disk_pgc, disk_name,
    disk_offset_arcsec, disk_radius_arcsec."""
    from .config import VIZIER_HYPERLEDA

    cols = ["match_id", "disk_pgc", "disk_name", "disk_offset_arcsec", "disk_radius_arcsec"]
    src = sources[["match_id", "ra", "dec"]].reset_index(drop=True)
    if src.empty:
        return pd.DataFrame(columns=cols)
    cache = paths.cache / "crossmatch"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"HyperLEDA_disks_{len(src)}_{int(src['match_id'].sum()) % 10**9}_{search_arcmin:.0f}.parquet"
    if f.exists():
        df = pd.read_parquet(f)
    else:
        log.info("HyperLEDA disks: %d positions, %.0f' search", len(src), search_arcmin)
        df = _query_chunk(VIZIER_HYPERLEDA, ["PGC", "RAJ2000", "DEJ2000", "logD25", "ANames"],
                          src["ra"].to_numpy(), src["dec"].to_numpy(), search_arcmin * 60)
        df.to_parquet(f, index=False)
    if df.empty:
        return pd.DataFrame(columns=cols)
    row = src.iloc[df["_q"].to_numpy(int) - 1]
    sep = _angsep_arcsec(row["ra"].to_numpy(), row["dec"].to_numpy(), df["ra_cat"].to_numpy(), df["dec_cat"].to_numpy())
    radius = 3.0 * 10 ** pd.to_numeric(df["logD25"], errors="coerce").to_numpy(float)   # D25/2; logD25 in 0.1'
    names = df["ANames"].astype(str).str.split().str[0].where(df["ANames"].notna(), "PGC " + df["PGC"].astype(str))
    hits = pd.DataFrame({"match_id": row["match_id"].to_numpy(), "disk_pgc": df["PGC"].to_numpy(),
                         "disk_name": names.to_numpy(), "disk_offset_arcsec": sep, "disk_radius_arcsec": radius})
    hits = hits[hits["disk_offset_arcsec"] <= hits["disk_radius_arcsec"]]
    return hits.sort_values("disk_radius_arcsec", ascending=False).drop_duplicates("match_id")[cols].reset_index(drop=True)


def cf4_distances(pgcs, paths: Paths) -> pd.DataFrame:
    """Redshift-independent distances from Cosmicflows-4 (Tully et al. 2023; VizieR
    J/ApJ/944/94), by HyperLEDA PGC number: Cepheids, TRGB, SNe, Tully-Fisher, ...
    One small query per galaxy, cached. Columns: pgc, cf4_dm, cf4_method."""
    from astroquery.vizier import Vizier

    cache = paths.cache / "crossmatch" / "cf4_distances.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["pgc", "cf4_dm", "cf4_method"])
    todo = sorted({int(p) for p in pgcs if pd.notna(p)} - set(have["pgc"].astype(int)))
    methods = ["DMceph", "DMtrgb", "DMsnIa", "DMsbf", "DMsnII", "DMfp", "DMtf", "DMmas"]
    v = Vizier(columns=["PGC", "DM"] + methods, row_limit=5, timeout=300)
    rows = []
    for p in todo:
        r = v.query_constraints(catalog="J/ApJ/944/94/table2", PGC=str(p))
        if len(r) and np.ma.is_masked(r[0]["DM"][0]) is False:
            t = r[0][0]
            used = [m[2:] for m in methods if m in t.colnames and not np.ma.is_masked(t[m])]
            rows.append(dict(pgc=p, cf4_dm=float(t["DM"]), cf4_method="+".join(used) or "CF4"))
        else:
            rows.append(dict(pgc=p, cf4_dm=np.nan, cf4_method=None))      # cached as 'not in CF4'
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_parquet(cache, index=False)
        log.info("Cosmicflows-4: looked up %d galaxies, %d with a distance", len(rows),
                 sum(np.isfinite(r["cf4_dm"]) for r in rows))
    # an initially empty cache makes these object columns; keep them numeric
    return have.assign(pgc=pd.to_numeric(have["pgc"]).astype(int), cf4_dm=pd.to_numeric(have["cf4_dm"], errors="coerce"))


def tns_matches(sources: pd.DataFrame, tns_csv, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """Known transients from the local TNS public-objects file (no network): nearest TNS object
    within ``radius_arcsec`` of each source. Columns: match_id, tns_name, tns_type, tns_sep_arcsec."""
    tns = pd.read_csv(tns_csv, skiprows=1, low_memory=False,
                      usecols=["name_prefix", "name", "ra", "declination", "type"]).dropna(subset=["ra", "declination"])
    cell = 0.01   # deg; > radius, so a 3x3 block of cells holds every possible match
    src = sources[["match_id", "ra", "dec"]].reset_index(drop=True)
    grid: dict = {}
    for i, k in enumerate(zip((src["ra"] / cell).astype(int), (src["dec"] / cell).astype(int))):
        grid.setdefault(k, []).append(i)
    rows = []
    for r in tns.itertuples(index=False):
        kx, ky = int(r.ra / cell), int(r.declination / cell)
        cand = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in grid.get((kx + dx, ky + dy), [])]
        if not cand:
            continue
        sub = src.iloc[cand]
        sep = _angsep_arcsec(r.ra, r.declination, sub["ra"].to_numpy(), sub["dec"].to_numpy())
        for j in np.where(sep <= radius_arcsec)[0]:
            rows.append(dict(match_id=sub["match_id"].iloc[j], tns_name=f"{r.name_prefix} {r.name}",
                             tns_type=r.type if isinstance(r.type, str) else None, tns_sep_arcsec=sep[j]))
    if not rows:
        return pd.DataFrame(columns=["match_id", "tns_name", "tns_type", "tns_sep_arcsec"])
    return pd.DataFrame(rows).sort_values("tns_sep_arcsec").drop_duplicates("match_id").reset_index(drop=True)


def crossmatch(sources: pd.DataFrame, paths: Paths, radius_arcsec: float = 1.0,
               chunk: int = 2000) -> pd.DataFrame:
    """One row per labelled HCV source: match_id, label, catalog, catalog_name, catalog_type, sep_arcsec."""
    cache = paths.cache / "crossmatch"
    cache.mkdir(parents=True, exist_ok=True)
    src = sources[["match_id", "ra", "dec"]].reset_index(drop=True)
    hits = []
    for cat, (cat_id, cols) in CATALOGS.items():
        for start in range(0, len(src), chunk):
            f = cache / f"{cat}_{len(src)}_{start:07d}_{radius_arcsec:.1f}.parquet"
            part = src.iloc[start:start + chunk]
            if f.exists():
                df = pd.read_parquet(f)
            else:
                log.info("%s: positions %d-%d of %d", cat, start, start + len(part), len(src))
                df = _query_chunk(cat_id, cols, part["ra"].to_numpy(), part["dec"].to_numpy(), radius_arcsec)
                df.to_parquet(f, index=False)
            if df.empty:
                continue
            q = df["_q"].to_numpy(int) - 1                      # VizieR's 1-based query index
            row = part.iloc[q]
            name_col = "SN" if cat == "AsiagoSN" else "Name"
            out = pd.DataFrame({
                "match_id": row["match_id"].to_numpy(),
                "catalog": cat,
                "catalog_name": df[name_col].astype(str).str.strip().to_numpy(),
                "catalog_type": df["Type"].astype(str).str.strip().to_numpy(),
                "sep_arcsec": _angsep_arcsec(row["ra"].to_numpy(), row["dec"].to_numpy(),
                                             df["ra_cat"].to_numpy(), df["dec_cat"].to_numpy()),
            })
            out["label"] = out["catalog_type"].map(CLASSIFY[cat])
            hits.append(out)
    if not hits:
        return pd.DataFrame(columns=["match_id", "label", "catalog", "catalog_name", "catalog_type", "sep_arcsec"])
    allhits = pd.concat(hits, ignore_index=True).dropna(subset=["label"])
    allhits["prio"] = allhits["catalog"].map(PRIORITY.index)
    best = allhits.sort_values(["match_id", "prio", "sep_arcsec"]).drop_duplicates("match_id")
    log.info("Real labels: %s", best["label"].value_counts().to_dict())
    return best.drop(columns="prio").reset_index(drop=True)
