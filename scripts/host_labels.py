"""Host galaxy for every HCV source: which galaxy it belongs to, how far away, and where in it.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\host_labels.py

Complements data/classify/hcv_classes.parquet (scripts/classify_hcv.py), which says WHAT a source is
(star, variable star, galaxy, AGN, supernova); this says WHERE it is:

  Milky Way fields / globular clusters  host = Milky Way (no galaxy query)
  Magellanic Clouds                     host = LMC or SMC (nearest centre), fixed distances
  Local Group / nearby galaxies         HyperLEDA (VII/237) galaxy whose D25 ellipse contains the source.
                                        Two VizieR queries per HST pointing (group): galaxies with
                                        D25 > 0.3' within the pointing + 20', and D25 > 30' within 5 deg
                                        (giants like M31 whose centre is far from the pointing).
                                        Distance: Cosmicflows-4 for that PGC, else the median
                                        published (non-redshift) distance in SIMBAD mesDistance.
                                        Sources still without a host: SIMBAD galaxy whose size
                                        ellipse contains them (Local Group dwarfs that HyperLEDA gives
                                        no D25); without a SIMBAD size, within 3' of its centre.
  Deep fields / galaxy clusters         NED cone per source (2"): nearest NED galaxy, its redshift
                                        (Planck18 distances); HyperLEDA as above for big cluster members.

relation:
  nucleus     within NUCLEUS_ARCSEC of the galaxy centre (HyperLEDA 3", NED 0.7")
  disk        inside the D25 ellipse (r_ell <= 1)
  outskirts   1 < r_ell <= 2
  on galaxy   deep field, NED galaxy within 0.7" (the source IS, or sits on, that galaxy)
  near galaxy deep field, NED galaxy 0.7-2"
  Milky Way   Galactic field
  none        no galaxy found
r_ell is the elliptical radius in units of the D25 semi-major axis (HyperLEDA logD25, logR25, PA).

Writes data/classify/hcv_hosts.parquet (+ .csv) and data/classify/hcv_hosts_summary.csv.
VizieR goes to the CfA mirror (VIZIER_SERVER), as CDS was offline in November 2026. Cached under
data/cache/hosts/ (HyperLEDA per group) and data/cache/ned_hosts/ (shared with sparse_funnel.py).
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
VIZIER_SERVER = "vizier.cfa.harvard.edu"
CACHE = REPO / "data" / "cache" / "hosts"
NUCLEUS_ARCSEC = 3.0
NED_ON = 0.7
MC = {"LMC": (80.894, -69.756, 0.0496, 17223), "SMC": (13.187, -72.829, 0.0622, 3085)}   # ra, dec, Mpc, PGC
log = logging.getLogger("hosts")


def _vizier():
    from astroquery.vizier import Vizier, conf, core
    conf.server = VIZIER_SERVER
    core.VizierClass.__init__.__kwdefaults__["vizier_server"] = VIZIER_SERVER
    return Vizier


def leda_group(gid, ra, dec, rmax_arcmin):
    """HyperLEDA galaxies that could contain sources of one pointing (cached)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"leda_group_{gid}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    Vizier = _vizier()
    cols = ["PGC", "_RAJ2000", "_DEJ2000", "OType", "MType", "logD25", "logR25", "PA", "ANames"]
    c = SkyCoord(ra, dec, unit="deg")
    parts = []
    for radius, dmin in ((rmax_arcmin + 20) * u.arcmin, ">0.5"), (5 * u.deg, ">2.48"):    # D25 > 0.3', > 30'
        for k in range(4):
            try:
                r = Vizier(columns=cols, row_limit=-1, column_filters={"logD25": dmin}, timeout=300) \
                    .query_region(c, radius=radius, catalog="VII/237/pgc")
                if len(r):
                    parts.append(r[0].to_pandas())
                break
            except Exception as e:
                log.warning("HyperLEDA group %s: %s (retry %d)", gid, str(e)[:80], k + 1)
                time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"HyperLEDA query failed for group {gid}")
    t = pd.concat(parts, ignore_index=True).drop_duplicates("PGC") if parts else pd.DataFrame(columns=cols)
    t = t.rename(columns={"_RAJ2000": "ra", "_DEJ2000": "dec"})
    t["ANames"] = [(str(x).split() or [None])[0].strip("()") if isinstance(x, str) and x.strip() else None
                   for x in t["ANames"]]
    t.to_parquet(f, index=False)
    return t


def elliptical_radius(ra, dec, g):
    """r / a for points (ra, dec) and galaxy row g (logD25 in log 0.1', logR25 = log a/b, PA from N to E)."""
    a = 0.5 * 0.1 * 10 ** g["logD25"] * 60                 # semi-major axis, arcsec
    q = 10 ** (-np.nan_to_num(g["logR25"]))                # b / a
    pa = np.radians(np.nan_to_num(g["PA"]))
    dx = (ra - g["ra"]) * np.cos(np.radians(g["dec"])) * 3600   # east
    dy = (dec - g["dec"]) * 3600                                # north
    major = dx * np.sin(pa) + dy * np.cos(pa)
    minor = -dx * np.cos(pa) + dy * np.sin(pa)
    return np.hypot(major, minor / q) / a, np.hypot(dx, dy), a


def assign_leda(src, leda):
    """Per source: the galaxy with the smallest elliptical radius (<= 2), else none."""
    best = pd.DataFrame({"match_id": src.match_id.values, "r_ell": np.inf})
    out = {k: np.full(len(src), np.nan, dtype=object) for k in ("host_pgc", "host_name", "host_type")}
    off, semi = np.full(len(src), np.nan), np.full(len(src), np.nan)
    ra, dec = src.ra.to_numpy(), src.dec.to_numpy()
    for _, g in leda.iterrows():
        if not np.isfinite(g["logD25"]):
            continue
        rr, oo, a = elliptical_radius(ra, dec, g)
        better = (rr < best.r_ell.to_numpy()) & (rr <= 2)
        if better.any():
            best.loc[better, "r_ell"] = rr[better]
            off[better], semi[better] = oo[better], a
            out["host_pgc"][better] = int(g["PGC"])
            out["host_name"][better] = g["ANames"] if isinstance(g["ANames"], str) and g["ANames"] else f"PGC{int(g['PGC'])}"
            out["host_type"][better] = f"{g['OType']} {g['MType']}".strip()
    res = pd.DataFrame({"match_id": src.match_id.values, **out, "offset_arcsec": off, "host_semimajor_arcsec": semi,
                        "r_ell": best.r_ell.where(np.isfinite(best.r_ell)).to_numpy()})
    return res


SIMBAD_TAP = "https://simbad.harvard.edu/simbad/sim-tap"    # CfA mirror; CDS was offline in November 2026
GALAXY_OTYPES = ("G", "GiG", "GiC", "GiP", "BiC", "IG", "PaG", "SBG", "SyG", "Sy1", "Sy2", "LIN", "AGN", "EmG",
                 "HII", "LSB", "bCG", "rG", "H2G", "GrG", "CGG")
DWARF_NOSIZE_ARCMIN = 3.0   # a galaxy without a SIMBAD size counts as host within this radius of its centre


def _tap():
    import pyvo
    return pyvo.dal.TAPService(SIMBAD_TAP)


def simbad_galaxies(gid, ra, dec, radius_arcmin):
    """SIMBAD galaxies (with sizes when known) within radius of a pointing centre (cached per group)."""
    f = CACHE / f"simbad_gal_group_{gid}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    types = ", ".join(f"'{t}'" for t in GALAXY_OTYPES)
    q = f"""SELECT b.oid, b.main_id, b.otype, b.ra, b.dec, b.galdim_majaxis, b.galdim_minaxis, b.galdim_angle
            FROM basic b WHERE b.otype IN ({types}) AND (b.galdim_majaxis > 0.3 OR b.main_id LIKE 'NAME %')
            AND CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra}, {dec}, {radius_arcmin / 60})) = 1"""
    for k in range(4):
        try:
            t = _tap().search(q).to_table().to_pandas()
            break
        except Exception as e:
            log.warning("SIMBAD galaxies group %s: %s (retry %d)", gid, str(e)[:80], k + 1)
            time.sleep(5 * (k + 1))
    else:
        raise RuntimeError(f"SIMBAD galaxy query failed for group {gid}")
    t["main_id"] = t["main_id"].astype(str).str.replace(r"\s+", " ", regex=True).str.replace("NAME ", "", regex=False)
    t.to_parquet(f, index=False)
    return t


def assign_simbad(src, gal):
    """Like assign_leda, with SIMBAD sizes (galdim major/minor axis diameters in arcmin, PA)."""
    res = pd.DataFrame({"match_id": src.match_id.values, "host_name": None, "host_oid": np.nan,
                        "offset_arcsec": np.nan, "host_semimajor_arcsec": np.nan, "r_ell": np.nan, "size_known": False})
    best = np.full(len(src), np.inf)
    ra, dec = src.ra.to_numpy(), src.dec.to_numpy()
    for _, g in gal.iterrows():
        dx = (ra - g["ra"]) * np.cos(np.radians(g["dec"])) * 3600
        dy = (dec - g["dec"]) * 3600
        off = np.hypot(dx, dy)
        if pd.notna(g["galdim_majaxis"]) and g["galdim_majaxis"] > 0:
            a = 0.5 * g["galdim_majaxis"] * 60
            q = (g["galdim_minaxis"] / g["galdim_majaxis"]) if pd.notna(g["galdim_minaxis"]) and g["galdim_minaxis"] > 0 else 1.0
            pa = np.radians(g["galdim_angle"]) if pd.notna(g["galdim_angle"]) else 0.0
            major, minor = dx * np.sin(pa) + dy * np.cos(pa), -dx * np.cos(pa) + dy * np.sin(pa)
            rr, known = np.hypot(major, minor / q) / a, True
        else:
            a, rr, known = DWARF_NOSIZE_ARCMIN * 60, off / (DWARF_NOSIZE_ARCMIN * 60), False
        better = (rr < best) & (rr <= (2 if known else 1))
        if better.any():
            best[better] = rr[better]
            res.loc[better, ["host_name", "host_oid", "host_semimajor_arcsec", "size_known"]] = [g["main_id"], g["oid"], a, known]
            res.loc[better, "offset_arcsec"] = off[better]
            res.loc[better, "r_ell"] = rr[better] if known else np.nan
    return res


def simbad_distances(centres):
    """Median published distance (Mpc) per host from SIMBAD mesDistance; redshift-based values skipped.
    centres: DataFrame key, ra, dec (host centre). Nearest SIMBAD galaxy within 30" of each centre."""
    f = CACHE / "simbad_distances.parquet"
    have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["key", "simbad_host", "dist_mpc", "n_dist", "methods"])
    todo = centres[~centres.key.astype(str).isin(have.key.astype(str))]
    rows = []
    types = ", ".join(f"'{t}'" for t in GALAXY_OTYPES)
    for r in todo.itertuples():
        q = f"""SELECT b.main_id, b.ra, b.dec, d.dist, d.unit, d.method FROM basic b
                LEFT JOIN mesDistance d ON d.oidref = b.oid
                WHERE b.otype IN ({types}) AND CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {r.ra}, {r.dec}, {30 / 3600})) = 1"""
        try:
            t = _tap().search(q).to_table().to_pandas()
        except Exception as e:
            log.warning("SIMBAD distance %s: %s", r.key, str(e)[:80])
            continue
        if t.empty:
            rows.append(dict(key=str(r.key), simbad_host=None, dist_mpc=np.nan, n_dist=0, methods=""))
            continue
        t["sep"] = np.hypot((t.ra - r.ra) * np.cos(np.radians(r.dec)), t.dec - r.dec)
        t = t[t.main_id == t.sort_values("sep").main_id.iloc[0]]
        unit = t["unit"].astype(str).str.strip()
        mpc = pd.to_numeric(t["dist"], errors="coerce") * np.where(unit.eq("kpc"), 1e-3, np.where(unit.eq("pc"), 1e-6, 1.0))
        meth = t["method"].astype(str).str.strip()
        good = mpc.notna() & ~meth.str.lower().eq("redshift")
        rows.append(dict(key=str(r.key), simbad_host=str(t.main_id.iloc[0]).replace("NAME ", ""),
                         dist_mpc=float(np.median(mpc[good])) if good.any() else np.nan, n_dist=int(good.sum()),
                         methods=",".join(sorted(set(meth[good]) - {""}))))
        time.sleep(0.2)
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_parquet(f, index=False)
    return have


def main():
    from astropy.cosmology import Planck18
    from hcv_tde.config import Paths
    from hcv_tde.crossmatch import cf4_distances
    from sparse_funnel import ned_hosts

    hc = pd.read_parquet(REPO / "data" / "classify" / "hcv_classes.parquet")
    src = hc[["match_id", "ra", "dec", "group_id", "field_type", "target", "hcv_class", "subclass"]].copy()
    grp = src.groupby("group_id").agg(ra=("ra", "median"), dec=("dec", "median"), field=("field_type", "first"))
    sep = np.hypot((src.ra - src.group_id.map(grp.ra)) * np.cos(np.radians(src.dec)), src.dec - src.group_id.map(grp.dec)) * 60
    grp["rmax_arcmin"] = sep.groupby(src.group_id).max()

    parts = []
    galaxy_fields = {"Local Group galaxy", "Nearby galaxy", "Deep field / galaxy cluster", "unknown"}
    todo = grp[grp.field.isin(galaxy_fields)]
    log.info("HyperLEDA: %d pointings", len(todo))
    for i, (gid, g) in enumerate(todo.iterrows()):
        leda = leda_group(gid, g.ra, g.dec, g.rmax_arcmin)
        parts.append(assign_leda(src[src.group_id == gid], leda))
        if i % 20 == 0:
            log.info("  %d / %d pointings", i + 1, len(todo))
    hosts = src.merge(pd.concat(parts, ignore_index=True), on="match_id", how="left")
    # Local Group / nearby fields: SIMBAD galaxies (dwarfs HyperLEDA gives no D25) for sources still without a host
    sim_parts = []
    for gid, g in grp[grp.field.isin(["Local Group galaxy", "Nearby galaxy"])].iterrows():
        sub = hosts[(hosts.group_id == gid) & hosts.host_pgc.isna()]
        if sub.empty:
            continue
        gal = simbad_galaxies(gid, g.ra, g.dec, g.rmax_arcmin + 30)
        if len(gal):
            sim_parts.append(assign_simbad(sub, gal))
    sim = pd.concat(sim_parts, ignore_index=True) if sim_parts else pd.DataFrame(columns=["match_id"])
    sim = sim[sim.host_name.notna()].set_index("match_id")
    log.info("SIMBAD dwarf hosts: %d sources", len(sim))
    hosts["host_source"] = np.where(hosts.host_pgc.notna(), "HyperLEDA", None)
    hosts["size_known"] = hosts.host_pgc.notna()
    hosts["host_oid"] = np.nan
    m = hosts.match_id.isin(sim.index)
    for c in ("host_name", "offset_arcsec", "host_semimajor_arcsec", "r_ell", "size_known", "host_oid"):
        hosts.loc[m, c] = hosts.loc[m, "match_id"].map(sim[c]).to_numpy()
    hosts["host_source"] = hosts["host_source"].astype(object)
    hosts.loc[m, "host_source"] = "SIMBAD"
    hosts.loc[m, "host_type"] = "G"
    for c in ("host_z", "host_dist_mpc"):
        hosts[c] = np.nan
    hosts["dist_source"] = pd.Series(None, index=hosts.index, dtype=object)

    # Magellanic Clouds and Milky Way fields
    mcf = hosts.field_type.eq("Magellanic Clouds")
    for name, (ra0, dec0, dmpc, pgc) in MC.items():
        d = np.hypot((hosts.ra - ra0) * np.cos(np.radians(dec0)), hosts.dec - dec0)
        hosts[f"_d{name}"] = d
    is_lmc = hosts["_dLMC"] <= hosts["_dSMC"]
    for name, sel in (("LMC", mcf & is_lmc), ("SMC", mcf & ~is_lmc)):
        ra0, dec0, dmpc, pgc = MC[name]
        hosts.loc[sel, ["host_name", "host_pgc", "host_source", "host_type"]] = [name, pgc, "field (Magellanic Clouds)", "G Irr"]
        hosts.loc[sel, "offset_arcsec"] = hosts.loc[sel, f"_d{name}"] * 3600
        hosts.loc[sel, "host_dist_mpc"] = dmpc
        hosts.loc[sel, "dist_source"] = "fixed (LMC 49.6 kpc, SMC 62.2 kpc)"
    hosts = hosts.drop(columns=["_dLMC", "_dSMC"])
    mw = hosts.field_type.isin(["Milky Way field / cluster", "Milky Way globular cluster"])
    hosts.loc[mw, "host_name"] = "Milky Way"
    hosts.loc[mw, "host_source"] = "field (" + hosts.loc[mw, "field_type"] + ")"

    # deep fields: NED, per source
    deep = hosts.field_type.eq("Deep field / galaxy cluster")
    log.info("NED: %d deep-field sources", int(deep.sum()))
    ned = ned_hosts(hosts[deep], REPO / "data" / "cache" / "ned_hosts")
    hosts = hosts.merge(ned, on="match_id", how="left")
    use_ned = deep & hosts.ned_galaxy_sep_arcsec.le(2.0) & ~(hosts.r_ell <= 1)
    hosts.loc[use_ned, "host_name"] = hosts.loc[use_ned, "ned_galaxy"]
    hosts.loc[use_ned, "host_source"] = "NED"
    hosts.loc[use_ned, "host_type"] = "G"
    hosts.loc[use_ned, "host_pgc"] = np.nan
    hosts.loc[use_ned, "offset_arcsec"] = hosts.loc[use_ned, "ned_galaxy_sep_arcsec"]
    hosts.loc[use_ned, "r_ell"] = np.nan
    zok = use_ned & (hosts.ned_z > 0.002)
    hosts.loc[zok, "host_z"] = hosts.loc[zok, "ned_z"]
    hosts.loc[zok, "host_dist_mpc"] = Planck18.luminosity_distance(hosts.loc[zok, "ned_z"].to_numpy()).value
    hosts.loc[zok, "dist_source"] = "NED z (flag " + hosts.loc[zok, "ned_z_flag"].fillna("").astype(str) + ")"

    # Cosmicflows-4 distances for HyperLEDA hosts
    leda_host = hosts.host_source.eq("HyperLEDA")
    pgcs = hosts.loc[leda_host, "host_pgc"].dropna().astype(int).unique()
    log.info("Cosmicflows-4: %d host galaxies", len(pgcs))
    _vizier()
    cf = cf4_distances(pgcs, Paths(REPO / "data")).set_index("pgc")
    dm = hosts.loc[leda_host, "host_pgc"].map(cf["cf4_dm"])
    ok = dm.notna()
    idx = dm.index[ok]
    hosts.loc[idx, "host_dist_mpc"] = 10 ** ((dm[ok] - 25) / 5)
    hosts.loc[idx, "dist_source"] = "Cosmicflows-4 (" + hosts.loc[idx, "host_pgc"].map(cf["cf4_method"]).astype(str) + ")"

    # SIMBAD published distances for hosts still without one (HyperLEDA hosts not in Cosmicflows-4, SIMBAD dwarfs)
    need = hosts.host_source.isin(["HyperLEDA", "SIMBAD"]) & hosts.host_dist_mpc.isna() & hosts.host_name.notna()
    if need.any():
        lead = pd.concat([pd.read_parquet(f) for f in CACHE.glob("leda_group_*.parquet")], ignore_index=True)
        lead = lead.drop_duplicates("PGC").set_index("PGC")
        simg = pd.concat([pd.read_parquet(f) for f in CACHE.glob("simbad_gal_group_*.parquet")], ignore_index=True)
        simg = simg.drop_duplicates("main_id").set_index("main_id")
        sub = hosts[need]
        key = np.where(sub.host_source.eq("HyperLEDA"), "PGC" + sub.host_pgc.astype("Int64").astype(str), "SIMBAD " + sub.host_name.astype(str))
        cra = np.where(sub.host_source.eq("HyperLEDA"), sub.host_pgc.map(lead["ra"]), sub.host_name.map(simg["ra"]))
        cde = np.where(sub.host_source.eq("HyperLEDA"), sub.host_pgc.map(lead["dec"]), sub.host_name.map(simg["dec"]))
        centres = pd.DataFrame({"key": key, "ra": cra.astype(float), "dec": cde.astype(float)}).drop_duplicates("key")
        log.info("SIMBAD distances: %d host galaxies", len(centres))
        sd = simbad_distances(centres).set_index("key")
        d = pd.Series(key, index=sub.index).map(sd["dist_mpc"])
        ok = d.notna()
        hosts.loc[d.index[ok], "host_dist_mpc"] = d[ok]
        hosts.loc[d.index[ok], "dist_source"] = "SIMBAD median (" + pd.Series(key, index=sub.index)[ok].map(sd["methods"]).astype(str) + ")"

    # physical offset and relation
    kpc_per_arcsec = np.where(hosts.host_z.notna(),
                              Planck18.kpc_proper_per_arcmin(hosts.host_z.fillna(0.01).to_numpy()).value / 60,
                              hosts.host_dist_mpc * 4.8481e-3)
    hosts["offset_kpc"] = hosts.offset_arcsec * kpc_per_arcsec
    rel = np.full(len(hosts), "none", dtype=object)
    rel[mw.to_numpy()] = "Milky Way"
    rel[(mcf & hosts.host_name.notna()).to_numpy()] = "disk"
    lh = leda_host.to_numpy()
    rel[lh & (hosts.r_ell <= 2).to_numpy()] = "outskirts"
    rel[lh & (hosts.r_ell <= 1).to_numpy()] = "disk"
    rel[lh & (hosts.offset_arcsec <= NUCLEUS_ARCSEC).to_numpy()] = "nucleus"
    sh = hosts.host_source.eq("SIMBAD").to_numpy()
    rel[sh & (hosts.r_ell <= 2).to_numpy()] = "outskirts"
    rel[sh & (hosts.r_ell <= 1).to_numpy()] = "disk"
    rel[sh & ~hosts.size_known.fillna(False).astype(bool).to_numpy()] = "in dwarf (size unknown)"
    rel[use_ned.to_numpy()] = "near galaxy"
    rel[(use_ned & hosts.offset_arcsec.le(NED_ON)).to_numpy()] = "on galaxy"
    hosts["relation"] = rel

    keep = ["match_id", "ra", "dec", "group_id", "field_type", "target", "hcv_class", "subclass", "host_name", "host_pgc",
            "host_source", "host_type", "size_known", "relation", "offset_arcsec", "offset_kpc", "r_ell", "host_semimajor_arcsec",
            "host_z", "host_dist_mpc", "dist_source", "ned_galaxy", "ned_galaxy_sep_arcsec", "ned_z", "ned_z_flag",
            "ned_qso", "ned_sn"]
    hosts = hosts[[c for c in keep if c in hosts]]
    out = REPO / "data" / "classify"
    hosts.to_parquet(out / "hcv_hosts.parquet", index=False)
    hosts.to_csv(out / "hcv_hosts.csv", index=False)
    summary = hosts.groupby(["field_type", "relation"]).size().unstack(fill_value=0)
    summary.to_csv(out / "hcv_hosts_summary.csv")
    print(summary.to_string())
    return hosts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
