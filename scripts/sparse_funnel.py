"""Run the funnel's evidence checks (5-8) on the sparse-flare candidates.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\sparse_funnel.py

The funnel (pipeline.stage_funnel) only gathers host and catalogue evidence for sources that pass its
light-curve checks 1-4, which need well-sampled light curves. Here the gate is the sparse model instead:
every source in data/sparse/sparse_flare_candidates.csv (lnB_flare_vs_null > 3.29) gets
  - HST morphology (HSC concentration index, MAST)            -> extended = possible galaxy nucleus
  - HyperLEDA galaxy centre within 3" and enclosing disk       -> nuclear / in a galaxy disk
  - crowding (Magellanic Clouds, |b| < 10 deg, > 5 HCV variables within 30")
  - Milliquas (via real_labels.csv), GLADE+ quasar flag, AllWISE W1-W2 -> known AGN
  - TNS (local dump), VSX / Asiago (real_labels.csv)          -> known transient or variable
  - distance: GLADE+, else Cosmicflows-4 for the host galaxy    -> flare absolute magnitude
and then funnel.verdicts() with checks 1-4 marked as passed (the sparse evidence replaces them).
Outputs data/sparse/sparse_funnel_verdicts.parquet and .csv (one row per candidate, with the evidence) and
data/sparse/sparse_funnel_summary.csv. Existing funnel outputs in data/ are not touched; crossmatch
queries are cached under data/cache/ like the funnel's.

n_quiet_min: the fewest non-flare points in any filter that carries a flare point. The host level in a
filter is pinned by its quiet points, so a source with many is close to the 'known baseline' row of the
real-data validation (SPARSE_TDE.md), and one with 0 is in the 'free baseline' row.

Deep fields: HyperLEDA has no z ~ 1 galaxies and their HST CI is below the star/nucleus threshold, so a NED
galaxy within 0.7" (NED_NUCLEAR) also counts as nuclear, a NED QSO within 1" as AGN evidence, and the NED
redshift gives the distance when GLADE+ and Cosmicflows-4 have none (column nucleus_source / dist_source).
Host table: when data/classify/hcv_hosts.parquet exists (scripts/host_labels.py), its 'nucleus' / 'on galaxy'
relation and host distance fill whatever the lookups above did not find; host_relation is carried through.
Known objects: a SIMBAD supernova, variable star or AGN, or a NED supernova or QSO, within 1" (KNOWN_RADIUS)
is the same object (checks 6-7). SIMBAD goes to the CfA mirror (SIMBAD_SERVER) while CDS is offline.

Network: catalogs.mast.stsci.edu (HSC), ned.ipac.caltech.edu, SIMBAD and VizieR. CDS was offline in November 2026; VIZIER_SERVER below
points astroquery at the CfA mirror (set to "vizier.cds.unistra.fr" when CDS is back).
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
VIZIER_SERVER = "vizier.cfa.harvard.edu"
FLARE_THR = 3.29
log = logging.getLogger("sparse_funnel")


def quiet_points(lc: pd.DataFrame) -> pd.DataFrame:
    """Per source: flare filters, and the fewest quiet (non-bright) points in any of them."""
    rows = []
    for mid, d in lc.groupby("match_id"):
        nq, ff = [], []
        for f, g in d.groupby("filter"):
            dm = np.median(g.mag) - g.mag
            bright = (dm > 0.1) & (dm > 3 * np.hypot(g.mag_err, 0.02))
            if bright.any():
                ff.append(f)
                nq.append(int((~bright).sum()))
        rows.append(dict(match_id=mid, flare_filters=",".join(ff), n_quiet_min=min(nq) if nq else np.nan))
    return pd.DataFrame(rows)

NED_RADIUS = 2.0        # arcsec searched
NED_NUCLEAR = 0.7       # arcsec: closer than this to a NED galaxy counts as nuclear (HyperLEDA misses z ~ 1 galaxies)
NED_QSO_RADIUS = 1.0    # arcsec: a NED QSO this close counts as AGN evidence
NED_GALAXY_TYPES = {"G", "GPair", "GTrpl", "GGroup"}
KNOWN_RADIUS = 1.0      # arcsec: a SIMBAD/NED supernova, variable star or AGN this close is the same object
SIMBAD_SERVER = "simbad.harvard.edu"    # CfA mirror (CDS offline Nov 2026); "simbad.cds.unistra.fr" when back
SIMBAD_SN = {"SN*", "SN?"}
SIMBAD_AGN = {"QSO", "AGN", "Sy1", "Sy2", "SyG", "Bla", "BLL", "QSO_Candidate", "AGN_Candidate", "Q?", "LIN"}
SIMBAD_STAR_VAR = {"Ce*", "cC*", "dS*", "RR*", "LP*", "Mi*", "V*", "Pu*", "EB*", "Ir*", "Er*", "Ro*", "CV*", "No*",
                   "C*", "s*r", "RG*", "AB*", "WR*", "Be*", "LP?", "Mi?", "RR?", "Ce?", "V*?", "*"}


def ned_hosts(table, cache_dir):
    """Nearest NED galaxy (and any NED QSO) within NED_RADIUS of each source; one cached cone per source."""
    import time
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.ipac.ned import Ned
    cache_dir.mkdir(parents=True, exist_ok=True)
    empty = pd.DataFrame(columns=["Object Name", "Type", "Redshift", "Redshift Flag", "Separation"])
    rows = []
    for r in table[["match_id", "ra", "dec"]].itertuples():
        f = cache_dir / f"{r.match_id}.parquet"
        if f.exists():
            t = pd.read_parquet(f)
        else:
            t = None
            for k in range(3):
                try:
                    t = Ned.query_region(SkyCoord(r.ra, r.dec, unit="deg"), radius=NED_RADIUS * u.arcsec).to_pandas()
                    break
                except Exception as e:             # NED raises when the cone is empty
                    if "No object found" in str(e) or "not found" in str(e).lower():
                        t = empty
                        break
                    log.warning("NED %s: %s (retry %d)", r.match_id, str(e)[:80], k + 1)
                    time.sleep(3 * (k + 1))
            if t is None:
                rows.append(dict(match_id=r.match_id))           # not cached: retried next run
                continue
            keep = [c for c in empty.columns if c in t.columns]
            t = t[keep].astype(str) if len(t) else empty
            t.to_parquet(f, index=False)
            time.sleep(0.2)
        t = t.assign(sep_arcsec=pd.to_numeric(t["Separation"], errors="coerce") * 60,   # NED gives arcmin
                     typ=t["Type"].astype(str).str.strip())
        gal = t[t.typ.isin(NED_GALAXY_TYPES)].sort_values("sep_arcsec")
        qso = t[t.typ.eq("QSO") & (t.sep_arcsec <= NED_QSO_RADIUS)]
        sn = t[t.typ.eq("SN") & (t.sep_arcsec <= KNOWN_RADIUS)].sort_values("sep_arcsec")
        g = gal.iloc[0] if len(gal) else None
        rows.append(dict(
            match_id=r.match_id,
            ned_galaxy=None if g is None else str(g["Object Name"]),
            ned_galaxy_sep_arcsec=np.nan if g is None else float(g["sep_arcsec"]),
            ned_z=np.nan if g is None else float(pd.to_numeric(g["Redshift"], errors="coerce")),
            ned_z_flag=None if g is None else str(g.get("Redshift Flag", "")),
            ned_qso=bool(len(qso)),
            ned_sn=str(sn["Object Name"].iloc[0]) if len(sn) else None))
    return pd.DataFrame(rows)


def simbad_known(table, cache_dir):
    """Nearest SIMBAD object within KNOWN_RADIUS of each source (main id, object type, separation); cached."""
    import time
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.simbad import Simbad, conf as simbad_conf
    simbad_conf.server = SIMBAD_SERVER
    sim = Simbad()
    sim.add_votable_fields("otype")
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in table[["match_id", "ra", "dec"]].itertuples():
        f = cache_dir / f"{r.match_id}.parquet"
        if f.exists():
            t = pd.read_parquet(f)
        else:
            t = None
            for k in range(3):
                try:
                    res = sim.query_region(SkyCoord(r.ra, r.dec, unit="deg"), radius=KNOWN_RADIUS * u.arcsec)
                    t = (res.to_pandas() if res is not None and len(res) else pd.DataFrame(columns=["main_id", "ra", "dec", "otype"]))
                    t = t[[c for c in ("main_id", "ra", "dec", "otype") if c in t]].astype({"main_id": str, "otype": str})
                    break
                except Exception as e:
                    log.warning("SIMBAD %s: %s (retry %d)", r.match_id, str(e)[:80], k + 1)
                    time.sleep(3 * (k + 1))
            if t is None:
                rows.append(dict(match_id=r.match_id))
                continue
            t.to_parquet(f, index=False)
            time.sleep(0.2)
        if len(t):
            sep = SkyCoord(r.ra, r.dec, unit="deg").separation(
                SkyCoord(t["ra"].astype(float).to_numpy(), t["dec"].astype(float).to_numpy(), unit="deg")).arcsec
            i = int(np.argmin(sep))
            rows.append(dict(match_id=r.match_id, simbad_id=t["main_id"].iloc[i], simbad_type=t["otype"].iloc[i].strip(),
                             simbad_sep_arcsec=float(sep[i])))
        else:
            rows.append(dict(match_id=r.match_id))
    out = pd.DataFrame(rows)
    for c in ("simbad_id", "simbad_type", "simbad_sep_arcsec"):
        if c not in out:
            out[c] = np.nan
    return out


def batched(fn, table, paths, n=40, retries=4, **kw):
    """Run a crossmatch helper on ``n``-source batches, retrying a batch the mirror truncates.
    Each batch is cached separately by hcv_tde.crossmatch (cache names include the batch size)."""
    import time
    from astroquery.exceptions import TableParseError
    parts = []
    for i in range(0, len(table), n):
        for k in range(retries):
            try:
                parts.append(fn(table.iloc[i:i + n], paths, **kw))
                break
            except (TableParseError, OSError) as e:
                log.warning("%s batch %d failed (%s); retry %d", fn.__name__, i // n, type(e).__name__, k + 1)
                time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"{fn.__name__}: batch {i // n} failed {retries} times")
    parts = [x for x in parts if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else fn(table.iloc[:0], paths, **kw)


def main():
    # VizierClass binds conf.server as a keyword default at import time, so setting conf afterwards does not
    # reach the Vizier() calls inside hcv_tde.crossmatch; patch the default instead (this process only).
    from astroquery.vizier import conf as vizier_conf, core as vizier_core
    vizier_conf.server = VIZIER_SERVER
    vizier_core.VizierClass.__init__.__kwdefaults__["vizier_server"] = VIZIER_SERVER

    from hcv_tde import data
    from hcv_tde.config import Config, Paths
    from hcv_tde.crossmatch import cf4_distances, enclosing_galaxy, find_nuclear, host_properties, tns_matches, wise_colours
    from hcv_tde.funnel import FunnelConfig, abs_mag, flare_magnitude, verdicts
    from hcv_tde.pipeline import crowding, load_lightcurves

    out = REPO / "data" / "sparse"
    cfg = Config(paths=Paths(REPO / "data"))
    fcfg = FunnelConfig(max_mag_err=cfg.prefilter.max_mag_err)
    settings = json.loads((REPO / "data" / "funnel_settings.json").read_text())
    ci_thr = float(settings["ci_threshold"])                      # same star/nucleus calibration as the funnel

    cand = pd.read_csv(out / "sparse_flare_candidates.csv")
    cand = cand[cand.lnB_flare_vs_null > FLARE_THR]
    sparse_cols = ["match_id", "ra", "dec", "n_points", "span", "n_filters", "lnB_flare_vs_null", "lnB_TDE_vs_rest",
                   "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN", "P_Stochastic", "TDE_t0_map", "TDE_peak_mag_map"]
    table = cand[sparse_cols].copy()
    log.info("%d sparse-flare candidates", len(table))

    lc_df = pd.read_parquet(cfg.paths.lightcurves)
    lc_df = lc_df[lc_df.match_id.isin(table.match_id)]
    table = table.merge(quiet_points(lc_df[lc_df.mag_err <= fcfg.max_mag_err]), on="match_id", how="left")

    # checks 1-4 replaced by the sparse flare evidence
    table["n_good"] = table["n_points"].astype(int)
    for c, v in dict(amplitude=99.0, amplitude_sig=99.0, ls_power=0.0, unimodal_r2=1.0, reversals=0,
                     decline_frac=1.0, max_rate=0.0).items():
        table[c] = v

    # 5. nuclear: HyperLEDA centre within 3", or extended in HST
    nuc = batched(find_nuclear, table, cfg.paths, n=200, radius_arcsec=fcfg.nucleus_radius_arcsec)
    table = table.merge(nuc, on="match_id", how="left")
    for c in ("host_pgc", "nucleus_offset_arcsec", "host_d25_arcsec"):
        if c not in table:
            table[c] = np.nan
    morph = data.download_morphology(cfg.paths, table.match_id).drop_duplicates("match_id")
    table = table.merge(morph, on="match_id", how="left")
    table = table.merge(crowding(table, pd.read_parquet(cfg.paths.catalog), fcfg), on="match_id", how="left")

    # deep fields: HyperLEDA has no z ~ 1 galaxies, so a NED galaxy within NED_NUCLEAR also counts as nuclear.
    # Crowded sources (Milky Way plane, Magellanic Clouds, dense fields) are skipped: background galaxies
    # there are rare and the funnel cannot judge them anyway.
    ned = ned_hosts(table[~table["crowded"].fillna(False).astype(bool)], cfg.paths.cache / "ned_hosts")
    table = table.merge(ned, on="match_id", how="left")
    use_ned = (table["ned_galaxy_sep_arcsec"] <= NED_NUCLEAR) & table["nucleus_offset_arcsec"].isna()
    table.loc[use_ned, "nucleus_offset_arcsec"] = table.loc[use_ned, "ned_galaxy_sep_arcsec"]
    table["nucleus_source"] = np.where(use_ned, "NED " + table["ned_galaxy"].astype(str),
                                       np.where(table["host_pgc"].notna(), "HyperLEDA", None))
    log.info("nuclear: %d via HyperLEDA, %d via NED galaxy within %.1f\"", int(table["host_pgc"].notna().sum()),
             int(use_ned.sum()), NED_NUCLEAR)

    # host table (scripts/host_labels.py), when present: fills nucleus offsets and host distances the lookups
    # above did not find (e.g. SIMBAD-only dwarf hosts, Cosmicflows-4 / SIMBAD distances for HyperLEDA hosts)
    hosts_path = REPO / "data" / "classify" / "hcv_hosts.parquet"
    use_hosts = pd.Series(False, index=table.index)
    if hosts_path.exists():
        hh = pd.read_parquet(hosts_path).set_index("match_id")
        rel = table.match_id.map(hh["relation"])
        use_hosts = rel.isin(["nucleus", "on galaxy"]) & table["nucleus_offset_arcsec"].isna()
        table.loc[use_hosts, "nucleus_offset_arcsec"] = table.loc[use_hosts, "match_id"].map(hh["offset_arcsec"])
        table.loc[use_hosts, "nucleus_source"] = "host table " + table.loc[use_hosts, "match_id"].map(hh["host_name"]).astype(str)
        table["host_relation"] = rel
        table["host_table_dist_mpc"] = table.match_id.map(hh["host_dist_mpc"])
        table["host_table_z"] = table.match_id.map(hh["host_z"])
        table["host_table_dist_source"] = table.match_id.map(hh["dist_source"])
        log.info("host table: %d extra nuclear matches", int(use_hosts.sum()))
    # one 15' cone per source returns many rows; the CfA mirror truncates very large responses, so batch it
    disks = batched(enclosing_galaxy, table, cfg.paths, n=40)
    table = table.merge(disks, on="match_id", how="left")

    # 6-7. known AGN / known class
    lab_path = REPO / "data" / "real_labels.csv"
    labels = pd.read_csv(lab_path)[["match_id", "label", "catalog", "catalog_name"]].drop_duplicates("match_id")
    table = table.merge(labels, on="match_id", how="left")
    table = table.merge(batched(host_properties, table, cfg.paths), on="match_id", how="left") \
                 .merge(batched(wise_colours, table, cfg.paths), on="match_id", how="left")
    tns_csv = cfg.transfer.ztf_root if Path(cfg.transfer.ztf_root).is_absolute() else REPO / cfg.transfer.ztf_root
    table = table.merge(tns_matches(table, tns_csv / "tns_public_objects.csv"), on="match_id", how="left")
    milli = table["label"].eq("AGN")
    gq = table["glade_quasar"].fillna(False).astype(bool)
    wcol = (table["wise_w1_w2"] >= fcfg.wise_agn_colour) & table["wise_snr_ok"].fillna(False).astype(bool)
    uncrowded = table[~table["crowded"].fillna(False).astype(bool)]
    table = table.merge(simbad_known(uncrowded, cfg.paths.cache / "simbad_known"), on="match_id", how="left")
    st = table["simbad_type"].astype("object")
    nedq = table["ned_qso"].fillna(False).astype(bool)
    simq = st.isin(SIMBAD_AGN)
    table["known_agn"] = milli | gq | wcol | nedq | simq
    table["agn_evidence"] = [", ".join(k for k, v in (("Milliquas", a), ("GLADE+ quasar", b), ("WISE W1-W2", c),
                                                      ("NED QSO", d), ("SIMBAD " + str(t_), e)) if v)
                             for a, b, c, d, e, t_ in zip(milli, gq, wcol, nedq, simq, st)]
    tns_type = table["tns_type"].astype("object")
    tns_cls = tns_type.where(tns_type.notna() & ~tns_type.astype(str).str.upper().str.startswith("TDE"))
    known = tns_cls.where(tns_cls.isna(), tns_cls.astype(str) + " (TNS " + table["tns_name"].astype(str) + ")")
    other = table["label"].where(table["label"].notna() & ~milli)
    other = other.where(other.isna(), other.astype(str) + " (" + table["catalog"].astype(str) + ")")
    # SIMBAD / NED: a catalogued supernova or variable star within KNOWN_RADIUS is the same object
    sid = table["simbad_id"].astype(str)
    sim_sn = st.isin(SIMBAD_SN)
    sim_var = st.isin(SIMBAD_STAR_VAR)
    simbad_cls = pd.Series(np.where(sim_sn, "SN (SIMBAD " + sid + ")",
                                    np.where(sim_var, "variable star " + st.astype(str) + " (SIMBAD " + sid + ")", None)),
                           index=table.index).where(sim_sn | sim_var)
    ned_cls = table["ned_sn"].where(table["ned_sn"].notna())
    ned_cls = ned_cls.where(ned_cls.isna(), "SN (NED " + ned_cls.astype(str) + ")")
    table["known_class"] = known.fillna(other).fillna(simbad_cls).fillna(ned_cls)

    # 8. distance -> flare absolute magnitude
    table["dist_source"] = np.where(table["dist_mpc"].notna(), "GLADE+", None)
    host = table["host_pgc"].where(table["host_pgc"].notna(), table["disk_pgc"])
    need = table["dist_mpc"].isna() & host.notna()
    if need.any():
        cf = cf4_distances(host[need].unique(), cfg.paths).set_index("pgc")
        dm = pd.to_numeric(host[need].map(cf["cf4_dm"]), errors="coerce")
        ok = dm.notna()
        idx = dm.index[ok]
        table["dist_source"] = table["dist_source"].astype(object)
        table.loc[idx, "dist_mpc"] = 10 ** ((dm[ok] - 25) / 5)
        table.loc[idx, "dist_source"] = "Cosmicflows-4 (" + host[idx].map(cf["cf4_method"]).astype(str) + ")"
    # NED redshift of the host when GLADE+ and Cosmicflows-4 have no distance (often photometric; see ned_z_flag)
    from astropy.cosmology import Planck18
    zok = table["dist_mpc"].isna() & use_ned & (table["ned_z"] > 0.002)
    z = table.loc[zok, "ned_z"].to_numpy()
    table.loc[zok, "dist_mpc"] = Planck18.luminosity_distance(z).value
    table.loc[zok, "dist_source"] = ("NED z=" + table.loc[zok, "ned_z"].round(3).astype(str)
                                     + " (flag " + table.loc[zok, "ned_z_flag"].fillna("").astype(str) + ")")
    if "host_table_dist_mpc" in table:
        ht = table["dist_mpc"].isna() & table["host_table_dist_mpc"].notna() & (use_ned | use_hosts | table["host_pgc"].notna())
        table.loc[ht, "dist_mpc"] = table.loc[ht, "host_table_dist_mpc"]
        table.loc[ht, "dist_source"] = "host table: " + table.loc[ht, "host_table_dist_source"].astype(str)
        zfix = ht & table["host_table_z"].notna()
        zok = zok | zfix
        table.loc[zfix, "ned_z"] = table.loc[zfix, "host_table_z"]       # used by the (1+z) term below
    lcs = load_lightcurves(lc_df, table["match_id"])
    ev = [dict(match_id=m, **dict(zip(("flare_mag", "flare_filter"), flare_magnitude(lc, fcfg.max_mag_err))))
          for m, lc in lcs.items()]
    table = table.merge(pd.DataFrame(ev), on="match_id", how="left")
    with np.errstate(invalid="ignore", divide="ignore"):
        table["flare_abs_mag"] = abs_mag(table["flare_mag"], table["dist_mpc"])
        # (1+z) bandwidth term for NED-redshift distances (flat f_nu; no full K-correction)
        table.loc[zok, "flare_abs_mag"] += 2.5 * np.log10(1 + table.loc[zok, "ned_z"])

    table = verdicts(table, fcfg, ci_thr)
    table = table.drop(columns=["amplitude", "amplitude_sig", "ls_power", "unimodal_r2", "reversals",
                                "decline_frac", "max_rate"])
    table = table.sort_values(["check", "lnB_TDE_vs_rest"], ascending=[False, False])
    table.to_parquet(out / "sparse_funnel_verdicts.parquet", index=False)
    table.to_csv(out / "sparse_funnel_verdicts.csv", index=False)
    summary = table.groupby(["verdict", "check", "reason"]).size().rename("n").reset_index() \
        .sort_values(["check", "n"], ascending=[True, False])
    summary.to_csv(out / "sparse_funnel_summary.csv", index=False)
    print(summary.to_string(index=False))
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
