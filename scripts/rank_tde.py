r"""Rank every HCV source as a TDE candidate.  All checks are applied; none removes a source.

    .\.venv\Scripts\python.exe -W ignore scripts\rank_tde.py [n_jobs]

Stages (cached under data/rank/; re-running resumes):
  1. context     one row per HCV source (81,816): host table, HSC morphology, catalogue matches, See Change SNe
  2. stage 1     EVERY source: TDE templates + damped random walk vs constant, refined model (per-filter error
                 floor, model_frac).  Gives an upper bound  P(TDE) <= 1 / (1 + 2 exp(-lnB_TDE_vs_null)).
  3. full score  all 7 classes (constant, stochastic, TDE, SN Ia, SN II, other SN, SLSN; UV-aware templates) for
                 EVERY source - without distance, and with the catalogued host's z / distance where known.
                 (stage1_batch is kept only as a cheap TDE-only pass for experiments; score_all does not use it.)
  4. per-image   same-visit confirmation and flare colour from HSC per-image photometry
                 (rescreen_flares.screen) for the sources passed to per_image()
  5. ranking     seven checks, each pass / fail / untested with the measured value:
                   flare      pass: clear flare (lnB_flare_vs_null > 3.29); fail: flare models lose to constant /
                              stochastic, or no point deviates 3 sigma from the median; else untested (inconclusive)
                   host       the source is on a galaxy rather than a star
                   centre     it sits at the galaxy centre
                   known      not a catalogued SN, AGN or variable star
                   confirmed  flare seen in >= 2 filters of one visit or >= 2 images
                   colour     flare hotter than 15 kK (fail: cooler, or bluer than any blackbody)
                   edge       flare not tied to a detector edge
                 Order: fewest failed checks; then sources verified at a galaxy centre before those whose
                 location is unverified; then highest P(TDE).  A check that could not be run is 'untested',
                 never a failure.  Nothing is deleted.
Outputs: data/rank/tde_ranking.parquet (all sources, all columns), tde_ranking_top.csv, leak_audit.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "rank"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from hcv_tde import sparse as sb                              # noqa: E402
from hcv_tde.lightcurve import filter_wavelength_nm as lamf   # noqa: E402
import run_sparse_hcv as rsh                                  # noqa: E402
import tde_classify as tc                                     # noqa: E402

MODEL_FRAC = tc.MODEL_FRAC
P_FULL = 0.02                    # compute budget, not a filter: below it the stage-1 bound is kept as P(TDE)
CENTRE_ARCSEC = 0.7
FLARE_CLEAR = 3.29                # lnB_flare_vs_null at 1% false alarms (sparse_eval.py): "clear flare"; a check level, not a cut
CHECKS = ("flare", "host", "centre", "known", "confirmed", "colour", "edge")
SIMBAD_SN = {"SN*", "SN?"}
SIMBAD_AGN = {"AGN", "QSO", "Sy1", "Sy2", "Q?", "BLL", "Bla", "AG?", "SyG"}
SIMBAD_VAR = {"RR*", "EB*", "Ce*", "cC*", "LP*", "Mi*", "Pe*", "V*", "CV*", "dS*", "Pu*", "No*", "WV*", "BY*", "El*",
              "RR?", "LP?", "Ce?", "LXB", "XB*", "Psr"}
SIMBAD_STAR = {"*", "MS*", "RG*", "HB*", "BS*", "C*", "WD?", "Y*O", "Y*?", "WR*"}
_STATE = {}


# ----------------------------------------------------------------------------------------------- workers
def _lib():
    if "lib" not in _STATE:
        _STATE["lib"] = rsh.library(uv=True, slsn=True)
        _STATE["floor"] = tc.error_floor()
    return _STATE["lib"], _STATE["floor"]


def stage1_batch(batch):
    lib, floor = _lib()
    out = []
    for mid, t, m, e, f in batch:
        r = {"match_id": mid, "n_good": len(t), "span": float(np.ptp(t)), "n_filters": len(set(f))}
        try:
            fl = floor(f, m)
            med = np.zeros(len(m))
            for k in set(f):
                med[f == k] = np.median(m[f == k])
            dm = med - m
            sg = dm / np.hypot(e, fl)
            i = int(np.argmax(sg))
            r.update(peak_dmag=float(dm[i]), peak_sigma=float(sg[i]), peak_filter=str(f[i]), peak_mjd=float(t[i]),
                     has_excess=bool(np.any((dm > 0.1) & (sg > 3))))
            d = sb.to_flux(t, m, e, f, lamf, fl, MODEL_FRAC, True)
            st = sb.stochastic_log_bf(d)
            tde, _ = sb.flare_log_bf(d, lib, "TDE", None, **rsh.KW)
            r.update(s1_lnB_Stochastic=st, s1_lnB_TDE=tde, lnB_TDE_vs_null=float(tde - np.logaddexp(0.0, st) + np.log(2)))
        except Exception as ex:
            r["error"] = repr(ex)[:200]
        out.append(r)
    return out


def full_batch(batch):
    lib, floor = _lib()
    out = []
    keys = ("lnB_TDE_vs_rest", "lnB_flare_vs_null", "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN", "P_SLSN", "P_Stochastic",
            "P_Constant", "TDE_t0_map", "TDE_peak_mag_map")
    for mid, t, m, e, f, z, dist, free in batch:
        r = {"match_id": mid}
        try:
            fl = floor(f, m)
            if free:
                s = sb.score(t, m, e, f, lib, lamf, sys_floor_mag=fl, model_frac=MODEL_FRAC, **rsh.KW)
                r.update({k + "_free": s[k] for k in keys})
            zz = z if (z is not None and np.isfinite(z) and z >= 0.005) else None
            dd = dist if (dist is not None and np.isfinite(dist) and dist > 0) else None
            if zz is not None or dd is not None:
                s = sb.score(t, m, e, f, lib, lamf, sys_floor_mag=fl, model_frac=MODEL_FRAC, z=zz, dist_mpc=dd, **rsh.KW)
                r.update({k + "_host": s[k] for k in keys})
        except Exception as ex:
            r["error"] = repr(ex)[:200]
        out.append(r)
    lib._zlibs.clear()                       # redshifted tables are large; keep one z group per worker at a time
    return out


def run_chunked(fn, batches, tag, n_jobs, per_chunk=240):
    """batches: list of batches (each a list of items whose first element is the match_id).  Results are
    cached per chunk in data/rank/chunks_<tag>/; sources already there are skipped, so runs resume and add."""
    outdir = OUT / f"chunks_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in outdir.glob("*.parquet"):
        done |= set(pd.read_parquet(f, columns=["match_id"]).match_id)
    batches = [[it for it in b if it[0] not in done] for b in batches]
    batches = [b for b in batches if b]
    stamp, t0 = int(time.time()), time.time()
    for c0 in range(0, len(batches), per_chunk):
        res = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(fn)(b) for b in batches[c0:c0 + per_chunk])
        pd.DataFrame([r for o in res for r in o]).to_parquet(outdir / f"{stamp}_{c0:06d}.parquet", index=False)
        print(f"{tag}: {min(c0 + per_chunk, len(batches))}/{len(batches)} batches at {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_parquet(f) for f in sorted(outdir.glob("*.parquet"))]
    return pd.concat(parts, ignore_index=True).drop_duplicates("match_id")


# ----------------------------------------------------------------------------------------------- data
def light_curves():
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.mag_err <= 0.5].sort_values(["match_id", "mjd"])
    ids, start = np.unique(lc.match_id.to_numpy(), return_index=True)
    t, m, e, f = lc.mjd.to_numpy(), lc.mag.to_numpy(), lc.mag_err.to_numpy(), lc["filter"].to_numpy().astype(str)
    end = np.append(start[1:], len(lc))
    return {int(i): (t[a:b], m[a:b], e[a:b], f[a:b]) for i, a, b in zip(ids, start, end)}


def context():
    """One row per HCV source with everything the checks need (no network)."""
    c = REPO / "data" / "classify"
    h = pd.read_parquet(c / "hcv_hosts.parquet")
    mo = pd.read_parquet(c / "morphology_all.parquet")[["match_id", "ci", "ci_sigma", "kron_radius"]]
    hc = pd.read_parquet(c / "hcv_classes.parquet")
    keep = ["match_id", "hcv_class", "subclass", "morphology", "simbad_name", "simbad_type", "simbad_z", "tns_name",
            "known_agn", "agn_evidence", "vsx_name", "vsx_type", "in_vsx", "in_milliquas", "in_sn_list",
            "known_variable", "gaia_variable", "gaia_moving", "gaia_p_star", "gaia_p_galaxy", "gaia_p_quasar"]
    fv = pd.read_parquet(REPO / "data" / "funnel_verdicts.parquet")[["match_id", "known_class", "tns_type", "crowded"]]
    x = h.merge(mo, on="match_id", how="left").merge(hc[keep], on="match_id", how="left").merge(fv, on="match_id", how="left")
    # See Change SNe (Hayden+2021), <= 1.5"
    x["seechange"], x["seechange_z"] = "", np.nan
    p = REPO / "data" / "known" / "seechange_sne.csv"
    if p.exists():
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        s = pd.read_csv(p)
        cc = SkyCoord(s.ra, s.dec, unit=(u.hourangle, u.deg))
        i, d2, _ = SkyCoord(x.ra.values, x.dec.values, unit="deg").match_to_catalog_sky(cc)
        hit = d2.arcsec <= 1.5
        x.loc[hit, "seechange"] = s.sn.values[i[hit]]
        x.loc[hit, "seechange_z"] = s.z.values[i[hit]].astype(float)
    # redshift / distance of the catalogued host
    x["z_host"] = x.ned_z.where(x.ned_z.notna(), x.host_z).where(lambda v: v.notna(), x.seechange_z)
    x["dist_host"] = x.host_dist_mpc
    need = x.dist_host.isna() & x.z_host.notna() & (x.z_host > 0)
    if need.any():
        from astropy.cosmology import Planck18
        x.loc[need, "dist_host"] = Planck18.luminosity_distance(x.loc[need, "z_host"].to_numpy()).value
    x["extended"] = x.morphology.eq("extended")
    return x


# ----------------------------------------------------------------------------------------------- scoring
def peak_stats():
    """Per source, from every good point: the most significant brightening above its filter's median,
    using the measured per-filter error floor.  has_excess = any point > 0.1 mag and > 3 sigma brighter."""
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.mag_err <= 0.5].copy()
    lc["med"] = lc.groupby(["match_id", "filter"]).mag.transform("median")
    ft = pd.read_csv(REPO / "data" / "sparse" / "hcv_error_floor.csv")
    edges = sorted(set(ft.mag_lo) | set(ft.mag_hi))
    lc["mag_lo"] = pd.cut(lc.med, edges, labels=edges[:-1]).astype(float)
    lc = lc.merge(ft[["filter", "mag_lo", "floor"]], on=["filter", "mag_lo"], how="left")
    lc["floor"] = lc.floor.fillna(0.02)
    lc["dm"] = lc.med - lc.mag
    lc["sg"] = lc.dm / np.hypot(lc.mag_err, lc.floor)
    lc["exc"] = (lc.dm > 0.1) & (lc.sg > 3)
    g = lc.groupby("match_id")
    out = g.agg(n_good=("mag", "size"), span=("mjd", np.ptp), n_filters=("filter", "nunique"),
                n_excess_points=("exc", "sum"))
    pk = lc.loc[g.sg.idxmax(), ["match_id", "dm", "sg", "filter", "mjd"]].set_index("match_id")
    out = out.join(pk.rename(columns={"dm": "peak_dmag", "sg": "peak_sigma", "filter": "peak_filter", "mjd": "peak_mjd"}))
    tr = lc.loc[g.sg.idxmin(), ["match_id", "dm", "sg"]].set_index("match_id")       # most significant fading point
    out = out.join(tr.rename(columns={"dm": "trough_dmag", "sg": "trough_sigma"}))
    out["has_excess"] = out.n_excess_points > 0
    return out.reset_index()


def score_all(n_jobs=24, seed=0, n_audit=500, part="all"):
    """Full 7-class scoring of EVERY HCV source (no screen: the audit sample showed that 4 of 500 sources
    without a 3-sigma brightening still hold a clear flare, seen as fading points below an elevated median).
    Order of work, each call adding to the cache: part="galaxies" = sources on / near a galaxy, without a host
    match or extended (the only ones that can pass the host and centre checks) plus a random audit sample of
    the rest; part="brightening" adds point-like stars with a > 3 sigma, > 0.1 mag brightening; part="all" = all."""
    OUT.mkdir(parents=True, exist_ok=True)
    lcs = light_curves()
    c = context().set_index("match_id")
    pk = peak_stats()
    pk.to_parquet(OUT / "peak_stats.parquet", index=False)
    exc = set(pk.loc[pk.has_excess, "match_id"])
    galaxyish = set(c.index[c.relation.isin(["nucleus", "on galaxy", "near galaxy", "none"]) | c.extended])
    legacy = set()                                           # the old pipeline's flares, for the leak audit
    old = REPO / "data" / "sparse" / "hcv_sparse_scores.parquet"
    if old.exists():
        o = pd.read_parquet(old, columns=["match_id", "lnB_flare_vs_null"])
        legacy = set(o.loc[o.lnB_flare_vs_null > 3.29, "match_id"])
    galaxyish |= legacy
    rest = np.array(sorted(set(c.index) - exc - galaxyish))
    audit = set(np.random.default_rng(seed).choice(rest, min(n_audit, len(rest)), replace=False).tolist())
    todo = pd.DataFrame({"match_id": sorted(c.index)})          # every source is scored: no screen
    todo["brightening"] = todo.match_id.isin(exc)
    todo["audit_sample"] = todo.match_id.isin(audit)
    todo["z"] = todo.match_id.map(c.z_host)
    todo["dist"] = todo.match_id.map(c.dist_host)
    star_in_host = todo.match_id.map(c.relation).isin(["disk", "outskirts", "in dwarf (size unknown)"]) & \
        ~todo.match_id.map(c.extended).astype(bool)
    todo["free"] = ~star_in_host | todo.dist.isna()          # point-like source inside a nearby galaxy: host distance only
    todo["zkey"] = np.where(todo.z.notna() & (todo.z >= 0.005), todo.z.round(2), -1.0)
    todo.to_parquet(OUT / "full_todo.parquet", index=False)
    if part == "galaxies":
        todo = todo[todo.match_id.isin(galaxyish | audit)]
    elif part == "brightening":
        todo = todo[todo.match_id.isin(galaxyish | audit | exc)]
    b2 = []
    for _, g in todo.sample(frac=1.0, random_state=seed).groupby("zkey", sort=True):
        rows = [(int(r.match_id),) + lcs[int(r.match_id)] + (None if pd.isna(r.z) else float(r.z),
                                                             None if pd.isna(r.dist) else float(r.dist), bool(r.free))
                for r in g.itertuples()]
        b2 += [rows[k:k + 8] for k in range(0, len(rows), 8)]
    order = np.random.default_rng(seed).permutation(len(b2))      # mix cheap and expensive batches across chunks
    b2 = [b2[i] for i in order]
    print(f"full scoring: {len(todo)} sources in {len(b2)} batches "
          f"(brightening {len(exc)}, galaxy-like {len(galaxyish)}, audit sample {len(audit)})", flush=True)
    s2 = run_chunked(full_batch, b2, "full", n_jobs, per_chunk=240)
    s2.to_parquet(OUT / "full.parquet", index=False)
    return pk, s2


# ----------------------------------------------------------------------------------------------- per-image checks
def per_image(ids, n_threads=6):
    """Same-visit confirmation and flare colour (rescreen_flares.screen) for the given sources.
    Cached in data/rank/per_image_objects.parquet / per_image_visits.parquet; already-done sources are skipped."""
    import types
    from concurrent.futures import ThreadPoolExecutor
    import rescreen_flares as rf
    po, pv = OUT / "per_image_objects.parquet", OUT / "per_image_visits.parquet"
    done = pd.read_parquet(po) if po.exists() else pd.DataFrame(columns=["match_id"])
    vis = pd.read_parquet(pv) if pv.exists() else pd.DataFrame()
    ids = [int(i) for i in ids if int(i) not in set(done.match_id)]
    if not ids:
        return done, vis
    c = context().set_index("match_id")
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet", filters=[("match_id", "in", ids)])
    lc = lc[lc.mag_err <= 0.5]

    def one(mid):
        r = c.loc[mid]
        ns = types.SimpleNamespace(match_id=mid, ra=float(r.ra), dec=float(r.dec), ned_z=r.ned_z, host_z=r.host_z,
                                   known_z=r.seechange_z, known="", known_name="", relation=r.relation,
                                   ned_galaxy_sep_arcsec=r.ned_galaxy_sep_arcsec, lnB_TDE_vs_rest=np.nan,
                                   # crowded star fields: a 12" cone holds enough neighbours for the zero points
                                   cone_radius=12.0 if r.relation in ("Milky Way", "disk", "outskirts", "in dwarf (size unknown)") else 40.0)
        try:
            me, vc, fd, o = rf.screen(ns, lc[lc.match_id == mid])
            o["multi_visit"] = bool(any(v["both_3sig"] for v in vc))
            o["pi_status"] = o.get("status", "ok") if "status" in o else "ok"
            return o, vc
        except Exception as e:
            return dict(match_id=mid, pi_status=f"error: {str(e)[:120]}"), []
    rows, vrows = [], []
    for k in range(0, len(ids), 60):
        with ThreadPoolExecutor(n_threads) as ex:
            res = list(ex.map(one, ids[k:k + 60]))
        rows += [r[0] for r in res]
        vrows += [v for r in res for v in r[1]]
        rf.cone.cache_clear()
        print(f"per-image: {min(k + 60, len(ids))}/{len(ids)}", flush=True)
    new = pd.DataFrame(rows).drop(columns=["verdict", "status", "known", "known_name", "relation", "lnB_TDE_vs_rest"], errors="ignore")
    done = pd.concat([done, new], ignore_index=True) if len(done) else new
    for col in done.columns:                       # keep types stable across appends
        if col in ("bright_filters", "colour_classes", "pi_status"):
            done[col] = done[col].astype(str).replace({"nan": "", "None": ""})
        elif col in ("confirmed", "colour_tested", "centre", "multi_visit"):
            done[col] = done[col].astype(str).map({"True": True, "False": False}).fillna(False).astype(bool)
        else:
            done[col] = pd.to_numeric(done[col], errors="coerce")
    done["match_id"] = done.match_id.astype("int64")
    done.to_parquet(po, index=False)
    if vrows:
        vis = pd.concat([vis, pd.DataFrame(vrows)], ignore_index=True)
        vis.to_parquet(pv, index=False)
    return done, vis


# ----------------------------------------------------------------------------------------------- ranking
def _txt(v, fmt="{:.2f}"):
    return fmt.format(v) if v is not None and np.isfinite(v) else "?"


def assemble():
    """Context + brightening statistics + scores + per-image results -> one row per HCV source."""
    x = context().merge(pd.read_parquet(OUT / "peak_stats.parquet"), on="match_id", how="left")
    s2 = pd.read_parquet(OUT / "full.parquet")
    td = pd.read_parquet(OUT / "full_todo.parquet")[["match_id", "audit_sample"]].assign(queued=True)
    x = x.merge(s2.drop(columns=["error"], errors="ignore"), on="match_id", how="left").merge(td, on="match_id", how="left")
    x["audit_sample"] = x.audit_sample.fillna(False).astype(bool)
    x["queued"] = x.queued.fillna(False).astype(bool)
    # adopted variant: the catalogued host's z / distance, unless the source is extended inside a star field or
    # a nearby galaxy (possibly a background galaxy, so the foreground distance may not apply)
    star_field = x.relation.isin(["Milky Way", "disk", "outskirts", "in dwarf (size unknown)"])
    has_host = x.get("P_TDE_host", pd.Series(np.nan, index=x.index)).notna()
    has_free = x.get("P_TDE_free", pd.Series(np.nan, index=x.index)).notna()
    use_host = has_host & ~(x.extended & star_field & has_free)
    for k in ("lnB_TDE_vs_rest", "lnB_flare_vs_null", "P_TDE", "P_SNIa", "P_SNII", "P_OtherSN", "P_SLSN", "P_Stochastic",
              "P_Constant", "TDE_t0_map", "TDE_peak_mag_map"):
        h = x[k + "_host"] if k + "_host" in x else np.nan
        f = x[k + "_free"] if k + "_free" in x else np.nan
        x[k] = np.where(use_host, h, f)
    x["p_tde_basis"] = np.where(use_host, "host z / distance", np.where(has_free, "no distance", np.where(
        x.queued, "scoring pending", "not scored (no brightening)")))
    cls = ["TDE", "SNIa", "SNII", "OtherSN", "SLSN", "Stochastic", "Constant"]
    P = x[["P_" + k for k in cls]].to_numpy(float)
    x["best_class"] = np.where(np.isfinite(P).all(1), np.array(cls)[np.nan_to_num(P, nan=-1).argmax(1)], "")
    po = OUT / "per_image_objects.parquet"
    if po.exists():
        pi = pd.read_parquet(po)
        keep = ["match_id", "pi_status", "n_hsc_images", "n_flare_epochs", "n_bright_images", "bright_filters", "confirmed",
                "multi_visit", "colour_tested", "colour_classes", "T_bb_median", "fade_dt_rest", "fade_excess_left"]
        x = x.merge(pi[[k for k in keep if k in pi]], on="match_id", how="left")
    else:
        x["pi_status"] = np.nan
    x["edge_flag"] = x.match_id.map(tc.edge_flags())
    old = REPO / "data" / "sparse" / "sparse_funnel_verdicts.parquet"
    if old.exists():                                   # NED / SIMBAD SN names found by the earlier funnel (880 flares)
        v = pd.read_parquet(old)[["match_id", "known_class"]].rename(columns={"known_class": "funnel_known_class"})
        x = x.merge(v, on="match_id", how="left")
    else:
        x["funnel_known_class"] = np.nan
    return x


def apply_checks(x):
    """Seven checks -> chk_<name> in {pass, fail, untested} and why_<name> (the measured value in words)."""
    n = len(x)
    st = {k: np.full(n, "untested", dtype=object) for k in CHECKS}
    why = {k: np.full(n, "", dtype=object) for k in CHECKS}
    flare_P = x[["P_TDE", "P_SNIa", "P_SNII", "P_OtherSN", "P_SLSN"]].max(axis=1).to_numpy(float)
    for i, r in enumerate(x.itertuples()):
        ext = bool(r.extended)
        rel = r.relation
        host = r.host_name if isinstance(r.host_name, str) and r.host_name else (r.ned_galaxy if isinstance(r.ned_galaxy, str) else "")
        # --- flare
        if not np.isfinite(r.P_TDE) and r.queued:
            why["flare"][i] = f"model scoring pending (largest brightening {_txt(r.peak_sigma, '{:.1f}')} sigma, {_txt(r.peak_dmag)} mag)"
        elif not np.isfinite(r.P_TDE):
            st["flare"][i] = "fail"
            why["flare"][i] = f"no point more than 3 sigma and 0.1 mag above its filter median (largest: {_txt(r.peak_sigma, '{:.1f}')} sigma, {_txt(r.peak_dmag)} mag)"
        else:
            stoch = r.P_Stochastic > flare_P[i]
            pk = f"largest brightening {_txt(r.peak_dmag)} mag, {_txt(r.peak_sigma, '{:.1f}')} sigma"
            dev = np.nanmax([r.peak_sigma, -r.trough_sigma]) if np.isfinite(r.peak_sigma) else np.nan
            if r.lnB_flare_vs_null <= 0 or stoch:
                st["flare"][i] = "fail"
                why["flare"][i] = (f"flare models lose to constant / stochastic (lnB {r.lnB_flare_vs_null:+.1f}; {pk})"
                                   + ("; stochastic (AGN-like) variability preferred" if stoch else ""))
            elif r.lnB_flare_vs_null > FLARE_CLEAR:
                st["flare"][i] = "pass"
                why["flare"][i] = f"clear flare: lnB flare vs constant/stochastic {r.lnB_flare_vs_null:+.1f} ({pk})"
            elif not (dev > 3):
                st["flare"][i] = "fail"
                why["flare"][i] = f"no point deviates more than 3 sigma from its filter median ({pk}; lnB flare {r.lnB_flare_vs_null:+.1f})"
            else:
                why["flare"][i] = (f"{pk}, but the points cannot tell a flare from noise or stochastic variability "
                                   f"(lnB {r.lnB_flare_vs_null:+.1f}; clear above {FLARE_CLEAR})")
        # --- host
        sim = r.simbad_type if isinstance(r.simbad_type, str) else ""
        if r.gaia_moving is True or r.gaia_moving == 1:
            st["host"][i], why["host"][i] = "fail", "Gaia proper motion / parallax: Galactic star"
        elif sim in SIMBAD_STAR | SIMBAD_VAR and not ext:
            st["host"][i], why["host"][i] = "fail", f"SIMBAD star ({sim})"
        elif rel in ("nucleus", "on galaxy", "near galaxy"):
            st["host"][i], why["host"][i] = "pass", f"{rel}: {host}"
        elif rel in ("disk", "outskirts", "in dwarf (size unknown)"):
            if ext:
                why["host"][i] = f"extended source (CI {_txt(r.ci)}) inside {host}: cluster, blend or background galaxy"
            else:
                st["host"][i], why["host"][i] = "pass", f"point-like source in {host} ({rel})"
        elif rel == "Milky Way":
            if ext:
                why["host"][i] = f"extended source (CI {_txt(r.ci)}) in a Milky Way field: possible background galaxy"
            else:
                st["host"][i], why["host"][i] = "fail", "point-like source in a Milky Way field"
        else:
            why["host"][i] = f"no catalogued galaxy at this position ({'extended' if ext else 'point-like'}, CI {_txt(r.ci)})"
        # --- centre
        if rel == "nucleus":
            st["centre"][i], why["centre"][i] = "pass", f"nucleus of {host} (offset {_txt(r.offset_arcsec)} arcsec)"
        elif rel == "on galaxy":
            st["centre"][i] = "pass"
            why["centre"][i] = f"{_txt(r.ned_galaxy_sep_arcsec)} arcsec from the catalogued galaxy position (limit {CENTRE_ARCSEC})"
        elif rel == "near galaxy":
            st["centre"][i] = "fail"
            why["centre"][i] = f"{_txt(r.ned_galaxy_sep_arcsec)} arcsec from the catalogued galaxy position (limit {CENTRE_ARCSEC})"
        elif rel in ("disk", "outskirts", "in dwarf (size unknown)") and not ext:
            st["centre"][i] = "fail"
            why["centre"][i] = f"{_txt(r.offset_arcsec, '{:.0f}')} arcsec ({_txt(r.offset_kpc, '{:.1f}')} kpc) from the centre of {host}"
        else:
            why["centre"][i] = "no catalogued host centre to measure from"
        # --- known object
        kc = " ".join(str(v) for v in (r.known_class, r.funnel_known_class) if isinstance(v, str))
        tns_t = r.tns_type if isinstance(r.tns_type, str) else ""
        name = r.simbad_name if isinstance(r.simbad_name, str) else ""
        if r.in_sn_list is True or sim in SIMBAD_SN or "SN" in kc or r.seechange or "SN" in tns_t:
            st["known"][i] = "fail"
            why["known"][i] = "known supernova: " + (f"See Change {r.seechange}" if r.seechange else (kc or name or str(r.tns_name)))
        elif r.known_agn is True or r.in_milliquas is True or sim in SIMBAD_AGN:
            st["known"][i] = "fail"
            why["known"][i] = "known AGN: " + (str(r.agn_evidence) if isinstance(r.agn_evidence, str) and r.agn_evidence else name)
        elif r.in_vsx is True or r.known_variable is True or r.gaia_variable is True or sim in SIMBAD_VAR or "Periodic" in kc or "Nova" in kc:
            st["known"][i] = "fail"
            why["known"][i] = "known variable star: " + (str(r.vsx_name) if isinstance(r.vsx_name, str) and r.vsx_name else (name or kc or "Gaia variable"))
        else:
            st["known"][i] = "pass"
            why["known"][i] = ("no SN / AGN / variable-star match (SIMBAD, VSX, Milliquas, Gaia, TNS, Asiago, See Change)"
                               + (f"; TNS transient {r.tns_name} ({tns_t or 'unclassified'})" if isinstance(r.tns_name, str) and r.tns_name else ""))
        # --- per-image: confirmed, colour
        pi = r.pi_status if isinstance(r.pi_status, str) else ""
        if pi == "":
            why["confirmed"][i] = why["colour"][i] = "per-image check not run for this source"
        elif pi != "ok":
            why["confirmed"][i] = why["colour"][i] = f"per-image check failed: {pi}"
        else:
            cc = r.colour_classes if isinstance(r.colour_classes, str) else ""
            conf = bool(r.confirmed) if pd.notna(r.confirmed) else False
            nb = int(r.n_bright_images) if pd.notna(r.n_bright_images) else 0
            if conf:
                st["confirmed"][i] = "pass"
                why["confirmed"][i] = f"bright (>= 3 sigma) in {nb} images, filters {r.bright_filters}" + ("" if r.multi_visit else "; one filter only")
            elif "spike" in cc:
                st["confirmed"][i] = "fail"
                why["confirmed"][i] = f"one filter bright ({r.bright_filters}) while a same-visit filter is flat: image artifact"
            else:
                why["confirmed"][i] = (f"bright in {nb} image(s) only ({r.bright_filters})" if nb else "no image brighter than 3 sigma in the HSC photometry")
            T = f", T about {r.T_bb_median:.0f} K" if pd.notna(r.T_bb_median) else ""
            if not cc:
                why["colour"][i] = "no visit with two filters at the flare"
            elif "cool" in cc:
                st["colour"][i], why["colour"][i] = "fail", f"flare cooler than 15,000 K at 2 sigma (supernova-like){T}"
            elif "hot" in cc:
                st["colour"][i], why["colour"][i] = "pass", f"flare hotter than 15,000 K at 2 sigma{T}"
            elif "spike" in cc and "ambiguous" not in cc and conf:
                st["colour"][i], why["colour"][i] = "fail", "flare colour bluer than any blackbody: not a continuum source"
            else:
                why["colour"][i] = f"colour does not decide between hot and cool ({cc}){T}"
        # --- edge
        if r.edge_flag is True:
            st["edge"][i], why["edge"][i] = "fail", "bright frames sit at a detector edge, quiet frames do not"
        elif r.edge_flag is False:
            st["edge"][i], why["edge"][i] = "pass", "bright frames fully covered"
        else:
            why["edge"][i] = "no image movie made for this source yet"
    for k in CHECKS:
        x["chk_" + k] = st[k]
        x["why_" + k] = why[k]
    S = x[["chk_" + k for k in CHECKS]]
    x["n_fail"] = (S == "fail").sum(axis=1)
    x["n_pass"] = (S == "pass").sum(axis=1)
    x["n_untested"] = (S == "untested").sum(axis=1)
    x["failed_checks"] = [", ".join(k for k in CHECKS if getattr(r, "chk_" + k) == "fail") for r in x.itertuples()]
    return x


TOP_COLS = ["rank", "match_id", "ra", "dec", "n_fail", "failed_checks", "context", "n_untested", "P_TDE", "p_tde_basis", "best_class",
            "lnB_TDE_vs_rest", "lnB_flare_vs_null", "z_host", "field_type", "relation", "host_name", "ned_galaxy",
            "peak_dmag", "peak_sigma", "peak_filter", "peak_mjd", "n_good", "n_filters", "span", "ci", "morphology"] + \
           ["chk_" + k for k in CHECKS] + ["why_" + k for k in CHECKS] + \
           ["P_SNIa", "P_SNII", "P_OtherSN", "P_SLSN", "P_Stochastic", "P_Constant", "P_TDE_free", "P_TDE_host",
            "T_bb_median", "colour_classes", "bright_filters", "hcv_class", "simbad_name", "simbad_type"]


def rank(n_top=1000):
    x = apply_checks(assemble())
    # A TDE needs a galaxy nucleus, and P(TDE) of a source with a host uses luminosity and rest-frame colour while
    # one without cannot; so within equal numbers of failed checks, verified-nuclear sources come first.
    x["located"] = (x.chk_host == "pass") & (x.chk_centre == "pass")
    star_field = x.relation.isin(["Milky Way", "disk", "outskirts", "in dwarf (size unknown)"])
    x["context"] = np.select(
        [x.located, x.relation.isin(["near galaxy"]), x.relation.eq("none"), star_field & x.extended],
        ["at the centre of a catalogued galaxy", "near a catalogued galaxy (off-centre)", "no catalogued host",
         "extended source in a star field"], "star field")
    x = x.sort_values(["n_fail", "located", "P_TDE", "lnB_TDE_vs_rest", "peak_sigma"],
                      ascending=[True, False, False, False, False], na_position="last").reset_index(drop=True)
    x["rank"] = np.arange(1, len(x) + 1)
    for col in x.columns:                              # parquet cannot store mixed bool / NaN object columns
        if x[col].dtype == object:
            x[col] = x[col].astype(str).replace({"nan": "", "None": "", "<NA>": ""})
    x.to_parquet(OUT / "tde_ranking.parquet", index=False)
    x[[k for k in TOP_COLS if k in x]].head(n_top).to_csv(OUT / "tde_ranking_top.csv", index=False)
    return x


# ----------------------------------------------------------------------------------------------- leak audit
def leak_audit(x):
    """Where the earlier pipeline dropped each source, and where those sources sit in the full ranking."""
    old = pd.read_parquet(REPO / "data" / "sparse" / "hcv_sparse_scores.parquet").set_index("match_id")
    cl = REPO / "data" / "rescreen" / "objects.csv"
    the31 = set(pd.read_csv(cl).match_id) if cl.exists() else set()
    o_null = x.match_id.map(old.lnB_TDE_vs_null)
    o_fl = x.match_id.map(old.lnB_flare_vs_null)
    stage = np.select(
        [x.span < 30, o_null.isna(), o_null <= 0, ~(o_fl > 3.29), ~x.match_id.isin(the31)],
        ["1 time span under 30 days", "2 no brightening with the old 0.02 mag error floor",
         "3 TDE templates lost to constant / stochastic (stage 1)", "4 flare significance below 3.29",
         "5 not on a deep-field galaxy (per-pointing field filter)"], "6 reached the classifier (31)")
    x = x.assign(old_stage=stage)
    rows = []
    for sname, g in x.groupby("old_stage"):
        z = g[g.n_fail == 0]
        rows.append(dict(old_cut=sname, n_sources=len(g), now_scored=int(g.P_TDE.notna().sum()),
                         now_clear_flare=int((g.chk_flare == "pass").sum()),
                         now_inconclusive_flare=int(((g.chk_flare == "untested") & g.P_TDE.notna()).sum()),
                         now_zero_failed_checks=len(z), zero_failed_at_galaxy_centre=int(z.located.sum()),
                         best_rank=int(g["rank"].min()),
                         top5=", ".join(f"{int(m)} (#{int(k)}, P {p:.2f})" for m, k, p in
                                        zip(g.match_id.head(5), g["rank"].head(5), g.P_TDE.head(5).fillna(-1)))))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "leak_audit.csv", index=False)
    x[["match_id", "old_stage"]].to_parquet(OUT / "old_stage.parquet", index=False)
    return a, x


if __name__ == "__main__":
    score_all(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
    r = rank()
    top = r[(r.n_fail == 0)].head(400).match_id.tolist()
    per_image(top)
    r = rank()
    print(leak_audit(r)[0].to_string(index=False))
