"""Pipeline stages. Each stage reads the previous stage's cached output from ``data/``."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data
from .classifier import feature_table, predict_proba, train
from .config import Config, ScoreConfig
from .cuts import TDECuts, apply_cuts, cut_efficiency
from .lightcurve import LightCurve
from .optimize import (CUT_SPECS, evaluate_thresholds, load_thresholds, oof_tde_probability,
                       optimize_cuts, save_thresholds, to_tdecuts)
from .plotting import plot_candidate
from .prefilter import evaluate as prefilter_evaluate
from .simulator import Cadence, simulate_training_set
from .template import FitResult, TDEFitter

log = logging.getLogger(__name__)


def load_lightcurves(lc_df: pd.DataFrame, ids=None) -> dict:
    if ids is not None:
        lc_df = lc_df[lc_df["match_id"].isin(set(ids))]
    return {mid: LightCurve.from_frame(g, mid) for mid, g in lc_df.groupby("match_id", sort=False)}


# --------------------------------------------------------------------------- 1-2. data + prefilter

def stage_download(cfg: Config, source="mast", max_pages=None, max_sources=None):
    cfg.paths.ensure()
    cat = data.download_catalog(cfg.paths, source, max_pages)
    data.download_lightcurves(cfg.paths, cat["match_id"], max_sources=max_sources)


def stage_prefilter(cfg: Config, flag_nuclei: bool = True) -> pd.DataFrame:
    cat = pd.read_parquet(cfg.paths.catalog)
    lcs = load_lightcurves(pd.read_parquet(cfg.paths.lightcurves))
    ids = list(lcs)
    res = Parallel(n_jobs=cfg.n_jobs, batch_size=256)(
        delayed(prefilter_evaluate)(lcs[i], cfg.prefilter) for i in ids)
    pre = pd.DataFrame(res).assign(match_id=ids)
    log.info("Pre-filter: %d / %d sources pass", pre["passed"].sum(), len(pre))
    passed = pre[pre["passed"]].merge(cat, on="match_id", how="left")
    if flag_nuclei and len(passed):
        passed = data.flag_nuclei(passed, cfg.paths, cfg.prefilter)
    else:
        passed["near_nucleus"] = False
    passed.to_parquet(cfg.paths.prefiltered, index=False)
    return passed


def stage_nuclei(cfg: Config, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """Every catalogue source near a galaxy centre, checked BEFORE any variability cut.

    The pre-filter's amplitude cut uses total (host + transient) magnitudes, in which a
    nucleus's own light dilutes a TDE, so nuclear TDEs can fail it. Finding nuclear sources
    first lets their variability be judged on its own terms.
    """
    from .crossmatch import find_nuclear

    cat = pd.read_parquet(cfg.paths.catalog)
    nuc = find_nuclear(cat, cfg.paths, radius_arcsec)
    nuc.to_parquet(cfg.paths.root / "nuclear_sources.parquet", index=False)
    return nuc


def lightcurve_checks(cfg: Config, lcs: dict) -> pd.DataFrame:
    """Cheap, local light-curve evidence for every source: good points, flare amplitude and
    significance, single-flare shape, periodogram power."""
    from .features import _periodogram
    from .funnel import FunnelConfig, max_change_rate

    fc = FunnelConfig(max_mag_err=cfg.prefilter.max_mag_err)

    def one(mid, lc):
        pre = prefilter_evaluate(lc, cfg.prefilter)
        g = lc.select(lc.err <= cfg.prefilter.max_mag_err)
        ls = _periodogram(g.t, g.mag, g.err)["ls_power"] if len(g) >= 8 else np.nan
        return dict(match_id=mid, n_good=len(g), amplitude=pre["amplitude"], amplitude_sig=pre["amplitude_sig"],
                    unimodal_r2=pre["unimodal_r2"], reversals=pre["reversals"],
                    decline_frac=pre["decline_frac"], ls_power=ls,
                    max_rate=max_change_rate(lc, fc.rate_min_gap_days, max_mag_err=fc.max_mag_err))

    return pd.DataFrame(Parallel(n_jobs=cfg.n_jobs, batch_size=512)(delayed(one)(m, l) for m, l in lcs.items()))


def stage_morphology(cfg: Config) -> pd.DataFrame:
    """HSC concentration index for every source with a single, fading, non-periodic flare,
    plus the catalogued sources (to calibrate star vs. nucleus). One MAST request per source."""
    from .funnel import FunnelConfig, flare_like

    fcfg = FunnelConfig(max_mag_err=cfg.prefilter.max_mag_err)
    path = cfg.paths.root / "lightcurve_checks.parquet"
    checks = pd.read_parquet(path) if path.exists() else None
    if checks is None or "max_rate" not in checks:
        checks = lightcurve_checks(cfg, load_lightcurves(pd.read_parquet(cfg.paths.lightcurves)))
        checks.to_parquet(path, index=False)
    ids = set(checks.loc[flare_like(checks, fcfg), "match_id"])
    lab = cfg.paths.root / "real_labels.csv"
    if lab.exists():
        ids |= set(pd.read_csv(lab)["match_id"])
    log.info("Fetching HSC morphology for %d sources", len(ids))
    morph = data.download_morphology(cfg.paths, ids)
    morph.to_parquet(cfg.paths.root / "hsc_morphology.parquet", index=False)
    return morph


def crowding(sources: pd.DataFrame, catalog: pd.DataFrame, fcfg) -> pd.DataFrame:
    """Is a source in a field where HST morphology can't separate a galaxy nucleus from a blend
    of stars? Yes in the Magellanic Clouds, near the Milky Way plane, or with more than
    ``max_crowd_neighbours`` other HCV variables within ``crowd_radius_arcsec`` (a resolved
    stellar population: a nearby galaxy's disk or a star cluster)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, search_around_sky

    cols = ["match_id", "crowd_neighbours", "gal_lat", "crowded", "crowd_reason"]
    if sources.empty:
        return pd.DataFrame(columns=cols)
    sc = SkyCoord(sources["ra"].to_numpy(), sources["dec"].to_numpy(), unit="deg")
    allc = SkyCoord(catalog["ra"].to_numpy(), catalog["dec"].to_numpy(), unit="deg")
    i1, _, _, _ = search_around_sky(sc, allc, fcfg.crowd_radius_arcsec * u.arcsec)
    nbr = np.bincount(i1, minlength=len(sources)) - 1               # minus the source itself
    b = sc.galactic.b.deg
    lmc, smc = SkyCoord(80.89, -69.76, unit="deg"), SkyCoord(13.19, -72.83, unit="deg")
    in_mc = (sc.separation(lmc).deg < 8) | (sc.separation(smc).deg < 4)
    low_b = np.abs(b) < fcfg.min_abs_gal_lat
    dense = nbr > fcfg.max_crowd_neighbours
    reason = np.where(in_mc, "Magellanic Clouds",
                      np.where(low_b, "Milky Way plane",
                               np.where(dense, [f"{n} HCV variables within {fcfg.crowd_radius_arcsec:g}\"" for n in nbr], "")))
    return pd.DataFrame({"match_id": sources["match_id"].to_numpy(), "crowd_neighbours": nbr, "gal_lat": b,
                         "crowded": in_mc | low_b | dense, "crowd_reason": reason})


def stage_funnel(cfg: Config, fcfg=None) -> pd.DataFrame:
    """Verdict + reason for every HCV source (``funnel.py``), then the survivors ranked.

    Needs: hsc_morphology.parquet (stage ``morphology``), a trained model (``train``).
    Uses when present: nuclear_sources.parquet (``nuclei``), real_labels.csv (``labels``) and
    the TNS file in ``cfg.transfer.ztf_root``. Queries GLADE+ and AllWISE only for the
    flare-like sources that could be nuclear.
    """
    from .crossmatch import cf4_distances, enclosing_galaxy, host_properties, tns_matches, wise_colours
    from .funnel import NOT_EXCLUDED, FunnelConfig, abs_mag, calibrate_ci, flare_like, flare_magnitude, verdicts

    fcfg = fcfg or FunnelConfig(max_mag_err=cfg.prefilter.max_mag_err)
    root = cfg.paths.root
    cat = pd.read_parquet(cfg.paths.catalog)
    lc_df = pd.read_parquet(cfg.paths.lightcurves)
    checks_path = root / "lightcurve_checks.parquet"
    checks = pd.read_parquet(checks_path) if checks_path.exists() else None
    if checks is None or "max_rate" not in checks:          # older cache without the rate check
        checks = lightcurve_checks(cfg, load_lightcurves(lc_df))
        checks.to_parquet(checks_path, index=False)
    table = cat[["match_id", "ra", "dec"]].merge(checks, on="match_id", how="left")
    table["n_good"] = table["n_good"].fillna(0).astype(int)
    nuc_path = root / "nuclear_sources.parquet"
    if nuc_path.exists():
        table = table.merge(pd.read_parquet(nuc_path), on="match_id", how="left")
    else:
        table["nucleus_offset_arcsec"] = np.nan
    morph = pd.read_parquet(root / "hsc_morphology.parquet").drop_duplicates("match_id")
    table = table.merge(morph, on="match_id", how="left")
    lab_path = root / "real_labels.csv"
    labels = pd.read_csv(lab_path)[["match_id", "label", "catalog", "catalog_name"]] if lab_path.exists() \
        else pd.DataFrame(columns=["match_id", "label", "catalog", "catalog_name"])
    table = table.merge(labels, on="match_id", how="left")

    # Star vs. galaxy nucleus: calibrate the concentration index on catalogued variable stars.
    if fcfg.min_ci is not None:
        ci_thr, how = fcfg.min_ci, "set in FunnelConfig"
    else:
        stars = table.loc[table["label"].isin(["Periodic", "Nova/CV"]), "ci"]
        ci_thr, how = calibrate_ci(stars, table["ci"])
    agn_ci = table.loc[table["label"].eq("AGN"), "ci"].dropna()
    log.info("Extended if CI >= %.3f (%s); %d of %d catalogued AGN pass it", ci_thr, how,
             int((agn_ci >= ci_thr).sum()), len(agn_ci))

    # External evidence only for the flare-like sources that could be nuclear.
    flare = flare_like(table, fcfg)
    nuclear = table["nucleus_offset_arcsec"] <= fcfg.nucleus_radius_arcsec
    cand = table[flare & (nuclear | (table["ci"] >= ci_thr))]
    log.info("Funnel: %d flare-like sources; %d of them nuclear or extended", int(flare.sum()), len(cand))
    if len(cand):
        table = table.merge(host_properties(cand, cfg.paths), on="match_id", how="left") \
            .merge(wise_colours(cand, cfg.paths), on="match_id", how="left")
    for c in ("dist_mpc", "stellar_mass_1e10", "wise_w1_w2"):
        if c not in table:
            table[c] = np.nan
    for c in ("glade_quasar", "wise_snr_ok"):
        if c not in table:
            table[c] = False
    tns_csv = cfg.transfer.ztf_root / "tns_public_objects.csv"
    if tns_csv.exists() and len(cand):
        table = table.merge(tns_matches(cand, tns_csv), on="match_id", how="left")
    else:
        if not tns_csv.exists():
            log.warning("No TNS file at %s: known-transient check uses VSX/Asiago only", tns_csv)
        table["tns_name"], table["tns_type"] = None, None

    milli = table["label"].eq("AGN")
    gq = table["glade_quasar"].fillna(False).astype(bool)
    wcol = (table["wise_w1_w2"] >= fcfg.wise_agn_colour) & table["wise_snr_ok"].fillna(False).astype(bool)
    table["known_agn"] = milli | gq | wcol
    table["agn_evidence"] = [", ".join(k for k, v in (("Milliquas", a), ("GLADE+ quasar", b), ("WISE W1-W2", c)) if v)
                             for a, b, c in zip(milli, gq, wcol)]
    tns_type = table["tns_type"].astype("object")
    tns_cls = tns_type.where(tns_type.notna() & ~tns_type.astype(str).str.upper().str.startswith("TDE"))
    known = tns_cls.where(tns_cls.isna(), tns_cls.astype(str) + " (TNS " + table["tns_name"].astype(str) + ")")
    other = table["label"].where(table["label"].notna() & ~milli)
    other = other.where(other.isna(), other.astype(str) + " (" + table["catalog"].astype(str) + ")")
    table["known_class"] = known.fillna(other)

    table = table.merge(crowding(cand, cat, fcfg), on="match_id", how="left")
    table = table.merge(enclosing_galaxy(cand, cfg.paths), on="match_id", how="left")

    # Distances: GLADE+ first; else Cosmicflows-4 for the host galaxy (catalogued nucleus or disk).
    table["dist_source"] = np.where(table["dist_mpc"].notna(), "GLADE+", None)
    host = table["host_pgc"] if "host_pgc" in table else pd.Series(np.nan, index=table.index)
    host = host.where(host.notna(), table["disk_pgc"]) if "disk_pgc" in table else host
    need = table["match_id"].isin(cand["match_id"]) & table["dist_mpc"].isna() & host.notna()
    if need.any():
        cf = cf4_distances(host[need].unique(), cfg.paths).set_index("pgc")
        dm = pd.to_numeric(host[need].map(cf["cf4_dm"]), errors="coerce")
        table["dist_mpc"] = pd.to_numeric(table["dist_mpc"], errors="coerce")
        table["dist_source"] = table["dist_source"].astype(object)
        ok = dm.notna()
        idx = dm.index[ok]
        table.loc[idx, "dist_mpc"] = 10 ** ((dm[ok] - 25) / 5)
        table.loc[idx, "dist_source"] = "Cosmicflows-4 (" + host[idx].map(cf["cf4_method"]).astype(str) + ")"

    lcs = load_lightcurves(lc_df, cand["match_id"])
    ev = [dict(match_id=m, **dict(zip(("flare_mag", "flare_filter"), flare_magnitude(lc, fcfg.max_mag_err))))
          for m, lc in lcs.items()]
    table = table.merge(pd.DataFrame(ev, columns=["match_id", "flare_mag", "flare_filter"]), on="match_id", how="left")
    with np.errstate(invalid="ignore", divide="ignore"):
        table["flare_abs_mag"] = abs_mag(table["flare_mag"], table["dist_mpc"])

    table = verdicts(table, fcfg, ci_thr)
    table.to_parquet(root / "funnel_verdicts.parquet", index=False)
    short = (table["reason"].str.replace(r"\(M = .*", "(M fainter than the limit)", regex=True)
             .str.replace(r"^known AGN \(.*", "known AGN", regex=True)
             .str.replace(r"^known (.*?) \(.*", r"known \1", regex=True))
    summary = (table.assign(reason=short).groupby(["verdict", "check", "reason"]).size().rename("n")
               .reset_index().sort_values(["check", "n"], ascending=[True, False]))
    summary.to_csv(root / "funnel_summary.csv", index=False)
    (root / "funnel_settings.json").write_text(json.dumps(
        dict(ci_threshold=ci_thr, ci_calibration=how, **fcfg.__dict__), indent=2, default=str))
    log.info("Funnel verdicts:\n%s", summary.to_string(index=False))

    # Rank what's left: classifier P(TDE) + template fit, as in `score`.
    surv = table[table["verdict"] == NOT_EXCLUDED]
    plot_dir = cfg.paths.plots / "nuclear"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for old in plot_dir.glob("*.png"):               # never leave an earlier run's plots behind
        old.unlink()
    if surv.empty:
        log.info("No source survives the funnel")
        pd.DataFrame(columns=["rank", "match_id", "score", "p_TDE", "reason"]).to_csv(
            root / "nuclear_candidates.csv", index=False)
        return table
    sl = {m: lcs[m] for m in surv["match_id"]}
    feats = feature_table(list(sl.values()), cfg.prefilter, cfg.n_jobs).rename(columns={"source_id": "match_id"})
    probs = predict_proba(feats, cfg.paths.model)
    probs.insert(0, "match_id", feats["match_id"].to_numpy())
    fits = fit_many(list(sl.values()), cfg)
    dup = [c for c in feats.columns if c in surv.columns and c != "match_id"]
    ranked = surv.merge(probs, on="match_id").merge(fits, on="match_id", how="left") \
        .merge(feats.drop(columns=dup), on="match_id", how="left")
    ranked["near_nucleus"] = True
    ranked = apply_cuts(ranked, None)
    ranked["score"] = combine_scores(ranked, cfg.score, cfg.fit.index_prior_mean, cfg.fit.index_prior_sigma)
    ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    lead = ["rank", "match_id", "score", "p_TDE", "reason", "nuclear_evidence", "flare_abs_mag", "dist_mpc", "dist_source",
            "stellar_mass_1e10", "ci", "crowd_neighbours", "nucleus_offset_arcsec", "wise_w1_w2", "amplitude", "index", "index_err",
            "chi2_red", "passes_cuts", "failed_cuts", "n_good", "ra", "dec"]
    ranked = ranked[[c for c in lead if c in ranked] + [c for c in ranked.columns if c not in lead]]
    ranked.to_csv(root / "nuclear_candidates.csv", index=False)
    log.info("Wrote nuclear_candidates.csv (%d sources not excluded)", len(ranked))

    for _, row in ranked.head(cfg.score.n_plots).iterrows():
        mabs = f"M = {row['flare_abs_mag']:.1f}" if np.isfinite(row["flare_abs_mag"]) else "M unknown"
        sub = f"score {row['score']:.3f} | P(TDE) {row['p_TDE']:.2f} | {mabs} | {row['nuclear_evidence']}"
        plot_candidate(sl[row["match_id"]], fitresult_from_row(row),
                       plot_dir / f"rank{int(row['rank']):03d}_{row['match_id']}.png",
                       title=f"#{int(row['rank'])}  HCV MatchID {row['match_id']}", subtitle=sub)
    return table


# --------------------------------------------------------------------------- 3-5. template fits

def _fit_one(lc: LightCurve, fcfg) -> dict:
    r = TDEFitter(fcfg).fit(lc)
    return {"match_id": lc.source_id, **r.summary()}


def fit_many(lcs: list[LightCurve], cfg: Config) -> pd.DataFrame:
    rows = Parallel(n_jobs=cfg.n_jobs, batch_size=16)(delayed(_fit_one)(lc, cfg.fit) for lc in lcs)
    return pd.DataFrame(rows)


def stage_fit(cfg: Config) -> pd.DataFrame:
    pre = pd.read_parquet(cfg.paths.prefiltered)
    lcs = load_lightcurves(pd.read_parquet(cfg.paths.lightcurves), pre["match_id"])
    fits = fit_many(list(lcs.values()), cfg)
    fits.to_parquet(cfg.paths.fits, index=False)
    log.info("Fitted %d sources", len(fits))
    return fits


def fitresult_from_row(row) -> FitResult:
    offsets = {}
    if isinstance(row.get("offsets"), str) and row["offsets"]:
        for kv in row["offsets"].split(";"):
            k, v = kv.rsplit(":", 1)
            offsets[k] = float(v)
    keep = {k: row[k] for k in FitResult.__dataclass_fields__ if k in row and k != "offsets"}
    return FitResult(**keep, offsets=offsets)


# --------------------------------------------------------------------------- 6-7. simulations

def real_cadences(cfg: Config, max_cadences: int = 20000) -> list[Cadence]:
    lc_df = pd.read_parquet(cfg.paths.lightcurves)
    lc_df = lc_df[lc_df["mag_err"] <= cfg.prefilter.max_mag_err]
    n = lc_df.groupby("match_id").size()
    ids = n[n >= cfg.prefilter.min_points].index.to_numpy()
    rng = np.random.default_rng(cfg.sim.seed)
    if len(ids) > max_cadences:
        ids = rng.choice(ids, max_cadences, replace=False)
    return [Cadence.from_lightcurve(lc) for lc in load_lightcurves(lc_df, ids).values()]


def stage_simulate(cfg: Config) -> pd.DataFrame:
    cads = real_cadences(cfg)
    log.info("Simulating on %d real cadences", len(cads))
    sims = simulate_training_set(cads, cfg.sim, cfg.prefilter, cfg.n_jobs)
    labels = [p["cls"] for _, p in sims]
    log.info("Simulated set: %s", pd.Series(labels).value_counts().to_dict())
    pd.concat([lc.to_frame().assign(label=lab) for (lc, _), lab in zip(sims, labels)]) \
        .to_parquet(cfg.paths.sim_lightcurves, index=False)
    feats = feature_table([lc for lc, _ in sims], cfg.prefilter, cfg.n_jobs)
    feats["label"] = labels
    feats.to_parquet(cfg.paths.training_set, index=False)
    return feats


# --------------------------------------------------------------------------- real labels

def stage_labels(cfg: Config) -> pd.DataFrame:
    """Training set from real HCV sources with catalog labels, topped up with simulations.

    TDEs, and any class with fewer than ``min_real_per_class`` real examples, get simulated
    examples at weight ``sim_weight``; classes with enough real examples train on real data only.
    """
    from .crossmatch import crossmatch

    lab = cfg.labels
    lc_df = pd.read_parquet(cfg.paths.lightcurves)
    good = lc_df[lc_df["mag_err"] <= cfg.prefilter.max_mag_err]
    n = good.groupby("match_id").size()
    ids = set(n[n >= cfg.prefilter.min_points].index)
    cat = pd.read_parquet(cfg.paths.catalog)
    labels = crossmatch(cat[cat["match_id"].isin(ids)], cfg.paths, lab.radius_arcsec)
    labels.to_csv(cfg.paths.root / "real_labels.csv", index=False)

    lcs = load_lightcurves(lc_df, labels["match_id"])
    real = labels[labels["match_id"].isin(lcs.keys())].copy()
    if lab.require_prefilter:
        real = real[[prefilter_evaluate(lcs[m], cfg.prefilter)["passed"] for m in real["match_id"]]]
    real_lcs = []
    for m in real["match_id"]:
        lc = lcs[m]
        lc.source_id = f"hcv{m}"
        real_lcs.append(lc)
    real_feats = feature_table(real_lcs, cfg.prefilter, cfg.n_jobs) if real_lcs else pd.DataFrame()
    if len(real_feats):
        real_feats["label"] = real["label"].to_numpy()
        real_feats["origin"], real_feats["weight"] = "real", 1.0
    counts = real_feats["label"].value_counts() if len(real_feats) else pd.Series(dtype=int)
    log.info("Real labelled training examples: %s", counts.to_dict())

    sim = pd.read_parquet(cfg.paths.training_set)
    topup = [c for c in sim["label"].unique() if c == "TDE" or counts.get(c, 0) < lab.min_real_per_class]
    sim = sim[sim["label"].isin(topup)].assign(origin="sim", weight=lab.sim_weight)
    log.info("Simulated top-up for classes: %s", sorted(topup))
    train_set = pd.concat([real_feats, sim], ignore_index=True)
    train_set.to_parquet(cfg.paths.train_set, index=False)

    sim_lc = pd.read_parquet(cfg.paths.sim_lightcurves)
    frames = [sim_lc[sim_lc["match_id"].isin(set(sim["source_id"]))].drop(columns="label", errors="ignore")]
    frames += [lc.to_frame() for lc in real_lcs]
    pd.concat(frames, ignore_index=True).astype({"match_id": str}).to_parquet(cfg.paths.train_lightcurves, index=False)
    log.info("Training set: %s", train_set.groupby(["label", "origin"]).size().to_dict())
    return train_set


def _training_paths(cfg: Config):
    """Prefer the ZTF transfer set, then the real+sim set, whichever was built; else simulations only."""
    if cfg.paths.transfer_set.exists():
        return cfg.paths.transfer_set, cfg.paths.transfer_lightcurves
    if cfg.paths.train_set.exists():
        return cfg.paths.train_set, cfg.paths.train_lightcurves
    return cfg.paths.training_set, cfg.paths.sim_lightcurves


# --------------------------------------------------------------------------- transfer (ZTF)

def stage_transfer(cfg: Config) -> pd.DataFrame:
    """Training set from labelled ZTF light curves on real HCV cadences (``transfer.py``),
    topped up with simulations for the classes ZTF gives no examples of (AGN, periodic)."""
    from dataclasses import replace

    from .transfer import build_transfer_set, load_ztf_templates

    tcfg = cfg.transfer
    cads = real_cadences(cfg)
    log.info("Resampling ZTF templates onto %d real HCV cadences", len(cads))
    tpls = load_ztf_templates(tcfg, cfg.n_jobs)
    ztf = build_transfer_set(tpls, cads, tcfg, cfg.sim, cfg.prefilter, cfg.n_jobs)
    ztf_feats = feature_table([lc for lc, _ in ztf], cfg.prefilter, cfg.n_jobs)
    ztf_feats["label"] = [p["cls"] for _, p in ztf]
    ztf_feats["group"] = [f"ztf:{p['group']}" for _, p in ztf]
    ztf_feats["origin"], ztf_feats["weight"] = "ztf", 1.0

    frames = [ztf_feats]
    sim_lcs = []
    if tcfg.sim_classes:
        sim_cfg = replace(cfg.sim, classes=tcfg.sim_classes, n_per_class=tcfg.n_per_class)
        sims = simulate_training_set(cads, sim_cfg, cfg.prefilter, cfg.n_jobs)
        sim_lcs = [lc for lc, _ in sims]
        sim_feats = feature_table(sim_lcs, cfg.prefilter, cfg.n_jobs)
        sim_feats["label"] = [p["cls"] for _, p in sims]
        sim_feats["group"] = sim_feats["source_id"].astype(str)     # every simulation is its own group
        sim_feats["origin"], sim_feats["weight"] = "sim", 1.0
        frames.append(sim_feats)
    train_set = pd.concat(frames, ignore_index=True)
    train_set.to_parquet(cfg.paths.transfer_set, index=False)

    lcs = [lc.to_frame() for lc, _ in ztf] + [lc.to_frame() for lc in sim_lcs]
    pd.concat(lcs, ignore_index=True).astype({"match_id": str}).to_parquet(cfg.paths.transfer_lightcurves, index=False)
    per_obj = ztf_feats.groupby("label")["group"].agg(["size", "nunique"])
    log.info("Transfer set: %s", train_set.groupby(["label", "origin"]).size().to_dict())
    log.info("ZTF copies per class (examples / distinct objects):\n%s", per_obj.to_string())
    return train_set


def stage_transfer_eval(cfg: Config) -> dict:
    """How well do real TDEs, seen through HCV cadences, get recognised?

    * transfer model: out-of-fold over folds grouped by ZTF object (no object is in both
      its own training and test folds);
    * simulation-only model: trained on ``sim_features.parquet`` (stage ``simulate``) and
      tested on the same ZTF-based light curves, which it never saw. The gap between the
      two is what replacing the analytic models with real light curves buys.
    Metrics are on the ZTF-based examples only (real light curves; classes balanced by design).
    """
    import json

    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    ts = pd.read_parquet(cfg.paths.transfer_set)
    feat_cols = [c for c in ts.columns if c not in ("source_id", "label", "group", "origin", "weight")]
    classes = sorted(ts["label"].unique())
    yc = ts["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    params = dict(objective="multiclass", n_estimators=400, learning_rate=0.05, num_leaves=31,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                  random_state=cfg.sim.seed, verbose=-1)

    oof = np.full((len(ts), len(classes)), np.nan)
    folds = StratifiedGroupKFold(cfg.transfer.folds, shuffle=True, random_state=cfg.sim.seed)
    for k, (tr, va) in enumerate(folds.split(ts[feat_cols], yc, ts["group"])):
        m = lgb.LGBMClassifier(**params).fit(ts[feat_cols].iloc[tr].astype(float), yc[tr])
        oof[va] = m.predict_proba(ts[feat_cols].iloc[va].astype(float))
        log.info("transfer-eval fold %d/%d done", k + 1, cfg.transfer.folds)

    ztf = (ts["origin"] == "ztf").to_numpy()
    y_tde = (ts["label"] == "TDE").to_numpy().astype(int)

    def summary(p_tde: np.ndarray, rows: np.ndarray) -> dict:
        y, p = y_tde[rows], p_tde[rows]
        grp = ts.loc[rows, "group"].to_numpy()
        per_obj = pd.DataFrame({"y": y, "p": p, "g": grp}).groupby("g").agg(y=("y", "max"), p=("p", "mean"))
        top = np.argsort(-p, kind="stable")[:100]
        return dict(
            n=int(rows.sum()), n_tde=int(y.sum()), base_rate=float(y.mean()),
            average_precision=float(average_precision_score(y, p)),
            roc_auc=float(roc_auc_score(y, p)),
            recall_at_p50=float((p[y == 1] >= 0.5).mean()),
            false_alarm_rate_at_p50=float((p[y == 0] >= 0.5).mean()),
            precision_at_100=float(y[top].mean()),
            per_object_average_precision=float(average_precision_score(per_obj["y"], per_obj["p"])),
            mean_p_tde_on_tdes=float(p[y == 1].mean()), mean_p_tde_on_others=float(p[y == 0].mean()),
        )

    report = {"classes": classes, "transfer": summary(oof[:, classes.index("TDE")], ztf)}
    pred = oof.argmax(1)
    report["transfer"]["confusion"] = pd.crosstab(
        ts.loc[ztf, "label"], pd.Series(np.array(classes)[pred[ztf]], index=ts.index[ztf], name="predicted")
    ).to_dict()

    models = {"transfer": (lgb.LGBMClassifier(**params).fit(ts[feat_cols].astype(float), yc), classes)}
    if cfg.paths.training_set.exists():
        sim = pd.read_parquet(cfg.paths.training_set)
        sim_classes = sorted(sim["label"].unique())
        ys = sim["label"].map({c: i for i, c in enumerate(sim_classes)}).to_numpy()
        m = lgb.LGBMClassifier(**params).fit(sim[feat_cols].astype(float), ys)
        models["simulation_only"] = (m, sim_classes)
        p_sim = m.predict_proba(ts[feat_cols].astype(float))[:, sim_classes.index("TDE")]
        report["simulation_only"] = summary(p_sim, ztf)
    else:
        log.warning("No %s: run `simulate` to compare against the simulation-only model",
                    cfg.paths.training_set.name)

    # The fully real test: HCV sources with catalog classes (stage `labels`). They hold no
    # known TDEs, so this measures false alarms: the share each model calls TDE-like.
    if cfg.paths.train_set.exists():
        lab = pd.read_parquet(cfg.paths.train_set)
        real = lab[lab["origin"] == "real"] if "origin" in lab else lab.iloc[0:0]
        if len(real):
            Xr = real.reindex(columns=feat_cols).astype(float)
            real_hcv = {}
            for name, (m, cls) in models.items():
                p = pd.Series(m.predict_proba(Xr)[:, cls.index("TDE")], index=real.index)
                real_hcv[name] = (p >= 0.5).groupby(real["label"]).mean().to_dict()
                real_hcv[name]["all"] = float((p >= 0.5).mean())
            real_hcv["n_sources"] = real["label"].value_counts().to_dict() | {"all": len(real)}
            report["real_hcv"] = real_hcv
    else:
        log.info("No %s: run `labels` to add the false-alarm check on real labelled HCV sources",
                 cfg.paths.train_set.name)

    out = cfg.paths.root / "transfer_report.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    log.info("Wrote %s", out)
    return report


# --------------------------------------------------------------------------- 8. classifier

def stage_train(cfg: Config) -> dict:
    feats = pd.read_parquet(_training_paths(cfg)[0])
    weights = feats.pop("weight") if "weight" in feats else None
    origin = feats.pop("origin") if "origin" in feats else None
    groups = feats.pop("group") if "group" in feats else None
    return train(feats.drop(columns="label"), feats["label"], cfg.paths.model, cfg.sim.seed,
                 weights=weights, origin=origin, groups=groups)


# --------------------------------------------------------------------------- 9-10. scoring

def combine_scores(df: pd.DataFrame, s: ScoreConfig, index_mean: float, index_sigma: float) -> pd.Series:
    """score = w_c P(TDE) + w_f Q_fit + w_i Q_index, times nucleus bonus / cut penalty.

    Q_index is scaled by how much the data constrained the decay index. The fit has a
    Gaussian prior (index_mean +/- index_sigma), so the share of the result that came from
    the data is 1 - (index_err / index_sigma)^2: 0 when the fit simply returned its prior
    (sparse light curves), which would otherwise score as a perfect TDE-like index.
    """
    p = df["p_TDE"].fillna(0).clip(0, 1)
    q_fit = np.exp(-np.clip(df["chi2_red"] - 1, 0, None) / s.fit_softness).fillna(0)
    q_idx = np.exp(-0.5 * ((df["index"] - index_mean) / index_sigma) ** 2).fillna(0)
    if "index_err" in df:
        info = (1 - (df["index_err"] / index_sigma) ** 2).clip(0, 1).fillna(0)
        q_idx = q_idx * info
    q_fit = q_fit.where(df["success"].fillna(False).astype(bool), 0)
    score = (s.w_classifier * p + s.w_fit * q_fit + s.w_index * q_idx) / (s.w_classifier + s.w_fit + s.w_index)
    if "near_nucleus" in df:
        score = score * np.where(df["near_nucleus"].fillna(False).astype(bool), 1 + s.nucleus_bonus, 1)
    if "passes_cuts" in df and not s.apply_cuts:
        score = score * np.where(df["passes_cuts"], 1, s.cut_penalty)
    return score


def stage_score(cfg: Config, cuts: TDECuts | None = None) -> pd.DataFrame:
    if cuts is None:
        thr = load_thresholds(cfg.paths.root / "optimized_cuts.json")
        if thr is not None:
            log.info("Using optimized cuts from optimized_cuts.json")
            cuts = to_tdecuts(thr)
    pre = pd.read_parquet(cfg.paths.prefiltered)
    fits = pd.read_parquet(cfg.paths.fits)
    lc_df = pd.read_parquet(cfg.paths.lightcurves)
    lcs = load_lightcurves(lc_df, pre["match_id"])
    feats = feature_table(list(lcs.values()), cfg.prefilter, cfg.n_jobs)
    probs = predict_proba(feats, cfg.paths.model)
    feats = pd.concat([feats, probs], axis=1).rename(columns={"source_id": "match_id"})

    pre_cols = ["match_id", "ra", "dec", "filters", "near_nucleus", "host_pgc",
                "host_offset_arcsec", "host_offset_r25", "auto_class", "expert_class"]
    df = (pre[[c for c in pre_cols if c in pre]]
          .merge(fits, on="match_id", how="left")
          .merge(feats, on="match_id", how="left"))
    df = apply_cuts(df, cuts)
    df["score"] = combine_scores(df, cfg.score, cfg.fit.index_prior_mean, cfg.fit.index_prior_sigma)
    if cfg.score.apply_cuts:
        df = df[df["passes_cuts"]]
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    lead = ["rank", "match_id", "score", "p_TDE", "chi2_red", "index", "index_err", "t_peak",
            "t_peak_err", "passes_cuts", "failed_cuts", "near_nucleus", "ra", "dec"]
    df = df[[c for c in lead if c in df] + [c for c in df.columns if c not in lead]]
    df.to_csv(cfg.paths.ranked, index=False)
    log.info("Wrote %s (%d sources)", cfg.paths.ranked, len(df))

    for _, row in df.head(cfg.score.n_plots).iterrows():
        fit = fitresult_from_row(row)
        sub = (f"score {row['score']:.3f} | P(TDE) {row['p_TDE']:.2f} | p = {row['index']:.2f}"
               f" +/- {row['index_err']:.2f} | chi2_red {row['chi2_red']:.2f} | peak MJD {row['t_peak']:.1f}")
        if not row.get("passes_cuts", True):
            sub += f" | failed: {row['failed_cuts']}"
        plot_candidate(lcs[row["match_id"]], fit,
                       cfg.paths.plots / f"rank{int(row['rank']):03d}_{row['match_id']}.png",
                       title=f"#{int(row['rank'])}  HCV MatchID {row['match_id']}", subtitle=sub)
    return df


# --------------------------------------------------------------------------- cut tuning

def sim_table(cfg: Config) -> pd.DataFrame:
    """Simulated features + template fits (fits cached in sim_fits.parquet)."""
    feat_path, lc_path = _training_paths(cfg)
    feats = pd.read_parquet(feat_path).drop(columns=["origin", "weight"], errors="ignore")
    if "group" not in feats:
        feats["group"] = feats["source_id"].astype(str)
    fits_path = cfg.paths.root / {cfg.paths.training_set: "sim_fits.parquet",
                                  cfg.paths.transfer_set: "transfer_fits.parquet"}.get(feat_path, "train_fits.parquet")
    if fits_path.exists():
        fits = pd.read_parquet(fits_path)
    else:
        lcs = load_lightcurves(pd.read_parquet(lc_path), feats["source_id"])
        fits = fit_many([lcs[i] for i in feats["source_id"]], cfg).rename(columns={"match_id": "source_id"})
        fits.to_parquet(fits_path, index=False)
    df = feats.merge(fits, on="source_id")
    df["decline_days"] = 10 ** df["decline_time"] - 1
    return df


def stage_optimize(cfg: Config, target_retention: float = 0.9, restarts: int = 8) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold

    df = sim_table(cfg)
    feature_cols = [c for c in pd.read_parquet(_training_paths(cfg)[0]).columns
                    if c not in ("source_id", "label", "origin", "weight", "group")]
    df["p_TDE"] = oof_tde_probability(df[feature_cols], df["label"], cfg.sim.seed, groups=df["group"])
    # Tune on half, report on the other half; copies of one ZTF object stay in the same half.
    t_idx, h_idx = next(StratifiedGroupKFold(2, shuffle=True, random_state=cfg.sim.seed)
                        .split(df, df["label"], df["group"]))
    tune, hold = df.iloc[t_idx], df.iloc[h_idx]
    thr, hist = optimize_cuts(tune, target_retention=target_retention, restarts=restarts, seed=cfg.sim.seed)
    result = pd.concat([evaluate_thresholds(tune, thr).rename(columns={"survival": "tuning"}),
                        evaluate_thresholds(hold, thr).rename(columns={"survival": "held_out"})], axis=1)
    defaults = evaluate_thresholds(hold, {n: getattr(TDECuts(), n) for n, _, _ in CUT_SPECS
                                          if np.isfinite(getattr(TDECuts(), n))})
    result["held_out_default_cuts"] = defaults["survival"]
    pd.DataFrame(hist).to_csv(cfg.paths.root / "optimize_history.csv", index=False)
    save_thresholds(thr, cfg.paths.root / "optimized_cuts.json",
                    dict(target_retention=target_retention, survival=result.round(4).to_dict()))
    return dict(thresholds=thr, survival=result)


def stage_cuts(cfg: Config, n_per_class: int = 300, cuts: TDECuts | None = None) -> pd.DataFrame:
    """Per-class survival of each cut on simulated light curves (fits a subsample)."""
    feat_path, lc_path = _training_paths(cfg)
    feats = pd.read_parquet(feat_path).drop(columns=["origin", "weight", "group"], errors="ignore")
    sim_lc = pd.read_parquet(lc_path)
    sub = pd.concat([g.sample(min(len(g), n_per_class), random_state=cfg.sim.seed)
                     for _, g in feats.groupby("label")])
    lcs = load_lightcurves(sim_lc, sub["source_id"])
    fits = fit_many([lcs[i] for i in sub["source_id"]], cfg).rename(columns={"match_id": "source_id"})
    df = sub.merge(fits, on="source_id")
    table = cut_efficiency(df, "label", cuts)
    table.to_csv(cfg.paths.root / "cut_efficiency.csv")
    return table
