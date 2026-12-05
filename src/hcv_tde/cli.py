"""Command line: ``hcv-tde <stage>`` or ``python -m hcv_tde <stage>``.

Stages: download, nuclei, morphology, funnel, prefilter, fit, simulate, labels, transfer, transfer-eval, train, optimize,
score, cuts, all, demo.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline
from .config import Config, Paths
from .cuts import describe
from .simulator import random_cadence, simulate


def make_demo_data(cfg: Config, n_sources: int = 3000, tde_frac: float = 0.02, seed: int = 0):
    """Fake HCV catalog + light curves (mostly quiet sources, some variables, a few TDEs)."""
    cfg.paths.ensure()
    rng = np.random.default_rng(seed)
    classes = ["TDE", "SNIa", "SNII", "AGN", "Periodic"]
    weights = np.array([tde_frac, 0.05, 0.05, 0.15, 0.25])
    frames, rows = [], []
    for mid in range(1, n_sources + 1):
        cad = random_cadence(rng)
        u = rng.random()
        cls = None if u > weights.sum() else classes[int(np.searchsorted(np.cumsum(weights), u))]
        if cls is None:  # non-variable
            mag = cad.mag + rng.normal(0, cad.err)
            lc_df = pd.DataFrame(dict(filter=cad.filt, mjd=cad.t, mag=mag, mag_err=cad.err))
        else:
            lc, _ = simulate(cls, cad, rng)
            if lc is None:
                continue
            lc_df = lc.to_frame().drop(columns="match_id")
        frames.append(lc_df.assign(match_id=mid))
        rows.append(dict(match_id=mid, ra=rng.uniform(0, 360), dec=rng.uniform(-60, 60),
                         group_id=-1, filters=",".join(sorted(set(lc_df["filter"]))),
                         n_filters=lc_df["filter"].nunique(), auto_class=0, expert_class=0,
                         num_lc=len(lc_df), true_class=cls or "Constant"))
    pd.DataFrame(rows).to_parquet(cfg.paths.catalog, index=False)
    pd.concat(frames)[["match_id", "filter", "mjd", "mag", "mag_err"]] \
        .to_parquet(cfg.paths.lightcurves, index=False)


def _print_optimize(res: dict):
    print("\nOptimized thresholds (None = cut disabled):")
    for k, v in res["thresholds"].items():
        print(f"  {k:24s} {'off' if v is None else f'{v:.4g}'}")
    print("\nSurvival fraction per class (TDE should be high, the rest low):")
    print(res["survival"].round(3).to_string())


def _print_transfer(rep: dict):
    """Side-by-side TDE metrics: transfer model vs simulation-only model."""
    cols = [k for k in ("transfer", "simulation_only") if k in rep]
    rows = ["n", "n_tde", "base_rate", "average_precision", "per_object_average_precision", "precision_at_100",
            "recall_at_p50", "false_alarm_rate_at_p50", "roc_auc"]
    print("\nTDE recognition on real ZTF light curves seen through HCV cadences")
    print("(transfer = out-of-fold, grouped by ZTF object; simulation_only = never saw them):\n")
    print(pd.DataFrame({c: rep[c] for c in cols}).loc[rows].to_string(float_format=lambda v: f"{v:.3f}"))
    if "real_hcv" in rep:
        print("\nReal labelled HCV sources: share given P(TDE) >= 0.5 (false alarms; lower is better):\n")
        print(pd.DataFrame(rep["real_hcv"]).to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nCaveat: these light curves are real, but their HST observation (cadence, filters, noise)")
    print("is simulated. Only real labelled HCV sources are a fully real test.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hcv-tde", description=__doc__)
    ap.add_argument("stage", choices=["download", "nuclei", "morphology", "funnel", "prefilter", "fit", "simulate", "labels",
                                      "transfer", "transfer-eval", "train", "score", "cuts",
                                      "optimize", "all", "demo"])
    ap.add_argument("--target-retention", type=float, default=0.9,
                    help="optimize: minimum fraction of simulated TDEs the cuts must keep")
    ap.add_argument("--restarts", type=int, default=8, help="optimize: random restarts")
    ap.add_argument("--data", default="data", help="data/cache directory")
    ap.add_argument("--source", default="mast", choices=["mast", "vizier"],
                    help="catalog source (light curves always come from MAST)")
    ap.add_argument("--max-pages", type=int, default=None, help="limit MAST pages (for testing)")
    ap.add_argument("--max-sources", type=int, default=None, help="download: only the first N light curves (trial run)")
    ap.add_argument("--n-sim", type=int, default=None, help="simulated light curves per class")
    ap.add_argument("--rise", choices=["gaussian", "exponential", "best"], default=None)
    ap.add_argument("--no-nuclei", action="store_true", help="skip the HyperLEDA nucleus cross-match")
    ap.add_argument("--strict-cuts", action="store_true", help="drop sources failing TDE cuts")
    ap.add_argument("--ztf", default=None, help="transfer: tdeclf data directory (default ztf/data)")
    ap.add_argument("--n-transfer", type=int, default=None, help="transfer: resampled light curves per class")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config(paths=Paths(Path(a.data)), n_jobs=a.jobs)
    if a.n_sim:
        cfg.sim.n_per_class = a.n_sim
    if a.rise:
        cfg.fit.rise = a.rise
    cfg.score.apply_cuts = a.strict_cuts
    if a.ztf:
        cfg.transfer.ztf_root = Path(a.ztf)
    if a.n_transfer:
        cfg.transfer.n_per_class = a.n_transfer
    cfg.paths.ensure()

    stages = {
        "download": lambda: pipeline.stage_download(cfg, a.source, a.max_pages, a.max_sources),
        "nuclei": lambda: pipeline.stage_nuclei(cfg),
        "morphology": lambda: pipeline.stage_morphology(cfg),
        "funnel": lambda: pipeline.stage_funnel(cfg),
        "prefilter": lambda: pipeline.stage_prefilter(cfg, flag_nuclei=not a.no_nuclei),
        "fit": lambda: pipeline.stage_fit(cfg),
        "simulate": lambda: pipeline.stage_simulate(cfg),
        "labels": lambda: pipeline.stage_labels(cfg),
        "transfer": lambda: pipeline.stage_transfer(cfg),
        "transfer-eval": lambda: _print_transfer(pipeline.stage_transfer_eval(cfg)),
        "train": lambda: pipeline.stage_train(cfg),
        "score": lambda: pipeline.stage_score(cfg),
        "cuts": lambda: print(describe(), "\n\nSurvival fraction per simulated class:\n",
                              pipeline.stage_cuts(cfg).to_string()),
        "optimize": lambda: _print_optimize(pipeline.stage_optimize(cfg, a.target_retention, a.restarts)),
    }
    if a.stage == "demo":
        if not a.n_sim:
            cfg.sim.n_per_class = 300
        make_demo_data(cfg)
        order = ["prefilter", "fit", "simulate", "train", "score", "cuts"]
        stages["prefilter"] = lambda: pipeline.stage_prefilter(cfg, flag_nuclei=False)
    elif a.stage == "all":
        order = ["download", "prefilter", "fit", "simulate", "labels", "train", "optimize", "score"]
    else:
        order = [a.stage]
    for s in order:
        logging.info("=== %s ===", s)
        stages[s]()


if __name__ == "__main__":
    main()
