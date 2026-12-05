"""Pipeline entry point.

    tdeclf labels     BTS CSV + TNS TDEs -> work/labels.parquet
    tdeclf download   ALeRCE light curves -> cache_dir/<oid>.parquet
    tdeclf features   model fits -> work/features.parquet
    tdeclf train      nested CV for each model -> output/oof_<model>.parquet
    tdeclf report     metrics, confusion matrices, PR curves, false-positive plots
    tdeclf all        everything above in order
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, ensure_dirs, load_config

log = logging.getLogger("tdeclf")
MODELS = ["lgbm", "mlp", "transformer"]


def _work(cfg: Config, name: str) -> Path:
    return Path(cfg.paths.work_dir) / name


def _out(cfg: Config) -> Path:
    return Path(cfg.paths.output_dir)


def _store(cfg: Config):
    from .lightcurves import LightCurveStore
    return LightCurveStore(cfg.paths.cache_dir, retries=cfg.download.retries)


def _feature_kwargs(cfg: Config) -> dict:
    f = cfg.features
    return {"min_points": f.min_points_per_band, "color_window": f.color_pair_window_days,
            "slope_window": f.color_slope_window_days, "t0_fixed": f.decay_t0_days}


def cmd_labels(cfg: Config, args) -> None:
    from .labels import add_repeat_negatives, build_labels, load_bts, load_tns
    client = None
    if cfg.labels.alerce_cone_fallback:
        from alerce.core import Alerce
        client = Alerce()
    tns_path = Path(cfg.paths.tns_csv)
    if tns_path.is_file():
        tns = load_tns(tns_path)
    else:
        log.warning("TNS file %s not found: labels come from BTS only", tns_path)
        tns = pd.DataFrame(columns=["tns_name", "ra", "dec", "tns_type", "ztf_ids"])
        client = None
    labels = build_labels(
        load_bts(cfg.paths.bts_csv), tns,
        match_radius_arcsec=cfg.labels.match_radius_arcsec,
        conflict_policy=cfg.labels.conflict_policy,
        drop_unclassified=cfg.labels.drop_unclassified,
        alerce_client=client,
    )
    if cfg.labels.get("repeat_negatives", True) and tns_path.is_file():
        labels = add_repeat_negatives(labels, load_tns(tns_path, tde_only=False))
    labels.to_parquet(_work(cfg, "labels.parquet"), index=False)
    print(f"{len(labels)} objects, {labels['is_tde'].sum()} TDEs -> {_work(cfg, 'labels.parquet')}")


def cmd_download(cfg: Config, args) -> None:
    labels = pd.read_parquet(_work(cfg, "labels.parquet"))
    failed = _store(cfg).download_all(labels["oid"].tolist(), max_workers=cfg.download.max_workers)
    if failed:
        print(f"{len(failed)} downloads failed; rerun `tdeclf download` to retry them")


def cmd_features(cfg: Config, args) -> None:
    from .features import build_feature_table
    labels = pd.read_parquet(_work(cfg, "labels.parquet"))
    lcs = _store(cfg).load_many(labels["oid"])
    table = build_feature_table(labels, lcs, **_feature_kwargs(cfg))
    table.to_parquet(_work(cfg, "features.parquet"), index=False)
    print(f"features for {len(table)} objects -> {_work(cfg, 'features.parquet')}")


def _load_dataset(cfg: Config, with_sequences: bool):
    from .dataset import build_dataset
    table = pd.read_parquet(_work(cfg, "features.parquet"))
    lcs = _store(cfg).load_many(table["oid"]) if with_sequences else None
    return build_dataset(table, lcs, max_peak_mag=cfg.dataset.max_peak_mag,
                         min_detections=cfg.dataset.min_detections, group_by=cfg.cv.group_by)


def cmd_train(cfg: Config, args) -> None:
    from .cv import nested_cv
    from .models import get_spec
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    models = args.models or MODELS
    data = _load_dataset(cfg, with_sequences="transformer" in models)
    for name in models:
        res = nested_cv(get_spec(name, cfg), data, n_splits=cfg.cv.n_splits,
                        inner_splits=cfg.cv.inner_splits, n_trials=cfg.optuna[f"{name}_trials"],
                        seed=cfg.cv.seed, checkpoint_dir=_out(cfg), only_folds=args.folds)
        if np.isnan(res.oof).any():
            missing = sorted(set(range(cfg.cv.n_splits)) - set(res.fold[res.fold >= 0].tolist()))
            print(f"{name}: folds {[m + 1 for m in missing]} not finished yet; "
                  f"OOF predictions are written once every fold has a checkpoint")
            continue
        oof = data.table[["oid", "is_tde"]].assign(score=res.oof, fold=res.fold, threshold=res.threshold)
        oof.to_parquet(_out(cfg) / f"oof_{name}.parquet", index=False)
        with open(_out(cfg) / f"best_params_{name}.json", "w") as f:
            json.dump({"inner_ap": res.inner_scores, "params": res.best_params}, f, indent=2)
        for ck in _out(cfg).glob(f"cv_checkpoint_{name}_fold*.json"):
            ck.unlink()  # complete: the next train run starts fresh
        print(f"{name}: OOF predictions -> {_out(cfg) / f'oof_{name}.parquet'}")


def cmd_report(cfg: Config, args) -> None:
    from .metrics import classification_report
    from .plots import plot_confusion, plot_pr_curves, plot_top_false_positives

    out = _out(cfg)
    table = pd.read_parquet(_work(cfg, "features.parquet")).set_index("oid")
    k = cfg.report.precision_at_k
    reports, scores, y = {}, {}, None
    lcs = None

    for name in args.models or MODELS:
        path = out / f"oof_{name}.parquet"
        if not path.exists():
            log.warning("no OOF predictions for %s; skipping", name)
            continue
        oof = pd.read_parquet(path)
        y = oof["is_tde"].astype(int).to_numpy()
        s = oof["score"].to_numpy()
        scores[name] = s
        # cv.threshold: "tuned" uses each fold's inner-CV F1-optimal cut; a number fixes it.
        thr = oof["threshold"].to_numpy() if cfg.cv.threshold == "tuned" else float(cfg.cv.threshold)
        rep = classification_report(y, s, threshold=thr, k=k)
        rep["per_fold_average_precision"] = _per_fold_ap(oof)
        reports[name] = rep
        label = "tuned t" if cfg.cv.threshold == "tuned" else f"t={thr}"
        plot_confusion(rep["confusion_matrix"], f"{name} ({label})", out / f"confusion_{name}.png")

        if lcs is None:
            lcs = _store(cfg).load_many(oof["oid"])
        fps = plot_top_false_positives(table.loc[oof["oid"]].reset_index(), s, lcs,
                                       out / "false_positives" / name, name,
                                       n=cfg.report.n_false_positive_plots, **_feature_kwargs(cfg))
        fps.to_csv(out / f"top_false_positives_{name}.csv", index=False)

    if not reports:
        raise SystemExit("nothing to report; run `tdeclf train` first")
    plot_pr_curves(y, scores, out / "pr_curves.png")
    with open(out / "metrics.json", "w") as f:
        json.dump(reports, f, indent=2)
    _print_summary(reports, k)


def _per_fold_ap(oof: pd.DataFrame) -> list[float]:
    from sklearn.metrics import average_precision_score
    return [float(average_precision_score(g["is_tde"], g["score"])) if g["is_tde"].any() else float("nan")
            for _, g in oof.groupby("fold")]


def _print_summary(reports: dict, k: int) -> None:
    cols = ["precision", "recall", f"precision_at_{k}", "average_precision", "roc_auc"]
    df = pd.DataFrame(reports).T
    print(df[cols].astype(float).round(3).to_string())
    for name, r in reports.items():
        cm = r["confusion_matrix"]
        print(f"{name:12s} TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}  "
              f"AP per fold: {np.round(r['per_fold_average_precision'], 3).tolist()}")


def cmd_all(cfg: Config, args) -> None:
    for step in (cmd_labels, cmd_download, cmd_features, cmd_train, cmd_report):
        step(cfg, args)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="tdeclf", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["labels", "download", "features", "train", "report", "all"])
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("-m", "--models", nargs="+", choices=MODELS, help="subset of models (default: all)")
    p.add_argument("--folds", nargs="+", type=lambda s: int(s) - 1, metavar="K",
                   help="train only these outer folds (1-based), e.g. one per parallel process")
    p.add_argument("--threads", type=int, help="torch CPU threads for this process")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    globals()[f"cmd_{args.command}"](cfg, args)


if __name__ == "__main__":
    main()
