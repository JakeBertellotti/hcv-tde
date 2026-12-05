"""Compare the HCV candidate ranking from the transfer model with a simulation-only model.

Run after `train` (transfer set) and `score`, and after `labels` for the known-object check:

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\compare_rankings.py --data data

Both models score the same pre-filtered sources with the same template fits, cuts and score
formula; only P(TDE) differs. Writes data/ranking_comparison.csv and prints:
  * how much the two top-k lists overlap;
  * how many catalogued non-TDEs (VSX / Milliquas / Asiago, from `labels`) each top-k list
    contains: real objects that are definitely not TDEs, so fewer is better.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hcv_tde.classifier import predict_proba, train
from hcv_tde.config import Config, Paths
from hcv_tde.pipeline import combine_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--top", type=int, nargs="+", default=[50, 100, 500])
    a = ap.parse_args()
    cfg = Config(paths=Paths(Path(a.data)))
    root = cfg.paths.root

    ranked = pd.read_csv(cfg.paths.ranked)            # transfer model (stage `score`)
    meta = json.loads(cfg.paths.model.with_suffix(".json").read_text())

    sim_model = root / "lgbm_model_sim.txt"
    if not sim_model.exists():
        sim = pd.read_parquet(cfg.paths.training_set)
        train(sim.drop(columns="label"), sim["label"], sim_model, cfg.sim.seed, log_every=0)
    feats = ranked.reindex(columns=meta["features"])
    sim_df = ranked.copy()
    sim_df["p_TDE"] = predict_proba(feats, sim_model)["p_TDE"].to_numpy()
    sim_df["score"] = combine_scores(sim_df, cfg.score, cfg.fit.index_prior_mean, cfg.fit.index_prior_sigma)
    sim_df = sim_df.sort_values("score", ascending=False).reset_index(drop=True)
    sim_df["rank"] = range(1, len(sim_df) + 1)

    out = ranked[["match_id", "rank", "score", "p_TDE"]].merge(
        sim_df[["match_id", "rank", "score", "p_TDE"]], on="match_id", suffixes=("_transfer", "_sim"))
    labels_path = root / "real_labels.csv"
    if labels_path.exists():
        lab = pd.read_csv(labels_path)[["match_id", "label", "catalog", "catalog_name"]]
        out = out.merge(lab, on="match_id", how="left")
    out = out.sort_values("rank_transfer")
    out.to_csv(root / "ranking_comparison.csv", index=False)

    print(f"{len(out)} pre-filtered sources ranked by both models")
    print(f"Spearman rank correlation: {out['rank_transfer'].corr(out['rank_sim'], method='spearman'):.3f}\n")
    rows = []
    for k in a.top:
        t = out[out["rank_transfer"] <= k]
        s = out[out["rank_sim"] <= k]
        row = {"top_k": k, "overlap": len(set(t["match_id"]) & set(s["match_id"]))}
        if "label" in out:
            row["known_non_TDE_transfer"] = int(t["label"].notna().sum())
            row["known_non_TDE_sim"] = int(s["label"].notna().sum())
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    if "label" in out:
        top = out[out["rank_transfer"] <= max(a.top)]
        print("\nKnown objects in the transfer top", max(a.top), ":", top["label"].value_counts().to_dict())
        print("Known objects in the sim-only top", max(a.top), ":",
              out[out["rank_sim"] <= max(a.top)]["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
