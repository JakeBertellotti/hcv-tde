"""Re-check the HCV conclusion against the classifier: score every flare-like HCV source
with the trained model and report why the most TDE-like ones were ruled out.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\recheck_classifier.py --data data

If the highest-scoring Hubble light curves are stars in crowded fields or nearby galaxies,
the funnel's conclusion doesn't depend on the model. Point-like sources in isolated fields
are the funnel's blind spot (a transient can outshine a faint host), so they are listed for
inspection. Writes data/hcv_recheck.csv and data/hcv_recheck_pointlike.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hcv_tde.classifier import feature_table, predict_proba
from hcv_tde.config import Config, Paths
from hcv_tde.crossmatch import enclosing_galaxy
from hcv_tde.funnel import FunnelConfig, flare_like
from hcv_tde.pipeline import crowding, load_lightcurves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args()
    cfg = Config(paths=Paths(Path(a.data)))
    root = cfg.paths.root

    v = pd.read_parquet(root / "funnel_verdicts.parquet")
    ids = v.loc[flare_like(v, FunnelConfig()), "match_id"]
    lcs = load_lightcurves(pd.read_parquet(cfg.paths.lightcurves), ids)
    f = feature_table(list(lcs.values()), cfg.prefilter)
    s = pd.DataFrame({"match_id": f["source_id"], "p_tde": predict_proba(f, cfg.paths.model)["p_TDE"].to_numpy()})
    s = s.merge(v[["match_id", "verdict", "reason"]], on="match_id").sort_values("p_tde", ascending=False)
    s.to_csv(root / "hcv_recheck.csv", index=False)
    print(f"flare-like HCV sources scored: {len(s)}; P(TDE) >= 0.5: {int((s.p_tde >= 0.5).sum())}")

    short = (s["reason"].str.replace(r"crowded field \(\d+ HCV.*", "crowded field (dense stellar field)", regex=True)
             .str.replace(r"off-nucleus inside .*", "off-nucleus inside a nearby galaxy disk", regex=True)
             .str.replace(r"flare too faint.*", "too faint for a TDE at its distance", regex=True))
    print(f"\nWhy the {a.top} most TDE-like HCV light curves were ruled out:")
    print(short.head(a.top).value_counts().to_string())

    cat = pd.read_parquet(cfg.paths.catalog)
    pts = s.head(a.top)
    pts = pts[pts["reason"].str.startswith("point-like")].merge(cat[["match_id", "ra", "dec"]], on="match_id")
    e = pts.merge(crowding(pts, cat, FunnelConfig()), on="match_id").merge(
        enclosing_galaxy(pts, cfg.paths), on="match_id", how="left")
    e["setting"] = np.where(e["crowded"], "crowded field",
                            np.where(e["disk_name"].notna(), "inside a nearby galaxy disk", "isolated field"))
    e.to_csv(root / "hcv_recheck_pointlike.csv", index=False)
    print("\nPoint-like ones by setting:")
    print(e["setting"].value_counts().to_string())
    iso = e[e["setting"] == "isolated field"]
    if len(iso):
        print("\nIsolated point-like sources to inspect by eye (the funnel's blind spot):")
        print(iso[["match_id", "p_tde", "ra", "dec", "gal_lat"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
