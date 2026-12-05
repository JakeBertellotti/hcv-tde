"""Re-run the funnel without the periodicity check (check 3).

Lomb-Scargle on a handful of clumped epochs almost always finds a strong 'period', so check 3
rejected 1,141 sources that otherwise pass every single-flare check (e.g. HCV 67315167, a
nuclear flare in a COSMOS galaxy). Check 4 (one peak, then fading) still removes repeat variables.

    python scripts/recheck_periodic.py

Fetches HSC morphology for the newly flare-like sources, then runs the funnel with
max_ls_power > 1. The original outputs are kept in data/funnel_v1_backup/; this run writes
data/funnel_noperiodic/ and restores the originals in data/.
"""
import logging
import shutil
from pathlib import Path

import pandas as pd

from hcv_tde import data, pipeline
from hcv_tde.config import Config, Paths
from hcv_tde.funnel import FunnelConfig, flare_like

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
cfg = Config(paths=Paths(Path("data")))
root = cfg.paths.root
backup, out = root / "funnel_v1_backup", root / "funnel_noperiodic"
OUTPUTS = ["funnel_verdicts.parquet", "funnel_summary.csv", "funnel_settings.json", "nuclear_candidates.csv"]
out.mkdir(exist_ok=True)

fcfg = FunnelConfig(max_mag_err=cfg.prefilter.max_mag_err, max_ls_power=1.01)
checks = pd.read_parquet(root / "lightcurve_checks.parquet")
morph_path = backup / "hsc_morphology.parquet"
morph = pd.read_parquet(morph_path)
new = sorted(set(checks.loc[flare_like(checks, fcfg), "match_id"]) - set(morph["match_id"]))
logging.info("Fetching HSC morphology for %d newly flare-like sources", len(new))
morph = pd.concat([morph, data.download_morphology(cfg.paths, new)], ignore_index=True).drop_duplicates("match_id")
morph.to_parquet(root / "hsc_morphology.parquet", index=False)

try:
    pipeline.stage_funnel(cfg, fcfg)
    for f in OUTPUTS:
        shutil.copy(root / f, out / f)
    shutil.copy(root / "hsc_morphology.parquet", out / "hsc_morphology.parquet")
finally:
    for f in OUTPUTS + ["hsc_morphology.parquet"]:
        shutil.copy(backup / f, root / f)
