"""Download light curves for the TDE search: the unclassified ALeRCE transient pool plus the
faint-regime TNS test set. Cache-first and resumable: rerun to continue or retry failures.

    python scripts/search_download.py
"""
import logging
from pathlib import Path

import pandas as pd

from tdeclf.config import load_config
from tdeclf.lightcurves import LightCurveStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
cfg = load_config("config.yaml")
pool = pd.read_parquet("data/search/pool_labelled.parquet")
test = pd.read_parquet("data/search/tns_test.parquet")
oids = list(dict.fromkeys(list(test["oid"]) + list(pool.loc[~pool["in_training"], "oid"])))
store = LightCurveStore(cfg.paths.cache_dir, retries=cfg.download.retries)
failed = store.download_all(oids, max_workers=cfg.download.max_workers)
Path("data/search/download_failed.txt").write_text("\n".join(failed))
print(f"done: {len(oids) - len(failed)} of {len(oids)} available, {len(failed)} failed (rerun to retry)")
