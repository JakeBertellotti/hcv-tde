"""Fetch real Rubin light curves from Fink (public API, batched and paced, cached):
extragalactic transients (cadences + search candidates) and objects with a TNS counterpart
(the fully real labelled test).

    python scripts/rubin_fetch.py
"""
import logging
from pathlib import Path

from tdeclf.rubin import fetch_objects, fetch_sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
out = Path("data/rubin")
cache = Path("data/cache/fink")
START, STOP = "2026-02-24", "2026-10-25"

objs = fetch_objects(["extragalactic_lt20mag_candidate", "sn_near_galaxy_candidate", "most_likely_sn"],
                     START, STOP, 4000, cache)
tns = fetch_objects(["in_tns"], START, STOP, 6000, cache)
out.mkdir(parents=True, exist_ok=True)
objs.to_parquet(out / "extragalactic_objects.parquet", index=False)
tns.to_parquet(out / "tns_objects.parquet", index=False)
ids = set(objs["diaObjectId"]) | set(tns["diaObjectId"])
logging.info("Fink objects: %d extragalactic, %d with a TNS counterpart, %d unique", len(objs), len(tns), len(ids))
src = fetch_sources(ids, cache)
src.to_parquet(out / "sources.parquet", index=False)
n = src.groupby("diaObjectId").size()
logging.info("Sources: %d detections for %d objects; median %d per object; bands %s",
             len(src), len(n), int(n.median()), src["band"].value_counts().to_dict())
