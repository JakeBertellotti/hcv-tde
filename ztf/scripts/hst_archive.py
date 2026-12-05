"""Did Hubble ever observe our TDE candidates or the confirmed TDEs? Query the MAST archive
for HST observations at each position, to find host-galaxy images sharp enough to measure
how close each transient is to the true nucleus (our strongest TDE signal).

    python scripts/hst_archive.py

Writes data/search/hst_archive.csv: one row per (object, HST observation) within 10".
"""
import logging
import time
from pathlib import Path

import pandas as pd
from astroquery.mast import Observations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hst")
out = Path("data/search")

short = pd.read_csv(out / "shortlist.csv")[["oid", "ra", "dec", "tier", "p_tde"]].assign(kind="ZTF candidate")
lab = pd.read_parquet("data/work/labels.parquet")
tdes = lab[lab["is_tde"]][["oid", "ra", "dec"]].assign(kind="confirmed TDE", tier="", p_tde=float("nan"))
targets = pd.concat([short, tdes], ignore_index=True)
# Rubin candidates are left out: with early-survey light curves that list isn't meaningful yet.

rows = []
for i, r in enumerate(targets.itertuples(), 1):
    for attempt in range(3):
        try:
            obs = Observations.query_criteria(coordinates=f"{r.ra} {r.dec}", radius="10 arcsec",
                                              obs_collection="HST", dataproduct_type="image")
            break
        except Exception as e:                    # MAST hiccup: wait and retry
            log.warning("MAST query failed for %s (%s); retrying", r.oid, e)
            time.sleep(10 * (attempt + 1))
    else:
        continue
    for o in obs:
        rows.append(dict(oid=r.oid, kind=r.kind, tier=r.tier, p_tde=r.p_tde, instrument=str(o["instrument_name"]),
                         filters=str(o["filters"]), date_mjd=float(o["t_min"]), exptime=float(o["t_exptime"]),
                         target=str(o["target_name"]), obs_id=str(o["obs_id"])))
    if i % 20 == 0:
        log.info("Queried %d / %d positions", i, len(targets))
    time.sleep(0.5)

res = pd.DataFrame(rows)
res.to_csv(out / "hst_archive.csv", index=False)
summary = (res.groupby(["kind", "oid"]).agg(n_obs=("obs_id", "nunique"), instruments=("instrument", lambda s: ",".join(sorted(set(s)))))
           .reset_index() if len(res) else pd.DataFrame())
log.info("Positions with HST imaging: %s", summary.groupby("kind").size().to_dict() if len(summary) else "none")
if len(summary):
    print(summary.to_string(index=False))
