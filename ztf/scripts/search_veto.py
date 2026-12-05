"""Add the AGN veto (Milliquas + WISE colour) to the TDE search, measure its effect on the
honest faint-regime test, and write the vetted candidate list.

    python scripts/search_veto.py        (after scripts/search_rank.py)
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from tdeclf.metrics import precision_at_k
from tdeclf.search import agn_flags

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("veto")
out = Path("data/search")
cache = Path("data/cache/vizier")
rep = json.loads((out / "test_report.json").read_text())
thr = rep["threshold"]

# Test set: coordinates from the TNS file.
test = pd.read_parquet(out / "test_scores.parquet")
tns = pd.read_csv("data/tns_public_objects.csv", skiprows=1, low_memory=False, usecols=["name", "ra", "declination"])
test = test.merge(tns.rename(columns={"declination": "dec"}), on="name", how="left")
test = test.merge(agn_flags(test, cache), on="oid", how="left")


def metrics(df):
    y, p = df["tde"].astype(int).to_numpy(), df["p_tde"].to_numpy()
    sel = p >= thr
    return dict(n=int(len(df)), n_tde=int(y.sum()), average_precision=float(average_precision_score(y, p)),
                precision_at_20=precision_at_k(y, p, 20), precision_at_50=precision_at_k(y, p, 50),
                recall_at_threshold=float((p[y == 1] >= thr).mean()), false_alarms_at_threshold=int((sel & (y == 0)).sum()),
                precision_at_threshold=float(y[sel].mean()) if sel.any() else float("nan"))


kept = test[~test["known_agn"]]
veto = {
    "before_veto": metrics(test), "after_veto": metrics(kept),
    "tdes_removed_by_veto": test.loc[test["known_agn"] & test["tde"], "name"].tolist(),
    "removed_by_type": test.loc[test["known_agn"], "type"].value_counts().head(8).to_dict(),
    "remaining_false_alarm_types": kept.loc[(kept["p_tde"] >= thr) & ~kept["tde"], "type"].value_counts().to_dict(),
}
(out / "veto_report.json").write_text(json.dumps(veto, indent=2))
log.info("Veto on the faint test:\n%s", json.dumps({k: veto[k] for k in ("before_veto", "after_veto")}, indent=1))

# Candidates: veto the unclassified pool.
cand = pd.read_csv(out / "candidates.csv")
cand = cand.merge(agn_flags(cand, cache), on="oid", how="left")
cand["shortlist"] = cand["above_threshold"] & cand["nuclear"] & ~cand["known_agn"]
cand.to_csv(out / "candidates_vetted.csv", index=False)
short = cand[cand["shortlist"]]
short.to_csv(out / "shortlist.csv", index=False)
log.info("Candidates above threshold: %d; known AGN among them: %d; shortlist (nuclear, not AGN): %d, "
         "of which ALeRCE also tops as TDE: %d", int(cand["above_threshold"].sum()),
         int((cand["above_threshold"] & cand["known_agn"]).sum()), len(short), int(short["alerce_top_tde"].sum()))
