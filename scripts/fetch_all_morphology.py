"""HSC morphology (concentration index, Kron radius) for every HCV source, for the
evidence-based classification. Sources already measured are reused; the rest are
fetched from MAST in cached, resumable chunks (rerun to resume)."""
import logging
from pathlib import Path
import pandas as pd
from hcv_tde import data
from hcv_tde.config import Paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
paths = Paths(Path("data"))
ids = set(pd.read_parquet(paths.catalog)["match_id"].astype(int))
have = pd.concat([pd.read_parquet(f) for f in ["data/hsc_morphology.parquet",
                                               "data/funnel_noperiodic/hsc_morphology.parquet"]])
todo = ids - set(have["match_id"].astype(int))
logging.info("%d sources, %d already measured, fetching %d", len(ids), len(ids) - len(todo), len(todo))
new = data.download_morphology(paths, todo)
out = pd.concat([have, new]).drop_duplicates("match_id")
out = out[out["match_id"].isin(ids)]
out.to_parquet("data/classify/morphology_all.parquet", index=False)
logging.info("Saved morphology for %d / %d sources", out["match_id"].nunique(), len(ids))
