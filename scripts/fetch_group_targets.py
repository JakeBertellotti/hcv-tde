"""Hubble target name and proposal for each HCV group (field), from one representative
source per group (HSC image records). Cached: rerun to resume."""
import time
from pathlib import Path
import pandas as pd
from astroquery.mast import Catalogs

out = Path("data/classify/group_targets.csv")
h = pd.read_parquet("data/hcv_catalog.parquet")
rep = h.groupby("group_id").agg(match_id=("match_id", "first"), n_sources=("match_id", "size"),
                                ra=("ra", "median"), dec=("dec", "median")).reset_index()
done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["group_id"])
rows = done.to_dict("records")
for r in rep[~rep.group_id.isin(done.group_id)].itertuples():
    for attempt in range(3):
        try:
            t = Catalogs.query_hsc_matchid(int(r.match_id), version=3).to_pandas()
            break
        except Exception as e:
            print("retry", r.group_id, e); time.sleep(5)
    else:
        continue
    tn = t["TargetName"].value_counts()
    rows.append(dict(group_id=r.group_id, match_id=r.match_id, n_sources=r.n_sources, ra=r.ra, dec=r.dec,
                     target=tn.index[0] if len(tn) else "", all_targets=";".join(tn.index[:5]),
                     prop_ids=";".join(map(str, t["PropID"].value_counts().index[:5])),
                     instruments=";".join(t["Instrument"].value_counts().index)))
    pd.DataFrame(rows).to_csv(out, index=False)
print(len(rows), "groups")
