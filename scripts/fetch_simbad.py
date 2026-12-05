"""SIMBAD objects within 1" of every HCV source (object type, main name), via the Harvard
SIMBAD TAP mirror (the Strasbourg host was unreachable in Nov 2026). Cached per chunk."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyvo
from astropy.table import Table
from astropy.coordinates import SkyCoord

R = 1.0 / 3600
out = Path("data/classify/simbad")
h = pd.read_parquet("data/hcv_catalog.parquet")[["match_id", "ra", "dec"]]
assert h.match_id.max() < 2**31
chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
tap = pyvo.dal.TAPService("https://simbad.harvard.edu/simbad/sim-tap")
q = f"""SELECT u.mid AS match_id, b.main_id, b.otype, b.ra AS s_ra, b.dec AS s_dec, b.rvz_redshift,
  b.sp_type FROM basic b, TAP_UPLOAD.h u
WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', u.hra, u.hdec, {R})) = 1"""
for k in range(0, len(h), chunk):
    f = out / f"simbad_{k:06d}_{chunk}.parquet"
    if f.exists():
        continue
    p = h.iloc[k:k + chunk]
    t = Table({"mid": p.match_id.astype(np.int32).values, "hra": p.ra.values, "hdec": p.dec.values})
    for attempt in range(3):
        try:
            t0 = time.time()
            r = tap.run_sync(q, uploads={"h": t}, timeout=1200).to_table().to_pandas()
            break
        except Exception as e:
            print("retry", k, str(e)[:300], flush=True); time.sleep(30)
    else:
        sys.exit(f"chunk {k} failed")
    for c in r.columns:
        if r[c].dtype == object:
            r[c] = r[c].astype(str)
    r.to_parquet(f, index=False)
    print(f"rows {k}-{k+len(p)}: {len(r)} matches, {time.time()-t0:.0f}s", flush=True)
allr = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("simbad_*.parquet"))], ignore_index=True)
m = h.set_index("match_id").loc[allr.match_id]
allr["sep_arcsec"] = SkyCoord(m.ra.values, m.dec.values, unit="deg").separation(
    SkyCoord(allr.s_ra.values, allr.s_dec.values, unit="deg")).arcsec
allr.to_parquet("data/classify/simbad_matches.parquet", index=False)
print("total", len(allr), "matches for", allr.match_id.nunique(), "sources")
