"""Gaia DR3 counterpart (within 0.5") for every HCV source: astrometry, Gaia's own
star/galaxy/quasar probabilities and variability flag. Uses IRSA's copy of Gaia DR3 (the
ESA archive was rejecting upload joins in Nov 2026). Cached per chunk: rerun to resume."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyvo
from astropy.table import Table

R = 0.5 / 3600
out = Path("data/classify/gaia"); out.mkdir(parents=True, exist_ok=True)
h = pd.read_parquet("data/hcv_catalog.parquet")[["match_id", "ra", "dec"]]
chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
tap = pyvo.dal.TAPService("https://irsa.ipac.caltech.edu/TAP")
q = f"""SELECT u.mid AS match_id, g.source_id, g.ra AS g_ra, g.dec AS g_dec,
  g.phot_g_mean_mag, g.bp_rp, g.parallax, g.parallax_over_error, g.pmra, g.pmdec,
  g.pmra_error, g.pmdec_error, g.ruwe, g.astrometric_params_solved, g.phot_variable_flag,
  g.classprob_dsc_combmod_star AS p_star, g.classprob_dsc_combmod_galaxy AS p_galaxy,
  g.classprob_dsc_combmod_quasar AS p_quasar, g.in_qso_candidates, g.in_galaxy_candidates
FROM gaia_dr3_source g, TAP_UPLOAD.hcv u
WHERE CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.hra, u.hdec, {R})) = 1"""
for k in range(0, len(h), chunk):
    f = out / f"gaia_{k:06d}_{chunk}.parquet"
    if f.exists():
        continue
    p = h.iloc[k:k + chunk]
    t = Table({"mid": p.match_id.astype(np.int64).values, "hra": p.ra.astype(float).values,
               "hdec": p.dec.astype(float).values})
    for attempt in range(3):
        try:
            t0 = time.time()
            job = tap.submit_job(q, uploads={"hcv": t}); job.run(); job.wait(timeout=1800)
            job.raise_if_error()
            r = job.fetch_result().to_table().to_pandas()
            break
        except Exception as e:
            print("retry", k, str(e)[:300], flush=True); time.sleep(30)
    else:
        sys.exit(f"chunk {k} failed")
    r.to_parquet(f, index=False)
    print(f"rows {k}-{k+len(p)}: {len(r)} matches, {time.time()-t0:.0f}s", flush=True)
allr = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("gaia_*.parquet"))], ignore_index=True)
m = h.set_index("match_id").loc[allr.match_id]
from astropy.coordinates import SkyCoord
allr["sep_arcsec"] = SkyCoord(m.ra.values, m.dec.values, unit="deg").separation(
    SkyCoord(allr.g_ra.values, allr.g_dec.values, unit="deg")).arcsec
allr.to_parquet("data/classify/gaia_matches.parquet", index=False)
print("total", len(allr), "matches for", allr.match_id.nunique(), "sources")
