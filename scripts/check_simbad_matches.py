"""Check SIMBAD matches by brightness as well as position (the SIMBAD counterpart of check_vsx_matches.py).

fetch_simbad.py matched SIMBAD objects within 1" by position only. For every source whose type comes from
SIMBAD, its SIMBAD magnitudes (flux table: V, I, G, R, B) are fetched in one upload query to the Harvard SIMBAD
TAP mirror (cached in data/external/simbad/simbad_fluxes.parquet) and compared with the Hubble magnitude in the
same band:
  consistent       |Hubble - SIMBAD| <= 1.0 mag (1.5 for a catalogued variable: SIMBAD lists one epoch)
  hubble saturated the source is flagged saturated, so the check cannot be made
  wrong match      Hubble source > 2 mag fainter than SIMBAD says, and > 0.5" from the SIMBAD position
  uncertain        anything else, or no SIMBAD magnitude
Writes data/classify/simbad_match_check.csv; build_hcv_catalog.py drops SIMBAD types from wrong matches.
"""
import os
import time

import numpy as np
import pandas as pd
import pyvo
from astropy.table import Table

OUT = "data/external/simbad"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet("data/catalog/hcv_labeled.parquet")
sm = pd.read_parquet("data/classify/simbad_matches.parquet")
s = d[d.simbad_name.notna()][["match_id", "simbad_name", "simbad_type", "type_source", "object_type", "V_mag", "V_I",
                              "M_single", "distance_modulus", "saturated", "n_neighbours_5as", "target",
                              "cmd_class", "type_cmd_conflict"]]
s = s.merge(sm[["match_id", "main_id", "sep_arcsec"]].rename(columns={"main_id": "simbad_name"}),
            on=["match_id", "simbad_name"], how="left").drop_duplicates("match_id")

cache = f"{OUT}/simbad_fluxes.parquet"
if os.path.exists(cache):
    fl = pd.read_parquet(cache)
else:
    tap = pyvo.dal.TAPService("https://simbad.harvard.edu/simbad/sim-tap")
    names = s.simbad_name.dropna().unique()
    up = Table({"nm": names.astype(str)})
    q = """SELECT b.main_id, f.filter, f.flux FROM basic b JOIN flux f ON f.oidref = b.oid
           JOIN TAP_UPLOAD.n u ON b.main_id = u.nm WHERE f.filter IN ('V', 'I', 'G', 'R', 'B')"""
    for attempt in range(4):
        try:
            fl = tap.run_sync(q, uploads={"n": up}, timeout=1200).to_table().to_pandas()
            break
        except Exception as e:
            print("retry:", str(e)[:200], flush=True)
            time.sleep(20)
    else:
        raise SystemExit("SIMBAD TAP query failed")
    for c in fl.columns:
        if fl[c].dtype == object:
            fl[c] = fl[c].astype(str)
    fl.to_parquet(cache, index=False)
print("SIMBAD magnitudes for", fl.main_id.nunique(), "of", s.simbad_name.nunique(), "objects")

w = fl.pivot_table(index="main_id", columns="filter", values="flux", aggfunc="first")
s = s.merge(w, left_on="simbad_name", right_index=True, how="left")
vi = s.V_I
gv = -0.01746 + 0.008092 * vi - 0.2810 * vi ** 2 + 0.03655 * vi ** 3            # G - V
pairs = [("V", s.V_mag), ("I", s.V_mag - vi), ("G", s.V_mag + gv), ("R", s.V_mag - 0.55 * vi),
         ("B", s.V_mag + 0.9 * vi)]
s["simbad_band"], s["simbad_mag"], s["hubble_mag"] = None, np.nan, np.nan
for b, hub in pairs:                                   # first band with both magnitudes, in this order
    if b not in s:
        continue
    ok = s.simbad_band.isna() & s[b].notna() & hub.notna()
    s.loc[ok, "simbad_band"] = b
    s.loc[ok, "simbad_mag"] = s.loc[ok, b].astype(float)
    s.loc[ok, "hubble_mag"] = hub[ok]
s["simbad_mag"] = pd.to_numeric(s.simbad_mag)
s["dmag"] = s.hubble_mag - s.simbad_mag
var = s.object_type.isin(["RR Lyrae", "Cepheid", "eclipsing binary", "long-period / Mira", "CV / nova",
                          "other variable (catalogued)", "X-ray binary", "delta Scuti / SX Phe"])
tol = np.where(var, 1.5, 1.0)
s["verdict"] = np.select(
    [s.saturated.fillna(False), s.dmag.isna(), (s.dmag > 2.0) & (s.sep_arcsec > 0.5), s.dmag.abs() <= tol],
    ["hubble saturated", "uncertain", "wrong match", "consistent"], "uncertain")

cols = ["match_id", "simbad_name", "simbad_type", "type_source", "object_type", "target", "n_neighbours_5as",
        "sep_arcsec", "simbad_band", "simbad_mag", "hubble_mag", "dmag", "saturated", "verdict",
        "type_cmd_conflict", "cmd_class"]
s[cols].to_csv("data/classify/simbad_match_check.csv", index=False)
typed = s[s.type_source.eq("SIMBAD")]
print("\nall SIMBAD matches:", s.verdict.value_counts().to_dict())
print("SIMBAD-typed stars:", typed.verdict.value_counts().to_dict())
print("\nmedian separation by verdict:", s.groupby("verdict").sep_arcsec.median().round(2).to_dict())
print("type-CMD conflicts:", typed[typed.type_cmd_conflict].verdict.value_counts().to_dict())
print("wrong matches by field:", s[s.verdict == "wrong match"].target.value_counts().head(8).to_dict())
print(s[s.verdict == "wrong match"][["simbad_name", "simbad_type", "simbad_band", "simbad_mag", "hubble_mag",
                                     "sep_arcsec", "cmd_class"]].head(10).to_string())
