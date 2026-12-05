"""Check every VSX match by brightness as well as position.

classify_hcv.py matched VSX to HCV sources by position alone (within ~1"). In crowded cluster cores that can
land on a faint neighbour of the catalogued variable: e.g. a V = 16 Mira matched to a V = 23 dwarf. Here each
match is re-checked against the VSX magnitude range.

1. VSX entries (B/vsx/vsx, with max/min magnitudes and passband) are fetched by one cone per HCV group that
   has VSX matches, from the Harvard VizieR mirror; cached in data/external/vsx/vsx_cones.parquet.
2. The Hubble magnitude is converted to the VSX passband (V, I, G, R, B or unfiltered ~ V) from V and V-I
   (cmd_classes.py), or from the single-band magnitude when there is no colour.
3. Verdict per match:
     consistent       Hubble magnitude within the VSX range, +-1.0 mag
     hubble saturated the star is brighter than Hubble's saturation limit, so the check cannot be made
     wrong match      Hubble source > 2 mag fainter than the variable's faintest VSX magnitude and > 0.5"
                      from the VSX position (closer than that it may be the variable, saturated in Hubble:
                      saturated stars read 3-4 mag too faint)
   Check: consistent matches sit 0.14" from VSX (median) and 180 of 190 with a Hubble period share the VSX
   period; wrong matches sit 0.82" away and 1 of 7 shares it.
     uncertain        in between, or no magnitude to compare
   and, for wrong matches, whether another HCV source within 1.5" matches the VSX magnitude.

Writes data/classify/vsx_match_check.csv; build_hcv_catalog.py drops VSX types from wrong matches.
"""
import io
import os
import time
import warnings

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io.votable import parse

SERVER = "vizier.cfa.harvard.edu"
OUT = "data/external/vsx"
os.makedirs(OUT, exist_ok=True)


def viz(params, tries=8):
    p = {"-out.max": "unlimited", "-out.all": "", **params}
    for k in range(tries):
        try:
            r = requests.post(f"https://{SERVER}/viz-bin/votable", data=p, timeout=300)
            if b"<TABLE" in r.content:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return parse(io.BytesIO(r.content)).get_first_table().to_table().to_pandas()
        except Exception as e:
            print("  retry after", type(e).__name__, flush=True)
        time.sleep(1 + k)
    return None


d = pd.read_parquet("data/catalog/hcv_labeled.parquet")
# all original VSX matches (the catalogue itself drops the rejected ones, so take them from the match file)
vm = pd.read_parquet("data/classify/vsx_matches.parquet")[["match_id", "Name", "Type"]]
v = d.drop(columns=["vsx_name", "vsx_type"]).merge(vm.rename(columns={"Name": "vsx_name", "Type": "vsx_type"}),
                                                    on="match_id")

cache = f"{OUT}/vsx_cones.parquet"
if os.path.exists(cache):
    vsx = pd.read_parquet(cache)
else:
    parts, failed = [], []
    groups = v.groupby("group_id")
    for i, (gid, g) in enumerate(groups):
        c = SkyCoord(g.ra.mean() * u.deg, g.dec.mean() * u.deg)
        rad = SkyCoord(g.ra.values * u.deg, g.dec.values * u.deg).separation(c).arcsec.max() + 5
        t = viz({"-source": "B/vsx/vsx", "-c": f"{c.ra.deg:.6f} {c.dec.deg:+.6f}", "-c.eq": "J2000",
                 "-c.rs": f"{rad:.1f}"})
        if t is None:
            failed.append(gid)
        elif len(t):
            parts.append(t.assign(group_id=gid))
        print(f"{i + 1}/{groups.ngroups} group {gid}: radius {rad:.0f}\" -> {0 if t is None else len(t)} VSX",
              flush=True)
    if failed:
        raise SystemExit(f"no answer for groups {failed}; rerun")
    vsx = pd.concat(parts, ignore_index=True)
    for col in vsx.columns:
        if vsx[col].dtype == object:
            vsx[col] = vsx[col].astype(str)
    vsx.to_parquet(cache, index=False)
print("VSX entries fetched:", len(vsx))

# the matched VSX entry for each HCV source (by name)
vsx["Name_s"] = vsx.Name.astype(str).str.strip()
vsx = vsx.drop_duplicates("Name_s")
v["Name_s"] = v.vsx_name.str.strip()
m = v.merge(vsx, on="Name_s", how="left", suffixes=("", "_vsx"))
print("matches with VSX magnitudes:", m["max"].notna().sum(), "of", len(m))


def band(n):
    n = str(n).strip()
    if n in ("V", "Vj"):
        return "V"
    if n.startswith("I"):
        return "I"
    if n == "G":
        return "G"
    if n.startswith("R") or n == "r":
        return "R"
    if n.startswith("B") or n == "g":
        return "B"
    return "V"          # clear / CV / unfiltered


m["vsx_band"] = m.n_max.map(band)
vi = m.V_I
gv = -0.01746 + 0.008092 * vi - 0.2810 * vi ** 2 + 0.03655 * vi ** 3          # G - V
pred = {"V": m.V_mag, "I": m.V_mag - vi, "G": m.V_mag + gv, "R": m.V_mag - 0.55 * vi, "B": m.V_mag + 0.9 * vi}
m["hubble_mag"] = np.select([m.vsx_band == b for b in pred], [pred[b] for b in pred], np.nan)
m.loc[m.hubble_mag.isna(), "hubble_mag"] = m.M_single + m.distance_modulus            # one filter only (rough)
hi = pd.to_numeric(m["max"], errors="coerce")                   # brightest
lo = pd.to_numeric(m["min"], errors="coerce")
amp_flag = (m["f_min"].astype(str).str.strip() == "Y") | (pd.to_numeric(m["min"], errors="coerce") < hi)  # min given as amplitude
lo = np.where(amp_flag, hi + lo, lo)
lo = pd.Series(lo, index=m.index).fillna(hi + 1.0)
m["vsx_bright"], m["vsx_faint"] = hi, lo
m["dmag"] = m.hubble_mag - m.vsx_faint                # > 0: Hubble source fainter than the variable ever is

sep = m.match_id.map(pd.read_parquet("data/classify/vsx_matches.parquet").set_index("match_id").sep_arcsec)
m["vsx_sep_arcsec"] = sep
m["verdict"] = np.select(
    [m.saturated.fillna(False), m.hubble_mag.isna() | hi.isna(), (m.dmag > 2.0) & (sep > 0.5),
     (m.hubble_mag >= hi - 1.0) & (m.dmag <= 1.0)],
    ["hubble saturated", "uncertain", "wrong match", "consistent"], "uncertain")

# for wrong matches: is another HCV source within 1.5" of the VSX position as bright as the variable?
allc = SkyCoord(d.ra.values * u.deg, d.dec.values * u.deg)
ra_v = pd.to_numeric(m.RAJ2000, errors="coerce")
de_v = pd.to_numeric(m.DEJ2000, errors="coerce")
alt = []
for i, r in m.iterrows():
    if r.verdict != "wrong match" or not np.isfinite(ra_v[i]):
        alt.append(None)
        continue
    sep = SkyCoord(ra_v[i] * u.deg, de_v[i] * u.deg).separation(allc).arcsec
    near = d[(sep < 1.5) & (d.match_id != r.match_id).values]
    near = near[(near.V_mag - r.vsx_faint < 1.0) & (near.V_mag > r.vsx_bright - 1.5)]
    alt.append(near.match_id.iloc[0] if len(near) else None)
m["better_match_id"] = alt

cols = ["match_id", "vsx_name", "vsx_type", "target", "n_neighbours_5as", "vsx_band", "vsx_bright", "vsx_faint",
        "hubble_mag", "dmag", "vsx_sep_arcsec", "saturated", "verdict", "better_match_id", "type_cmd_conflict", "cmd_class"]
m[cols].to_csv("data/classify/vsx_match_check.csv", index=False)
print("\nverdicts:", m.verdict.value_counts().to_dict())
print("\nby crowding:")
print(pd.crosstab(m.n_neighbours_5as >= 5, m.verdict).rename(index={True: "crowded (>=5 within 5\")",
                                                                    False: "uncrowded"}).to_string())
print("\ntype-CMD conflicts (VSX):", pd.crosstab(m.type_cmd_conflict, m.verdict).to_string())
print("\nwrong matches by field:", m[m.verdict == "wrong match"].target.value_counts().head(10).to_dict())
print("wrong matches with a better HCV source nearby:", m.better_match_id.notna().sum())
print(m[m.verdict == "wrong match"][["vsx_name", "vsx_type", "vsx_band", "vsx_bright", "vsx_faint", "hubble_mag",
                                       "cmd_class"]].head(12).to_string())
