"""Distance modulus and reddening for each HCV group (Hubble pointing), for the colour-magnitude layer.

  Globular clusters   distance from Harris (2010 edition, VizieR VII/202): DM = 5 log10(Rsun / 10 pc)
  Galaxies            true distance modulus mu0 from the table below: approximate literature values
                      (Cepheid / TRGB / RR Lyrae distances), good to ~0.1-0.3 mag, enough for the
                      coarse classes used here
  Bulge (SWEEPS etc.) 8.2 kpc; foreground disk stars in these fields get bulge distances too
  Reddening E(B-V)    Schlafly & Finkbeiner (2011) dust map at the group centre (IRSA DUST service),
                      except where the map is unreliable (inside M31, the Magellanic Clouds, IC 10, the
                      bulge, Westerlund 2), which use the overrides in the table. Internal reddening in
                      distant galaxies is not included.

Groups with generic target names (ANY, LIST-1, ...) take the values of the nearest named group of the same
field type within a field-type radius. Groups without a match get no distance (colour-only classes).

Writes data/classify/group_distances.csv. Run with -I.
"""
import io
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse
import astropy.units as u

C = "data/classify"
DUST = "data/external/dust"
os.makedirs(DUST, exist_ok=True)

# regex on target, name, mu0, E(B-V) override (None -> dust map), population
GALAXIES = [
    # Local Group
    (r"^(M31|NGC224)", "M31", 24.45, 0.10, "mixed"),
    (r"^IC10", "IC 10", 24.50, 0.78, "young"),
    (r"PEG-GALAXY|PEGASUS", "Pegasus dIrr", 24.82, None, "mixed"),
    (r"WLM", "WLM", 24.93, None, "mixed"),
    (r"^LEOA", "Leo A", 24.51, None, "mixed"),
    (r"^TUCANA$", "Tucana", 24.74, None, "old"),
    (r"^ANDROMEDA-I$", "And I", 24.36, None, "old"),
    (r"^ANDROMEDA-II$", "And II", 24.07, None, "old"),
    (r"^ANDROMEDA-III$", "And III", 24.37, None, "old"),
    (r"^ANDROMEDA-XV$", "And XV", 24.42, None, "old"),
    (r"^ANDROMEDA-XVI$", "And XVI", 23.60, None, "old"),
    (r"^ANDROMEDA-XXVIII$", "And XXVIII", 24.43, None, "old"),
    (r"^IC1613", "IC 1613", 24.39, None, "mixed"),
    (r"^CETUS$", "Cetus", 24.46, None, "old"),
    (r"^NGC147$", "NGC 147", 24.15, None, "old"),
    (r"^NGC185$", "NGC 185", 23.95, None, "old"),
    (r"^LEO-I$", "Leo I", 22.02, None, "old"),
    (r"^LEO-II$", "Leo II", 21.84, None, "old"),
    (r"^LEO-T$", "Leo T", 23.10, None, "mixed"),
    (r"^LEOP$", "Leo P", 26.19, None, "young"),
    (r"^DDO210$", "DDO 210 (Aquarius)", 24.95, None, "mixed"),
    (r"SAGITTARIUS-DWARF-IRR", "Sagittarius dIrr", 25.14, None, "mixed"),
    (r"^LGS3$", "LGS 3", 24.27, None, "mixed"),
    (r"^URSA-MINOR$", "Ursa Minor", 19.40, None, "old"),
    (r"^CANES-VENATICI-II$", "CVn II", 21.02, None, "old"),
    (r"^ERIDANUS-II$", "Eridanus II", 22.80, None, "old"),
    (r"^SGR-DSPH", "Sagittarius dSph", 17.10, None, "old"),
    (r"^ESO410-005$", "ESO 410-005", 26.40, None, "mixed"),
    (r"^ESO294-010$", "ESO 294-010", 26.40, None, "mixed"),
    (r"^SCL-DE1$", "Sculptor dE1", 28.10, None, "old"),
    # Magellanic Clouds
    (r"^30-DOR$", "LMC (30 Doradus)", 18.48, 0.35, "young"),
    (r"^(LMC|NGC-1856|NGC2090|LH95)", "LMC", 18.48, 0.10, "mixed"),
    (r"^(NGC346|SMC)", "SMC", 18.96, 0.08, "mixed"),
    # Milky Way fields with a known distance
    (r"^SWEEPS", "Galactic bulge (Baade's window)", 14.57, 0.50, "old"),
    (r"^CL-WESTERLUND-2$", "Westerlund 2", 13.10, 1.70, "young"),
    (r"^NGC-6791$", "NGC 6791", 13.07, 0.15, "old"),
    # nearby galaxies (mostly SH0ES Cepheid hosts); at these distances Hubble sees only supergiants
    (r"^M101", "M101", 29.14, None, "young"), (r"^NGC4258", "NGC 4258", 29.40, None, "young"),
    (r"^N1559$", "NGC 1559", 31.49, None, "young"), (r"^NGC2442$", "NGC 2442", 31.45, None, "young"),
    (r"^SN-2012Z$", "NGC 1309", 32.52, None, "young"), (r"^M87$", "M87", 31.08, None, "old"),
    (r"^NGC3384", "NGC 3384", 30.03, None, "old"), (r"^NGC3972$", "NGC 3972", 31.64, None, "young"),
    (r"^NGC-5584", "NGC 5584", 31.79, None, "young"), (r"^N1448$", "NGC 1448", 31.30, None, "young"),
    (r"^N7250$", "NGC 7250", 31.50, None, "young"), (r"^N5917", "NGC 5917", 32.27, None, "young"),
    (r"^SN2008S$", "NGC 6946", 29.40, None, "young"), (r"^NGC3370$", "NGC 3370", 32.07, None, "young"),
    (r"^N3447$", "NGC 3447", 31.90, None, "young"), (r"^NGC-4151$", "NGC 4151", 31.30, None, "mixed"),
    (r"^N4424$", "NGC 4424", 31.00, None, "young"), (r"^N1015$", "NGC 1015", 32.60, None, "young"),
    (r"^NGC-3021$", "NGC 3021", 32.40, None, "young"), (r"^NGC4565", "NGC 4565", 30.40, None, "mixed"),
    (r"^NGC7331$", "NGC 7331", 30.80, None, "young"), (r"^NGC4496A", "NGC 4496A", 30.90, None, "young"),
    (r"^NGC2403", "NGC 2403", 27.50, None, "young"), (r"^NGC4321$", "NGC 4321", 31.00, None, "young"),
    (r"^NGC1637$", "NGC 1637", 30.30, None, "young"), (r"^NGC4603", "NGC 4603", 32.60, None, "young"),
    (r"^NGC4921", "NGC 4921", 34.80, None, "mixed"), (r"^IZW18$", "I Zw 18", 31.30, None, "young"),
    (r"^NGC4535$", "NGC 4535", 31.00, None, "young"), (r"^NGC4414$", "NGC 4414", 31.20, None, "young"),
    (r"^U9391$", "UGC 9391", 32.90, None, "young"), (r"^NGC4548$", "NGC 4548", 31.00, None, "young"),
    (r"^NGC3351$", "NGC 3351", 30.00, None, "young"), (r"^NGC925$", "NGC 925", 29.80, None, "young"),
    (r"^NGC3198$", "NGC 3198", 30.70, None, "young"), (r"^NGC3377", "NGC 3377", 30.20, None, "old"),
]
# globular-cluster target -> Harris ID
GC_ALIAS = {"OMEGACEN": "NGC 5139", "M5": "NGC 5904", "M-4": "NGC 6121", "M4-4-CORE-RADII": "NGC 6121",
            "M-80": "NGC 6093", "NGC-6171-M-107": "NGC 6171", "NGC-6441-OFF": "NGC 6441"}
GENERIC = re.compile(r"^(ANY|LIST-1|LOW|HIGH-GALACTIC-LATITUDE)$")
INHERIT_DEG = {"Local Group galaxy": 1.5, "Magellanic Clouds": 10.0, "Milky Way globular cluster": 0.3,
               "Nearby galaxy": 0.3, "Milky Way field / cluster": 0.5}


def viz(src):
    for k in range(8):
        r = requests.post("https://vizier.cfa.harvard.edu/viz-bin/votable",
                          data={"-source": src, "-out.max": "unlimited", "-out.all": ""}, timeout=120)
        if b"<TABLE" in r.content:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return parse(io.BytesIO(r.content)).get_first_table().to_table().to_pandas()
        time.sleep(1 + k)
    raise RuntimeError(src)


def sandf(ra, dec):
    for k in range(4):
        try:
            r = requests.get("https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust",
                             params={"locstr": f"{ra:.5f} {dec:.5f} equ j2000", "regSize": "2.0"}, timeout=60)
            m = re.search(r"<refPixelValueSandF>\s*([\d.]+)", r.text)
            if m:
                return float(m.group(1))
        except requests.RequestException:
            pass
        time.sleep(2 + k)
    return np.nan


h = pd.read_parquet(f"{C}/hcv_classes.parquet", columns=["group_id", "ra", "dec", "field_type", "target"])
g = h.groupby("group_id").agg(ra=("ra", "median"), dec=("dec", "median"), field_type=("field_type", "first"),
                              target=("target", "first")).reset_index()
harris_path = "data/external/harris_gc.parquet"
if os.path.exists(harris_path):
    hz = pd.read_parquet(harris_path)
else:
    hz = viz("VII/202/catalog")
    hz.to_parquet(harris_path, index=False)
hz["ID"] = hz.ID.astype(str).str.strip()
hz["key"] = hz.ID.str.replace(" ", "").str.upper()

rows = []
for r in g.itertuples():
    t = str(r.target).upper()
    rec = dict(group_id=r.group_id, ref_name=None, dm=np.nan, ebv=np.nan, ebv_source=None, population=None,
               how="none")
    gcid = GC_ALIAS.get(t)
    if gcid is None:
        m = re.match(r"^NGC-?(\d+)", t)
        if m and ("NGC" + m.group(1)) in set(hz.key):
            gcid = "NGC " + m.group(1)
    if gcid is not None and gcid.replace(" ", "") in set(hz.key):
        row = hz[hz.key == gcid.replace(" ", "")].iloc[0]
        rec.update(ref_name=row.ID, dm=5 * np.log10(float(row.Rsun) * 100), population="old", how="name",
                   dm_source="Harris (2010) distance")
    else:
        for rx, name, mu, ebv, pop in GALAXIES:
            if re.search(rx, t):
                rec.update(ref_name=name, dm=mu, population=pop, how="name", dm_source="literature value (table)")
                if ebv is not None:
                    rec.update(ebv=ebv, ebv_source="override (table)")
                break
    rows.append(rec)
d = g.merge(pd.DataFrame(rows), on="group_id")

# generic target names inherit from the nearest named group of the same field type
named = d[d.how == "name"]
for i in d.index[(d.how == "none") & d.target.astype(str).str.upper().str.match(GENERIC)]:
    ft = d.at[i, "field_type"]
    cand = named[named.field_type == ft]
    if not len(cand) or ft not in INHERIT_DEG:
        continue
    sep = SkyCoord(d.at[i, "ra"] * u.deg, d.at[i, "dec"] * u.deg).separation(
        SkyCoord(cand.ra.values * u.deg, cand.dec.values * u.deg)).deg
    j = int(np.argmin(sep))
    if sep[j] <= INHERIT_DEG[ft]:
        src = cand.iloc[j]
        for c in ["ref_name", "dm", "ebv", "ebv_source", "population", "dm_source"]:
            d.at[i, c] = src[c]
        d.at[i, "how"] = f"inherited ({sep[j]:.2f} deg from group {src.group_id})"
        if src.ref_name == "LMC (30 Doradus)" and sep[j] > 0.2:     # 30 Dor's dust is local to 30 Dor
            d.at[i, "ref_name"], d.at[i, "ebv"] = "LMC", 0.10

# any group still without a distance whose centre lies within 0.2 deg of a Harris globular cluster
hc = SkyCoord(hz.RAJ2000.astype(str).values, hz.DEJ2000.astype(str).values, unit=(u.hourangle, u.deg))
for i in d.index[d.dm.isna()]:
    sep = SkyCoord(d.at[i, "ra"] * u.deg, d.at[i, "dec"] * u.deg).separation(hc).deg
    j = int(np.argmin(sep))
    if sep[j] <= 0.2:
        d.at[i, "ref_name"], d.at[i, "population"] = hz.ID.iloc[j], "old"
        d.at[i, "dm"] = 5 * np.log10(float(hz.Rsun.iloc[j]) * 100)
        d.at[i, "dm_source"] = "Harris (2010) distance"
        d.at[i, "how"] = f"position ({sep[j] * 60:.1f} arcmin from {hz.ID.iloc[j]})"

# reddening from the dust map where there is no override
dust_path = f"{DUST}/sandf_groups.csv"
cache = pd.read_csv(dust_path).dropna() if os.path.exists(dust_path) else pd.DataFrame(columns=["group_id", "ebv_sf"])
need = d[d.dm.notna() & d.ebv.isna() & ~d.group_id.isin(cache.group_id)]
new = [{"group_id": r.group_id, "ebv_sf": sandf(r.ra, r.dec)} for r in need.itertuples()]
if new:
    cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
    cache.to_csv(dust_path, index=False)
d = d.merge(cache, on="group_id", how="left")
fill = d.dm.notna() & d.ebv.isna()
d.loc[fill, "ebv"] = d.ebv_sf[fill].astype(float)
d.loc[fill, "ebv_source"] = "Schlafly & Finkbeiner 2011 (IRSA)"

d.drop(columns="ebv_sf").to_csv(f"{C}/group_distances.csv", index=False)
n = h.groupby("group_id").size().rename("n_sources")
d = d.merge(n, on="group_id")
print("groups with a distance:", int(d.dm.notna().sum()), "of", len(d),
      "| sources covered:", int(d.n_sources[d.dm.notna()].sum()), "of", int(d.n_sources.sum()))
print(d.groupby("field_type").apply(lambda x: pd.Series({"groups": len(x), "with_dm": x.dm.notna().sum(),
      "sources_with_dm": x.n_sources[x.dm.notna()].sum(), "sources": x.n_sources.sum()})).to_string())
print(d[d.dm.isna()].sort_values("n_sources", ascending=False)[["target", "field_type", "n_sources"]].head(15).to_string())
print(d[d.dm.notna()].sort_values("n_sources", ascending=False)[["target", "ref_name", "dm", "ebv", "how", "n_sources"]]
      .head(25).round(2).to_string())

