"""Field type for each HCV group (Hubble pointing), from its target names and position.
Writes data/classify/group_fields.csv."""
import re
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

g = pd.read_csv("data/classify/group_targets.csv")
names = (g["all_targets"].fillna("") + ";" + g["target"].fillna("")).str.upper()

RULES = [  # (field type, regex on target names); first match wins
    ("Magellanic Clouds", r"30-DOR|LMC|SMC|NGC-?346|NGC-?1856|LH95|NGC-?2090"),
    ("Local Group galaxy", r"M31|NGC224|ANDROMEDA|M33|IC10|PEG|NGC-?0?185\b|NGC-?0?147\b|WLM|LEO-?A|LEOA|TUCANA|IC-?1613"
                           r"|CETUS|LEO-I|LEO-II|LEOII|LEOP|LEO-T|DDO210|SAGITTARIUS-DWARF|LGS3|PISCES|URSA-MINOR"
                           r"|ERIDANUS|CANES-VENATICI|CVN|SCL-DE1|COMA-BERENICES|SGR-DSPH|ESO-356-SC|ESO410|ESO294"),
    ("Milky Way globular cluster", r"OMEGA|NGC-?5139|NGC-?104|47TUC|NGC-?6397|N6397|NGC-?2808|\bM-?5\b|NGC-5904|NGC-?6752"
                                   r"|NGC-?1851|NGC-?6388|NGC-?6544|M-80|NGC-?6093|NGC-?6440|\bM-?4\b|M4-|NGC-?6121|NGC-?6101"
                                   r"|NGC-?6441|NGC-?6171|NGC-?7099|NGC-?6624|NGC-?6681"),
    ("Milky Way field / cluster", r"SWEEPS|BULGE|MW-NSC|SAKURAI|WESTERLUND|CAS-A|V838|NGC-?6611|LUHMAN|VY2-2|NGC-?6791|\bLOW\b"),
    ("Deep field / galaxy cluster", r"GOODS|COSMOS|EGS|UDS|HDF|SA22|MACS|ABELL|ACO-|SPT|RXJ|IDCS|XMM44|MOO|SPARCS|ISCS|CLG-"
                                    r"|CLH12|GDDS|FIELD-1|A1689|LOK4596|SMACS|HI-LAT|CLASS0218|GRB|VIRGO-ICFIELD"),
    ("Nearby galaxy", r"M101|NGC|\bN\d{3,4}|SN-?20|SN-?19|M87|VCC|U9391|ANTENNAE|IZW18|2MASX|ESO444"),
]
POS = [  # leftovers ("ANY", "LIST-1", ...) by position: (type, ra, dec, radius deg)
    ("Magellanic Clouds", 80.9, -69.75, 6), ("Magellanic Clouds", 13.2, -72.8, 3.5),
    ("Local Group galaxy", 10.68, 41.27, 4), ("Local Group galaxy", 23.46, 30.66, 1),
    ("Local Group galaxy", 9.9, 48.4, 0.3), ("Local Group galaxy", 16.1, 2.2, 0.3),
    ("Milky Way globular cluster", 322.49, 12.17, 0.3),   # M15
    ("Milky Way globular cluster", 259.28, 43.14, 0.3),   # M92
    ("Milky Way globular cluster", 283.76, -30.48, 1.5),  # M54 / Sgr dSph core region
    ("Milky Way globular cluster", 280.80, -32.29, 0.3),  # NGC 6681
    ("Nearby galaxy", 148.97, 69.68, 0.3),                # M82
    ("Local Group galaxy", 352.15, 14.74, 0.2),           # Pegasus dIrr
    ("Local Group galaxy", 19.12, 33.42, 0.2),            # Andromeda II
    ("Nearby galaxy", 195.42, 27.79, 0.2),                # NGC 4921
    ("Nearby galaxy", 35.64, 42.35, 0.2),                 # NGC 891
    ("Nearby galaxy", 190.00, -11.62, 0.3),               # M104 (Sombrero)
    ("Deep field / galaxy cluster", 334.4, 0.2, 0.5),     # SA22
]
c = SkyCoord(g.ra.values, g.dec.values, unit="deg")
ftype = []
for i, n in enumerate(names):
    t = next((k for k, rx in RULES if re.search(rx, n)), None)
    if t is None:
        for k, ra, dec, rad in POS:
            if c[i].separation(SkyCoord(ra, dec, unit="deg")).deg < rad:
                t = k; break
    if t is None:
        t = "Milky Way field / cluster" if abs(c[i].galactic.b.deg) < 15 else "unknown"
    ftype.append(t)
g["field_type"] = ftype
g["gal_b"] = c.galactic.b.deg.round(1)
g.to_csv("data/classify/group_fields.csv", index=False)
print(g.groupby("field_type").agg(groups=("group_id", "size"), sources=("n_sources", "sum")).sort_values("sources", ascending=False))
print(g[g.field_type == "unknown"][["target", "all_targets", "n_sources", "ra", "dec", "gal_b"]].to_string())
