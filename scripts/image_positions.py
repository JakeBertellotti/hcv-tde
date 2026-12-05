r"""Where does each Hubble image put the object? RA/Dec of the object in every image of a profile-movie bundle.

    .\.venv\Scripts\python.exe -I scripts\image_positions.py "<bundle>\obj06_100769890" [more folders ...]

For every fits_<filter>/*.fits in the folder, the object's position in that image is the centre of the cyan
circle in the matching .reg file (the position the movie's cut goes through, registered across the frames of
that filter), converted to RA/Dec with that image's own header WCS. The spread of these points shows how well
the images' coordinates agree with each other and with the HCV catalogue position.

Writes <folder>/image_positions.csv and <folder>/image_positions.png (offsets from the HCV position, arcsec).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

REPO = Path(__file__).resolve().parents[1]
HOSTS = pd.read_parquet(REPO / "data" / "classify" / "hcv_hosts.parquet").set_index("match_id")
INSTR = {"ACS_WFC": ("ACS/WFC", "#2a78d6", "o"), "WFC3_IR": ("WFC3/IR", "#eb6834", "s"),
         "WFC3_UVIS": ("WFC3/UVIS", "#1baf7a", "D"), "WFPC2": ("WFPC2", "#eda100", "^")}

for folder in map(Path, sys.argv[1:]):
    obj = int(folder.name.split("_")[1])
    ra0, dec0 = float(HOSTS.loc[obj, "ra"]), float(HOSTS.loc[obj, "dec"])
    rows = []
    for f in sorted(folder.glob("fits_*/*.fits")):
        reg = f.with_suffix(".reg")
        m = re.search(r"circle\(([\d.]+),([\d.]+),", reg.read_text()) if reg.exists() else None
        if not m:
            continue
        x, y = float(m.group(1)) - 1, float(m.group(2)) - 1          # region files are 1-based
        h = fits.getheader(f)
        sky = WCS(h).pixel_to_world(x, y)
        band = f.parent.name.replace("fits_", "")
        inst = next(k for k in INSTR if band.startswith(k))
        rows.append(dict(image=f.stem.split("_", 4)[-1], band=band, instrument=INSTR[inst][0], date=h.get("OBSDATE"),
                         magaper2=h.get("MAGAPER2"), ra=sky.ra.deg, dec=sky.dec.deg,
                         dra_arcsec=(sky.ra.deg - ra0) * np.cos(np.radians(dec0)) * 3600,
                         ddec_arcsec=(sky.dec.deg - dec0) * 3600))
    t = pd.DataFrame(rows)
    t.to_csv(folder / "image_positions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.axhline(0, color="#d6d5d0", lw=0.8, zorder=0); ax.axvline(0, color="#d6d5d0", lw=0.8, zorder=0)
    for inst, (name, col, mk) in INSTR.items():
        g = t[t.instrument == name]
        if len(g):
            ax.scatter(g.dra_arcsec, g.ddec_arcsec, s=46, marker=mk, color=col, edgecolor="white", lw=1.2,
                       label=f"{name} ({len(g)} images)", zorder=3)
    ax.scatter([0], [0], s=160, marker="+", color="#1a1a19", lw=2, zorder=4, label="HCV catalogue position")
    lim = max(1.0, np.ceil(np.nanmax(np.abs(t[["dra_arcsec", "ddec_arcsec"]].values)) * 2 + 0.5) / 2)
    ax.set_xlim(lim, -lim)                                            # east to the left, as on the sky
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("ΔRA cos δ (arcsec, east ←)", color="#52514e")
    ax.set_ylabel("ΔDec (arcsec, north ↑)", color="#52514e")
    ax.set_title(f"HCV {obj}: object position in each Hubble image\n"
                 f"relative to RA {ra0:.6f}, Dec {dec0:+.6f}", loc="left", fontsize=10)
    ax.grid(color="#eeede9", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "image_positions.png", dpi=130)
    print(obj, len(t), "images; median offset by instrument (arcsec):")
    print(t.groupby("instrument")[["dra_arcsec", "ddec_arcsec"]].median().round(2).to_string())
