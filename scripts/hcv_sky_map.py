r"""Sky map of the whole HCV: where on the sky its 81,816 sources (in 239 Hubble field groups) lie.

    .\.venv\Scripts\python.exe -I scripts\hcv_sky_map.py

Reads data/catalog/hcv_labeled.parquet. Writes
  data/plots/hcv_sky_map.png         all-sky (Mollweide, RA/Dec): one circle per field group, area ~ number of
                                     HCV sources, colour = field type; the Galactic plane drawn for reference
  data/plots/hcv_sky_sources.png     every source as a point, coloured by field type
  data/catalog/hcv_field_groups.csv  per group: centre RA/Dec, target, field type, number of sources by class
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

REPO = Path(__file__).resolve().parents[1]
d = pd.read_parquet(REPO / "data" / "catalog" / "hcv_labeled.parquet")
ORDER = ["Milky Way field / cluster", "Milky Way globular cluster", "Local Group galaxy", "Magellanic Clouds",
         "Nearby galaxy", "Deep field / galaxy cluster", "unknown"]
COL = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))

g = d.groupby("group_id").agg(ra=("ra", "median"), dec=("dec", "median"), n=("match_id", "size"),
                              target=("target", lambda s: s.mode().iat[0] if s.notna().any() else ""),
                              field_type=("field_type", lambda s: s.mode().iat[0]))
cls = d.pivot_table(index="group_id", columns="object_class", values="match_id", aggfunc="size", fill_value=0)
g = g.join(cls.add_prefix("n_"))
gal = SkyCoord(g.ra.values * u.deg, g.dec.values * u.deg).galactic
g["l"], g["b"] = gal.l.deg.round(3), gal.b.deg.round(3)
g.sort_values("n", ascending=False).to_csv(REPO / "data" / "catalog" / "hcv_field_groups.csv")


def to_moll(ra, dec):
    x = -np.radians(((np.asarray(ra) + 180) % 360) - 180)       # RA increases to the left, 0h at centre
    return x, np.radians(np.asarray(dec))


def frame(ax, title):
    ax.grid(color="#e8e7e3", lw=0.6)
    ax.set_xticks(np.radians(np.arange(-150, 181, 30)))
    ax.set_xticklabels(["10h", "8h", "6h", "4h", "2h", "0h", "22h", "20h", "18h", "16h", "14h", ""], color="#7a7974", fontsize=7)
    ax.tick_params(axis="y", labelcolor="#7a7974", labelsize=7)
    l = np.linspace(0, 360, 721)
    gp = SkyCoord(l * u.deg, np.zeros_like(l) * u.deg, frame="galactic").icrs
    x, y = to_moll(gp.ra.deg, gp.dec.deg)
    br = np.where(np.abs(np.diff(x)) > np.pi)[0] + 1              # split where the line wraps around
    for xs, ys in zip(np.split(x, br), np.split(y, br)):
        ax.plot(xs, ys, color="#b5b4ae", lw=1, ls="--", zorder=1)
    ax.set_title(title, loc="left", fontsize=10, pad=22)


fig = plt.figure(figsize=(12, 6.6))
ax = fig.add_subplot(111, projection="mollweide")
frame(ax, f"Hubble Catalog of Variables: {len(d):,} sources in {len(g)} field groups "
          "(circle area ~ number of sources; dashed: Galactic plane)")
for ft in ORDER:
    s = g[g.field_type == ft]
    if len(s):
        x, y = to_moll(s.ra, s.dec)
        ax.scatter(x, y, s=8 + 900 * np.sqrt(s.n / g.n.max()), color=COL[ft], alpha=0.75, edgecolor="white",
                   lw=1.0, zorder=3, label=f"{ft}: {s.n.sum():,} sources, {len(s)} groups")
named = g[~g.target.isin(["ANY", "", "HIGH-GALACTIC-LATITUDE"])].sort_values("n", ascending=False)
named = named.drop_duplicates("target").head(10)
for _, r in named.iterrows():                                     # name the biggest fields
    x, y = to_moll(r.ra, r.dec)
    ax.annotate(str(r.target)[:22], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=7,
                color="#3d3c39", zorder=4)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8, markerscale=0.6)
fig.subplots_adjust(top=0.90, bottom=0.14)
fig.savefig(REPO / "data" / "plots" / "hcv_sky_map.png", dpi=140)

fig = plt.figure(figsize=(12, 6.6))
ax = fig.add_subplot(111, projection="mollweide")
frame(ax, f"Every HCV source ({len(d):,}), coloured by field type")
for ft in ORDER:
    s = d[d.field_type == ft]
    if len(s):
        x, y = to_moll(s.ra, s.dec)
        ax.scatter(x, y, s=4, color=COL[ft], alpha=0.6, lw=0, zorder=3, label=f"{ft} ({len(s):,})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False, fontsize=8, markerscale=3)
fig.subplots_adjust(top=0.90, bottom=0.12)
fig.savefig(REPO / "data" / "plots" / "hcv_sky_sources.png", dpi=140)
print(g.field_type.value_counts().to_dict())
print(g.nlargest(10, "n")[["target", "field_type", "n", "ra", "dec"]].to_string())
