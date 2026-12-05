"""Clean and plot a ZTF forced-photometry (ZFPS) light curve: does the source flare once or repeatedly?

    python -I scripts/zfps_lightcurve.py data/external/zfps/<file>.txt <name>

Quality cuts (ZFPS guide): procstatus 0, infobitssci < 33554432, scisigpix <= 25, seeing <= 4 px.
Fluxes are rescaled to a common zero point (ZP 30) and checked per reference image (rfid): a source
that was bright while a reference was built gets a negative offset in that reference's fluxes, so the
quiet baseline (3-sigma-clipped median of each rfid's epochs)
is reported and subtracted per rfid. Detections: SNR >= 5 after baseline correction.

Writes ztf/data/external/zfps/<name>_clean.csv and ztf/data/plots/<name>_zfps.png, and prints
detections per observing season.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time

path, name = Path(sys.argv[1]), sys.argv[2]
lines = path.read_text().splitlines()
hdr = next(l for l in lines if l.strip().startswith("sindex"))
cols = [c.strip() for c in hdr.split(",")]
rows = [l.split() for l in lines if l.strip() and not l.startswith("#") and not l.strip().startswith("sindex")]
d = pd.DataFrame(rows, columns=cols)
for c in cols:
    if c != "filter":
        d[c] = pd.to_numeric(d[c], errors="coerce")
n0 = len(d)
d = d[(d.procstatus == 0) & (d.infobitssci < 33554432) & (d.scisigpix <= 25) & (d.sciinpseeing <= 4)
      & d.forcediffimflux.notna()].copy()
print(f"{n0} epochs, {len(d)} pass quality cuts")

s = 10 ** (0.4 * (30 - d.zpdiff))
d["f"], d["fe"] = d.forcediffimflux * s, d.forcediffimfluxunc * s          # flux at ZP 30
# per-epoch errors are often underestimated: scale by the reduced chi-square of the quiet epochs
d["mjd"] = d.jd - 2400000.5
d["year"] = Time(d.jd, format="jd").decimalyear

base = []
for (flt, rf), g in d.groupby(["filter", "rfid"]):
    q = g.f[(g.f - g.f.median()).abs() < 3 * 1.4826 * (g.f - g.f.median()).abs().median()]   # clipped
    b = np.median(q) if len(g) >= 10 else 0.0
    sc = max(1.0, np.std((g.f[g.f <= np.percentile(g.f, 75)] - b) / g.fe[g.f <= np.percentile(g.f, 75)]))
    base.append((flt, rf, len(g), b, sc, g.refjdstart.iloc[0], g.refjdend.iloc[0]))
B = pd.DataFrame(base, columns=["filter", "rfid", "n", "baseline", "err_scale", "refjdstart", "refjdend"])
print("\nper reference image (flux at ZP 30; negative baseline = brighter while the reference was built):")
print(B.assign(ref_from=pd.Series(Time(B.refjdstart, format="jd").iso).str[:10],
               ref_to=pd.Series(Time(B.refjdend, format="jd").iso).str[:10])
      .drop(columns=["refjdstart", "refjdend"]).round(2).to_string(index=False))
d = d.merge(B[["filter", "rfid", "baseline", "err_scale"]], on=["filter", "rfid"])
d["fc"] = d.f - d.baseline
d["fce"] = d.fe * d.err_scale
d["snr"] = d.fc / d.fce
d["det"] = d.snr >= 5
d["mag"] = np.where(d.det, 30 - 2.5 * np.log10(d.fc.clip(lower=1e-9)), np.nan)

d["season"] = np.floor(d.year - 0.5).astype(int)     # ZTF seasons for this field straddle new year
print("\ndetections (SNR >= 5) per filter and season:")
t = d.groupby(["season", "filter"]).agg(epochs=("det", "size"), det=("det", "sum"),
                                         peak_mag=("mag", "min"), median_snr=("snr", "median"))
print(t.round(2).to_string())

out = Path("data/external/zfps") / f"{name}_clean.csv"
d[["jd", "mjd", "filter", "rfid", "f", "fe", "baseline", "fc", "fce", "snr", "det", "mag", "diffmaglim",
   "sciinpseeing", "field", "ccdid", "qid"]].to_csv(out, index=False)

COL = {"ZTF_g": "#1baf7a", "ZTF_r": "#e34948", "ZTF_i": "#6250d6"}
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
for flt, g in d.groupby("filter"):
    ax[0].errorbar(g.year, g.fc, g.fce, fmt="o", ms=2.5, lw=0.5, color=COL.get(flt, "k"), alpha=0.7,
                   label=flt.replace("ZTF_", ""))
    ax[1].plot(g.year, g.snr, "o", ms=2, color=COL.get(flt, "k"), alpha=0.7)
ax[0].axhline(0, color="#52514e", lw=0.7)
ax[0].set_ylabel("difference flux (ZP 30), baseline removed")
ax[0].legend(frameon=False)
ax[0].set_title(f"{name}: ZTF forced photometry, {len(d)} good epochs")
ax[1].axhline(5, color="#52514e", lw=0.7, ls="--")
ax[1].axhline(-5, color="#52514e", lw=0.7, ls="--")
ax[1].set_ylabel("SNR")
ax[1].set_xlabel("year")
for a in ax:
    a.grid(color="#e8e7e3", lw=0.5)
Path("data/plots").mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(f"data/plots/{name}_zfps.png", dpi=110)
print(f"\nwrote {out} and data/plots/{name}_zfps.png")
