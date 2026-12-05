"""Colour-magnitude classes for HCV sources: where each star sits in the colour-magnitude diagram.

Photometry: median magnitude per filter (data/classify/filter_mags.parquet; HSC magnitudes, AB system).
  Converted to Vega with the ACS/WFC AB-Vega offsets (used for WFC3 and WFPC2 too; differences are a few
  hundredths), then to Johnson-Cousins V and I with m_f = V + k_f (V - I) for one blue filter and one red
  filter (F814W preferred). The k_f are approximate linear terms (Sirianni et al. 2005 style); good to
  ~0.05-0.1 mag in colour for normal stars.
Distance and reddening: data/classify/group_distances.csv (field_distances.py).
  (V-I)0 = (V-I) - 1.28 E(B-V);  M_V = V - 3.1 E(B-V) - mu0.

Classes (with a distance), in order:
  white dwarf                      M_V > 8, (V-I)0 < 0.8, > 2.5 mag below the main sequence
  below the main sequence          other stars > 2.5 mag below the main sequence (blends, bad photometry)
  blue / yellow / red supergiant   M_V < -4, by colour (< 0.2, 0.2-1.2, > 1.2); red + old population:
                                   "AGB star (luminous red giant)"
  red clump / red horizontal branch  0.8 <= (V-I)0 <= 1.15, -0.2 <= M_V <= 1.5, > 2 mag above the MS
  AGB / bright red giant           (V-I)0 >= 0.8, M_V < -2.5, > 2 mag above the MS
  red giant branch                 (V-I)0 >= 0.8, M_V < 4, > 2 mag above the main sequence
  red star above the MS            the same but M_V >= 4: too faint for a giant; a foreground dwarf at the
                                   field distance (mostly bulge fields)
  horizontal branch                old population: 0.15 <= (V-I)0 < 0.8, -0.5 <= M_V <= 1.5 (RR Lyrae strip),
                                   or (V-I)0 < 0.15 and M_V < 2 (blue HB)
  blue straggler                   old population: (V-I)0 < 0.5, 2 <= M_V < 3.8, on or near the MS
  evolved giant (yellow-white)     younger populations, 0.15 <= (V-I)0 < 0.8, M_V <= 1.5, > 1.5 mag above MS
  subgiant                         0.5 < (V-I)0 < 1.0, 2 < M_V < 4.5, 0.75-2.5 mag above the MS
  main-sequence star (O/B, A, F, G, K, M by colour)   within -2 / +1.5 mag of the main-sequence locus
Without a distance: colour class only (hot O/B/A, F/G, K, M), dereddened when the reddening is known.
One filter only (no usable colour) but a distance: a rough luminosity class from the absolute magnitude in
  the best single band (SINGLE order), shifted to a V-like scale by a typical colour (BAND_SHIFT):
    M < -4 very luminous, -4..0 luminous, 0..3 intermediate, 3..7 faint, > 7 very faint
  Colour is unknown, so these are ranges of possible stars, not types (see SINGLE_CLASSES).

Validation: Gaia DR3 G (calibration), Gaia log g (giant vs dwarf), catalogued variable types
(RR Lyrae -> horizontal branch, Cepheids -> yellow supergiants / giants, Miras -> AGB / RGB tip).

Run after field_distances.py. Writes data/classify/cmd_classes.parquet and data/plots/cmd_classes.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = "data/classify"
AB_MINUS_VEGA = {"F336W": 1.19, "F435W": -0.10, "F438W": -0.15, "F475W": -0.09, "F555W": 0.01, "F606W": 0.09,
                 "F625W": 0.18, "F775W": 0.39, "F814W": 0.42, "F850LP": 0.51}
K = {"F435W": 0.95, "F438W": 0.95, "F475W": 0.45, "F555W": 0.0, "F606W": -0.26, "F625W": -0.50,
     "F775W": -0.82, "F814W": -1.0, "F850LP": -1.20}
BLUE = ["F555W", "F606W", "F475W", "F435W", "F438W"]
RED = ["F814W", "F775W", "F850LP"]
R_V, E_VI = 3.1, 1.28
MS = np.array([(-0.35, -4.0), (-0.2, -1.0), (0.0, 1.0), (0.3, 2.7), (0.55, 4.0), (0.7, 4.8), (0.9, 5.9),
               (1.2, 7.0), (1.6, 8.5), (2.0, 10.0), (2.5, 12.0), (3.0, 14.0)])


def ms_mv(vi):
    return np.interp(vi, MS[:, 0], MS[:, 1], left=np.nan, right=np.nan)


def colour_letter(vi):
    return np.select([vi < -0.1, vi < 0.3, vi < 0.6, vi < 0.85, vi < 1.6], ["O/B", "A", "F", "G", "K"], "M")


# ------------------------------------------------------------------ photometry -> V, V-I
if not os.path.exists(f"{C}/filter_mags.parquet"):      # median magnitude per source and filter
    lc = pd.read_parquet("data/hcv_lightcurves.parquet", columns=["match_id", "filter", "mag", "mag_err"])
    lc = lc[lc.mag_err < 0.5]
    lc.groupby(["match_id", "filter"]).mag.agg(["median", "size"]).reset_index().to_parquet(
        f"{C}/filter_mags.parquet", index=False)
fm = pd.read_parquet(f"{C}/filter_mags.parquet")
fm["band"] = fm["filter"].str.split("_").str[-1]
fm_all = fm.copy()
fm = fm[fm.band.isin(K)]
fm["vega"] = fm["median"] - fm.band.map(AB_MINUS_VEGA)
best = fm.sort_values("size", ascending=False).drop_duplicates(["match_id", "band"])
wide = best.pivot(index="match_id", columns="band", values="vega")


def pick(row_bands, order):
    for b in order:
        if b in row_bands:
            return b
    return None


bands = wide.notna()
blue = pd.Series([pick(set(bands.columns[r]), BLUE) for r in bands.values], index=wide.index)
red = pd.Series([pick(set(bands.columns[r]), RED) for r in bands.values], index=wide.index)
ph = pd.DataFrame({"blue": blue, "red": red})
ok = ph.blue.notna() & ph.red.notna()
mb = np.array([wide.at[i, b] if ok[i] else np.nan for i, b in zip(ph.index, ph.blue)])
mr = np.array([wide.at[i, b] if ok[i] else np.nan for i, b in zip(ph.index, ph.red)])
kb = ph.blue.map(K).astype(float).values
kr = ph.red.map(K).astype(float).values
ph["VI"] = (mb - mr) / (kb - kr)
ph["V"] = mr - kr * ph.VI
ph["filter_pair"] = np.where(ok, ph.blue + "-" + ph.red, None)
ph = ph.reset_index()

# ------------------------------------------------------------------ distances, classes
h = pd.read_parquet(f"{C}/hcv_classes.parquet",
                    columns=["match_id", "group_id", "field_type", "hcv_class", "subclass", "gaia_g", "gaia_logg",
                             "gaia_sptype", "gaia_teff", "gaia_parallax", "gaia_plx_snr", "gaia_ruwe"])
gd = pd.read_csv(f"{C}/group_distances.csv")[["group_id", "ref_name", "dm", "ebv", "population"]]
d = h.merge(ph, on="match_id", how="left").merge(gd, on="group_id", how="left")
# zero point: Hubble (HSC aperture) magnitudes vs Gaia G for unsaturated, well-measured stars
def gaia_res(x):
    gv = -0.01746 + 0.008092 * x.VI - 0.2810 * x.VI ** 2 + 0.03655 * x.VI ** 3    # G - V
    return x.gaia_g - (x.V + gv)


res = gaia_res(d)
cal = d.gaia_g.between(18, 21) & (d.gaia_ruwe < 1.4) & d.VI.between(-0.3, 3) & res.between(-1.5, 1)
ZP = float(res[cal].median())
print(f"zero-point correction from {int(cal.sum())} Gaia stars (18 < G < 21): {ZP:+.3f} mag")
d["V"] = d.V + ZP
res = gaia_res(d)

# saturation: Gaia-matched stars > 1 mag fainter in Hubble than Gaia says are saturated; in each group,
# everything brighter than the faintest such star is flagged too
sat_star = res < -1


def sat_limit(x):
    """brightest 0.5-mag bin (>= 3 stars) where Hubble agrees with Gaia (median residual > -0.4), if some
    brighter bin disagrees (median < -0.6); stars brighter than that bin's lower edge count as saturated"""
    x = x[np.isfinite(x.r) & np.isfinite(x.V)]
    b = np.floor(x.V * 2) / 2
    med = x.r.groupby(b).median()[x.r.groupby(b).size() >= 3]
    good = med[med > -0.4]
    if not len(good):
        return np.nan
    edge = good.index.min()
    return edge if (med[med.index < edge] < -0.6).any() else np.nan


gm = d.assign(r=res)[d.gaia_g.notna()]
lim = gm.groupby("group_id").apply(sat_limit).rename("v_sat").dropna()
d = d.merge(lim, on="group_id", how="left")
d["saturated"] = sat_star.values | (d.V < d.v_sat).fillna(False).values
print("groups with a saturation limit:", len(lim), " stars flagged:", int(d.saturated.sum()))

# Gaia parallax distance where it is good (foreground stars in bulge and other fields)
plx_ok = (d.gaia_plx_snr > 5) & (d.gaia_parallax > 0)
d["distance_source"] = np.where(plx_ok, "Gaia parallax", np.where(d.dm.notna(), "field distance", None))
dm_plx = 5 * np.log10(1000 / d.gaia_parallax.where(plx_ok)) - 5
scale = np.clip(10 ** ((dm_plx - d.dm) / 5), 0, 1).fillna(1)        # less dust in front of a nearer star
d["ebv"] = np.where(plx_ok & d.ebv.notna(), d.ebv * scale, d.ebv)
d["dm"] = np.where(plx_ok, dm_plx, d.dm)
d["population"] = np.where(plx_ok, "mixed", d.population)

e = d.ebv.fillna(0)
d["VI0"] = d.VI - E_VI * d.ebv
d["MV"] = d.V - R_V * d.ebv - d.dm
vi, mv = d.VI0.values, d.MV.values
dms = mv - ms_mv(vi)                         # > 0: fainter than the main sequence
old = d.population.eq("old").values
has = np.isfinite(vi) & np.isfinite(mv)

cls = np.full(len(d), None, dtype=object)


def put(mask, label):
    m = has & mask & (cls == None)  # noqa: E711
    cls[m] = label


put(d.saturated.values, "saturated in Hubble images (too bright to place)")
put((mv > 8) & (vi < 0.8) & (dms > 2.5), "white dwarf")
put(dms > 2.5, "below the main sequence (blend or poor photometry)")
put((mv < -4) & (vi < 0.2), "blue supergiant")
put((mv < -4) & (vi >= 0.2) & (vi < 1.2), "yellow supergiant")
put((mv < -4) & (vi >= 1.2) & old, "AGB star (luminous red giant)")
put((mv < -4) & (vi >= 1.2), "red supergiant or luminous AGB star")
up2 = (dms < -2) | ~np.isfinite(dms)
put((vi >= 0.8) & (vi <= 1.15) & (mv >= -0.2) & (mv <= 1.5) & up2, "red clump / red horizontal branch")
put((vi >= 0.8) & (mv < -2.5) & up2, "AGB star or bright red giant")
put((vi >= 0.8) & up2 & (mv < 4), "red giant branch")
put((vi >= 0.8) & up2, "red star above the main sequence (probably a foreground dwarf placed at the field distance)")
put(old & (vi >= 0.15) & (vi < 0.8) & (mv >= -0.5) & (mv <= 1.5), "horizontal branch (RR Lyrae strip)")
put(old & (vi < 0.15) & (mv < 2), "blue horizontal branch")
put(old & (vi < 0.5) & (mv >= 2) & (mv < 3.8) & (dms > -2) & (dms < 1.5), "blue straggler")
put(~old & (vi >= 0.15) & (vi < 0.8) & (mv <= 1.5) & (dms < -1.5), "evolved yellow-white giant")
put((vi > 0.5) & (vi < 1.0) & (mv > 2) & (mv < 4.5) & (dms < -0.75) & (dms >= -2.5), "subgiant")
ms_ok = (dms >= -2) & (dms <= 1.5)
letters = colour_letter(vi)
for L, name in [("O/B", "O/B main-sequence star"), ("A", "A main-sequence star"), ("F", "F main-sequence star"),
                ("G", "G main-sequence star (Sun-like)"), ("K", "K dwarf"), ("M", "M dwarf")]:
    put(ms_ok & (letters == L), name)
put(np.ones(len(d), bool), "unusual colour-magnitude position")

# colour-only classes where there is no distance
vi_c = np.where(d.ebv.notna(), d.VI - E_VI * d.ebv, d.VI)
col_cls = np.select([vi_c < 0.3, vi_c < 0.85, vi_c < 1.6], ["hot (O/B/A colours)", "F/G colours", "K colours"],
                    "M colours")
d["cmd_class"] = cls
nodist = d.cmd_class.isna() & d.VI.notna() & ~d.saturated
d.loc[nodist, "cmd_class"] = "colour only: " + pd.Series(col_cls, index=d.index)[nodist]
d["cmd_basis"] = np.select([has, nodist.values], ["absolute colour-magnitude diagram", "colour only (no distance)"],
                           "no two-filter colour")
d["colour_class"] = np.where(np.isfinite(vi_c), colour_letter(np.nan_to_num(vi_c)), None)
d["colour_reddening_corrected"] = d.ebv.notna() & d.VI.notna()

# single-band luminosity classes
AB_MINUS_VEGA_X = {**AB_MINUS_VEGA, "F275W": 1.50, "F350LP": 0.14, "F658N": 0.36, "F110W": 0.75, "F125W": 0.90,
                   "F140W": 1.07, "F153M": 1.18, "F160W": 1.25}
R_BAND = {"F275W": 6.0, "F336W": 5.0, "F350LP": 3.0, "F435W": 4.1, "F438W": 4.1, "F475W": 3.6, "F555W": 3.2,
          "F606W": 2.8, "F625W": 2.5, "F658N": 2.3, "F775W": 2.0, "F814W": 1.8, "F850LP": 1.4, "F110W": 1.0,
          "F125W": 0.8, "F140W": 0.65, "F153M": 0.55, "F160W": 0.55}
SINGLE = ["F555W", "F606W", "F814W", "F475W", "F625W", "F775W", "F435W", "F438W", "F850LP", "F350LP", "F110W",
          "F125W", "F140W", "F160W", "F153M", "F336W", "F275W", "F658N"]
# M_band + shift ~ M_V for a typical star seen in that band (red/IR bands see cool stars brighter, UV fainter)
BAND_SHIFT = {"F775W": 0.7, "F814W": 0.7, "F850LP": 0.9, "F110W": 1.3, "F125W": 1.4, "F140W": 1.6, "F153M": 1.7,
              "F160W": 1.7, "F336W": -0.5, "F275W": -1.0}
SINGLE_CLASSES = [(-4, "very luminous (supergiant or bright AGB star)"),
                  (0, "luminous (giant, bright giant or hot main-sequence star)"),
                  (3, "intermediate (horizontal branch, lower giant branch or A/F main-sequence star)"),
                  (7, "faint (subgiant or G/K main-sequence star)"),
                  (np.inf, "very faint (K/M dwarf or white dwarf)")]
fa = fm_all[fm_all.band.isin(SINGLE)].copy()
fa["rank"] = fa.band.map({b: i for i, b in enumerate(SINGLE)})
fa = fa.sort_values(["rank", "size"], ascending=[True, False]).drop_duplicates("match_id")
fa["m"] = fa["median"] - fa.band.map(AB_MINUS_VEGA_X) + ZP
d = d.merge(fa[["match_id", "band", "m"]].rename(columns={"band": "single_band", "m": "single_mag"}), on="match_id",
            how="left")
d["M_single"] = d.single_mag - d.single_band.map(R_BAND) * d.ebv - d.dm
mv_like = d.M_single + d.single_band.map(BAND_SHIFT).fillna(0)
d["single_class"] = pd.cut(mv_like, [-np.inf] + [t for t, _ in SINGLE_CLASSES], labels=[n for _, n in SINGLE_CLASSES],
                           right=False).astype(object)
one = d.cmd_class.isna() & d.VI.isna() & d.single_class.notna() & ~d.saturated
d.loc[one, "cmd_class"] = "one filter: " + d.single_class[one]
d.loc[one, "cmd_basis"] = "one filter, absolute magnitude only"

stars = d.hcv_class.isin(["star", "variable star"])
d.loc[~stars & d.cmd_class.notna(), "cmd_class"] = pd.NA      # only stars get a CMD class

out = d[["match_id", "filter_pair", "V", "VI", "VI0", "MV", "ref_name", "dm", "ebv", "distance_source", "saturated",
          "population", "cmd_class",
         "cmd_basis", "colour_class", "colour_reddening_corrected", "single_band", "M_single", "single_class"]]
out.to_parquet(f"{C}/cmd_classes.parquet", index=False)

# ------------------------------------------------------------------ checks
s = d[stars]
print("stars:", len(s), " basis:", s.cmd_basis.value_counts().to_dict())
print(s.cmd_class.value_counts().to_string(), "\n")

g = s[s.gaia_g.notna() & s.VI.notna() & s.VI.between(-0.3, 3) & ~s.saturated]
gv = -0.01746 + 0.008092 * g.VI - 0.2810 * g.VI ** 2 + 0.03655 * g.VI ** 3      # G - V (Riello+2021 / Evans+2018)
res = g.gaia_g - (g.V + gv)
print(f"calibration vs Gaia G ({len(g)} stars): median G - predicted = {res.median():+.3f}, "
      f"robust scatter = {1.4826 * (res - res.median()).abs().median():.3f} mag")
print("  by filter pair:", res.groupby(g.filter_pair).median().round(3).to_dict())

gl = s[s.gaia_logg.notna() & s.cmd_basis.eq("absolute colour-magnitude diagram") & ~s.saturated
       & s.field_type.str.startswith("Milky Way")]
GIANT = s.cmd_class.str.contains("giant|clump|horizontal|AGB|supergiant", na=False)
gl = gl.assign(cmd_giant=GIANT[gl.index], gaia_giant=gl.gaia_logg < 3.5)
print(f"\nGaia log g check, Milky Way fields ({len(gl)} stars): giant/dwarf agreement {np.mean(gl.cmd_giant == gl.gaia_giant):.0%}")
print(pd.crosstab(gl.cmd_giant.map({True: 'CMD giant', False: 'CMD dwarf'}),
                  gl.gaia_giant.map({True: 'Gaia giant (logg<3.5)', False: 'Gaia dwarf'})).to_string())

v = s[s.hcv_class.eq("variable star") & s.cmd_basis.eq("absolute colour-magnitude diagram")]
print("\ncatalogued variable type vs CMD class (stars with a distance):")
for t in ["RR Lyrae", "Cepheid", "long-period / Mira", "eclipsing binary"]:
    x = v[v.subclass == t].cmd_class.value_counts()
    print(f"  {t} ({x.sum()}):", (x / x.sum()).round(2).head(4).to_dict())

# single-band class vs full CMD class for stars that have both (how much the one-filter class tells you)
b = s[s.cmd_basis.eq("absolute colour-magnitude diagram") & s.single_class.notna() & ~s.saturated]
GROUP = {"white dwarf": "white dwarf", "supergiant": "supergiant", "AGB": "AGB / bright giant", "red giant branch": "giant", "clump": "giant",
         "horizontal": "horizontal branch", "evolved": "giant", "subgiant": "subgiant", "straggler": "main sequence",
         "main-sequence": "main sequence", "dwarf": "main sequence"}
grp = b.cmd_class.apply(lambda c: next((v for k, v in GROUP.items() if k in c), "other"))
print("\none-filter class vs CMD class, stars with both:")
print(pd.crosstab(b.single_class.str.split(" (", regex=False).str[0], grp).to_string())
o = s[s.cmd_basis.eq("one filter, absolute magnitude only")]
print("\none-filter stars:", len(o), "bands:", o.single_band.value_counts().head(6).to_dict())
print(o.cmd_class.value_counts().to_string())
for t in ["RR Lyrae", "Cepheid", "long-period / Mira"]:
    x = o[o.subclass == t].single_class.str.split(" (", regex=False).str[0].value_counts()
    print(f"  catalogued {t} ({x.sum()}):", x.to_dict())

# ------------------------------------------------------------------ plot
show = s[s.cmd_basis.eq("absolute colour-magnitude diagram")]
groups = [("Milky Way globular cluster", "Globular clusters"), ("Local Group galaxy", "Local Group galaxies"),
          ("Magellanic Clouds", "Magellanic Clouds"), ("Nearby galaxy", "Nearby galaxies (Cepheid hosts)")]
order = show.cmd_class.value_counts().index.tolist()
pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
top = order[:8]
fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), sharey=True)
for ax, (ft, title) in zip(axes, groups):
    q = show[show.field_type == ft]
    ax.scatter(q.VI0, q.MV, s=1.5, c="#c3c2b7", lw=0, rasterized=True)
    for c, col in zip(top, pal):
        z = q[q.cmd_class == c]
        ax.scatter(z.VI0, z.MV, s=2.5, c=col, lw=0, label=c, rasterized=True)
    xs = np.linspace(-0.35, 3, 100)
    ax.plot(xs, ms_mv(xs), color="#52514e", lw=0.8, ls="--")
    ax.set_title(f"{title} ({len(q):,})", fontsize=10)
    ax.set_xlim(-0.8, 3.0)
    ax.set_xlabel("(V-I)0")
    ax.grid(color="#e8e7e3", lw=0.5)
axes[0].set_ylim(13, -10)
axes[0].set_ylabel("M_V")
axes[-1].legend(fontsize=7, markerscale=4, frameon=False, loc="lower right")
fig.text(0.5, -0.01, "grey: other classes; dashed: main-sequence locus used by the rules", ha="center", fontsize=8,
         color="#52514e")
fig.tight_layout()
fig.savefig("data/plots/cmd_classes.png", dpi=120, bbox_inches="tight")


