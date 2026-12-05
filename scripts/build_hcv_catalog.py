"""One labelled catalogue of all 81,816 HCV sources.

Every source gets
  object_class   star | galaxy | AGN / quasar | supernova | unclear
  object_type    the most specific type the evidence supports (variability type for stars,
                 sub-type for the rest)
  label          "object_class: object_type"
  class_confidence, type_confidence (high / medium / low) and type_source

Stars also get cmd_class from cmd_classes.py: a colour-magnitude class, a colour-only class (no distance), or
a rough one-filter luminosity class ("one filter: ..."). description = label | cmd_class.

Inputs: data/classify/hcv_classes.parquet (catalogue evidence, field, morphology, TDE verdict)
        data/classify/star_types_final.parquet (Hubble light-curve types, tiers, external checks)

Star types, in priority order:
  1. a catalogue type (VSX, Gaia DR3 variability, SIMBAD), as in hcv_classes
  2. a Hubble light-curve type, accepted only where the external checks support it:
       eclipsing binary   secure -> high, probable -> medium
       Cepheid            Cepheid host galaxies: secure/probable -> medium; Local Group and
                          Magellanic Clouds (untested): low; Milky Way fields: not accepted
       short-period variable (type uncertain), long-period / Mira: secure/probable -> low/medium
     anything else with a significant non-alias period -> "periodic variable (type uncertain)"
  3. variable with no clear period; or "low-amplitude variable" when the light curve was not
     analysed (amplitude < 5x the typical error)

Writes data/catalog/hcv_labeled.parquet and .csv, and prints the label counts.
"""
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

C = "data/classify"
OUT = "data/catalog"
os.makedirs(OUT, exist_ok=True)

h = pd.read_parquet(f"{C}/hcv_classes.parquet")
s = pd.read_parquet(f"{C}/star_types_final.parquet",
                    columns=["match_id", "star_type", "shape_type", "tier", "reliability", "confirmed_by",
                             "rule_period", "amp_P", "field_type"]).rename(columns={"field_type": "_ft"})
d = h.merge(s.drop(columns="_ft"), on="match_id", how="left")
cm = pd.read_parquet(f"{C}/cmd_classes.parquet").rename(columns={"V": "V_mag", "VI": "V_I", "VI0": "V_I_0", "MV": "M_V",
                                                               "dm": "distance_modulus", "ebv": "E_B_V",
                                                               "ref_name": "distance_reference"})
d = d.merge(cm.drop(columns=["population", "single_class"]), on="match_id", how="left")

# VSX matches that fail the brightness check (check_vsx_matches.py: the Hubble source is > 2 mag fainter than
# the variable ever gets and > 0.5" from it, i.e. a neighbour of the catalogued star) lose their VSX type
if os.path.exists(f"{C}/vsx_match_check.csv"):
    vchk = pd.read_csv(f"{C}/vsx_match_check.csv", usecols=["match_id", "verdict"])
    d = d.merge(vchk.rename(columns={"verdict": "vsx_match_check"}), on="match_id", how="left")
    bad = d.vsx_match_check.eq("wrong match")
    d["vsx_rejected"] = d.vsx_name.where(bad)
    from_vsx = (bad & d.hcv_class.eq("variable star") & d.evidence.str.contains("VSX", na=False)
                & d.simbad_type.isna() & d.gaia_var_class.isna())          # type came only from VSX
    d.loc[from_vsx, ["hcv_class", "confidence"]] = ["star", "medium"]
    d.loc[bad, ["vsx_name", "vsx_type"]] = None
    d.loc[bad, "vsx_period"] = np.nan
    d.loc[bad, "in_vsx"] = False
    d.loc[bad, "n_catalogues"] -= 1
    print("VSX matches rejected by brightness:", int(bad.sum()), " of which lost their type:", int(from_vsx.sum()))
else:
    d["vsx_match_check"], d["vsx_rejected"] = None, None

# ------------------------------------------------------------------ class
CLASS = {"star": "star", "variable star": "star", "galaxy": "galaxy", "AGN / quasar": "AGN / quasar",
         "supernova": "supernova", "unclear": "unclear"}
d["object_class"] = d.hcv_class.map(CLASS)
d["class_confidence"] = d.confidence

# ------------------------------------------------------------------ type
otype = pd.Series(pd.NA, index=d.index, dtype="object")
tconf = pd.Series(pd.NA, index=d.index, dtype="object")
tsrc = pd.Series(pd.NA, index=d.index, dtype="object")
period = pd.Series(np.nan, index=d.index)

# non-stars keep their evidence sub-type
ns = d.object_class != "star"
otype[ns] = d.subclass[ns]
tconf[ns] = d.confidence[ns]
tsrc[ns] = "catalogues + field + morphology"

# 1. catalogue variable types
cat = d.hcv_class.eq("variable star")
CAT_RENAME = {"periodic (VSX)": "periodic variable (type uncertain)", "other variable": "other variable (catalogued)"}
otype[cat] = d.subclass[cat].replace(CAT_RENAME)
tconf[cat] = d.confidence[cat]
tsrc[cat] = np.select([d.vsx_name.notna()[cat], d.gaia_var_class.notna()[cat]], ["VSX", "Gaia DR3 variability"],
                      "SIMBAD")
period[cat] = pd.to_numeric(d.vsx_period[cat], errors="coerce")

# 2. Hubble light-curve types for the other stars
st = (d.object_class == "star") & ~cat
good = d.tier.isin(["secure", "probable"])
sec = d.tier.eq("secure")
host = d.field_type.eq("Nearby galaxy")
lg_mc = d.field_type.isin(["Local Group galaxy", "Magellanic Clouds"])
SHORT = "short-period variable, type uncertain"
rules = [
    (st & good & d.star_type.eq("eclipsing binary"), "eclipsing binary", np.where(sec, "high", "medium")),
    (st & good & d.star_type.eq("Cepheid") & host, "Cepheid", "medium"),
    (st & good & d.star_type.eq("Cepheid") & lg_mc, "Cepheid", "low"),
    (st & good & d.star_type.eq(SHORT), "short-period variable (type uncertain)", np.where(sec, "medium", "low")),
    (st & good & d.star_type.eq("long-period / Mira"), "long-period / Mira", "low"),
]
for m, t, c in rules:
    m = m & otype.isna()
    otype[m] = t
    tconf[m] = pd.Series(np.broadcast_to(c, len(d)), index=d.index)[m]
    tsrc[m] = "Hubble light curve"
    period[m] = d.rule_period[m]

periodic = st & otype.isna() & d.rule_period.notna()
otype[periodic] = "periodic variable (type uncertain)"
tconf[periodic] = "low"
tsrc[periodic] = "Hubble light curve"
period[periodic] = d.rule_period[periodic]

noper = st & otype.isna() & d.star_type.notna()
otype[noper] = "variable (no clear period)"
tconf[noper] = "medium"
tsrc[noper] = "Hubble light curve"

rest = st & otype.isna()
otype[rest] = "low-amplitude variable"
tconf[rest] = "low"
tsrc[rest] = "HCV variability flag only"

# ------------------------------------------------------------------ resolve "unclear" sources
# 1. Extended sources in crowded stellar fields (30 Dor around R136, globular-cluster cores, the bulge) sit
#    where HCV sources are densest (median 15 within 5", vs 5 for stars and 0 for galaxies), and in 30 Dor
#    they are blue like R136's stars: blends of stars, not background galaxies. The same holds for the 30 Dor
#    "AGN" whose only evidence is a red WISE W1-W2 colour (hot dust and a 6" WISE beam in a nebula).
# 2. Faint point sources in deep fields: Milky Way stars when Gaia sees them as stars, or when their colour
#    (V-I >= 1.8) is that of an M dwarf, which a quasar rarely has; the rest stay unclear.
xy = np.c_[d.ra * np.cos(np.radians(d.dec)), d.dec] * 3600
tree = cKDTree(xy)
d["n_neighbours_5as"] = [len(tree.query_ball_point(p, 5.0)) - 1 for p in xy]
vi0 = d.V_I - 1.28 * d.E_B_V.fillna(0)          # deep fields: high latitude, little dust
crowd_ext = d.subclass.eq("extended in a crowded stellar field: blend or background galaxy")
wise_only = (d.hcv_class.eq("AGN / quasar") & d.field_type.isin(["Magellanic Clouds", "Milky Way field / cluster",
                                                                  "Milky Way globular cluster"])
             & d.evidence.str.startswith("AGN evidence: WISE W1-W2;", na=False))
cand = crowd_ext | wise_only
BLEND = "blend of stars in a crowded region (variability may be from crowding)"
blend_hi = cand & (d.n_neighbours_5as >= 10)
blend_lo = cand & ~blend_hi & ((d.n_neighbours_5as >= 5) | (d.field_type.eq("Magellanic Clouds") & (vi0 <= 0.8)))
pt = d.subclass.eq("point-like: Milky Way star or quasar")
gaia_star = pt & ((d.gaia_p_star > 0.9) | (d.gaia_pm_sig > 3))
red_star = pt & ~gaia_star & (vi0 >= 1.8) & (d.ci < 1.3)
for m, t, c, src in [(blend_hi, BLEND, "medium", "crowding + colour"), (blend_lo, BLEND, "low", "crowding + colour"),
                     (gaia_star, "Milky Way star (Gaia)", "medium", "Gaia"),
                     (red_star, "Milky Way star (M-dwarf colours)", "low", "colour")]:
    d.loc[m, "object_class"] = "star"
    d.loc[m, "class_confidence"] = c
    otype[m], tconf[m], tsrc[m] = t, c, src
d.loc[crowd_ext & ~(blend_hi | blend_lo), "subclass"] = "extended: background galaxy or blend"
otype[crowd_ext & ~(blend_hi | blend_lo)] = "extended: background galaxy or blend"
otype[pt & ~(gaia_star | red_star)] = "faint point source: star, quasar or compact galaxy"
d["resolved_from"] = np.where(blend_hi | blend_lo | gaia_star | red_star,
                              np.where(wise_only, "AGN (WISE colour only)", "unclear"), None)

d["object_type"] = otype
d["type_confidence"] = tconf
d["type_source"] = tsrc
d["period_days"] = period
d["label"] = d.object_class + ": " + d.object_type
# a type that is physically impossible where the star sits in the colour-magnitude diagram: usually a 1"
# catalogue match that picked up a neighbouring star in a crowded field
DWARF = ["K dwarf", "M dwarf", "G main-sequence star (Sun-like)", "white dwarf",
         "below the main sequence (blend or poor photometry)",
         "red star above the main sequence (probably a foreground dwarf placed at the field distance)"]
d["type_cmd_conflict"] = (d.object_type.isin(["long-period / Mira", "Cepheid", "RR Lyrae"]) & d.cmd_class.isin(DWARF)
                          & d.cmd_basis.eq("absolute colour-magnitude diagram"))
d.loc[d.type_cmd_conflict & d.type_confidence.eq("high"), "type_confidence"] = "medium"
# a Hubble-rule Cepheid / Mira on the main sequence: the period is real, the type is not
lc_bad = d.type_cmd_conflict & d.type_source.eq("Hubble light curve")
d["type_note_cmd"] = np.where(lc_bad, "light-curve rule said " + d.object_type.astype(str) + "; impossible on the main sequence",
                              None)
d.loc[lc_bad, ["object_type", "type_confidence"]] = ["periodic variable (type uncertain)", "low"]
# a catalogue (SIMBAD) Cepheid / LPV / RR Lyrae on the main sequence: mostly tentative types ("Ce?") from faint
# bulge surveys, with magnitudes that agree with Hubble (check_simbad_matches.py) - the type, not the match, is wrong
cat_bad = d.type_cmd_conflict & d.type_source.eq("SIMBAD")
d.loc[cat_bad, "type_note_cmd"] = ("SIMBAD type " + d.simbad_type.astype(str) + " (" + d.object_type.astype(str)
                                   + ") impossible on the main sequence")
d.loc[cat_bad, ["object_type", "type_confidence"]] = ["variable (catalogue type doubtful)", "low"]
d["label"] = d.object_class + ": " + d.object_type
d["description"] = np.where(d.cmd_class.notna() & d.object_class.eq("star"),
                            d.label + " | " + d.cmd_class.fillna(""), d.label)
d["lc_type_detail"] = d.shape_type.where(tsrc.eq("Hubble light curve"))
d["type_note"] = d.reliability.where(tsrc.eq("Hubble light curve"))
d.loc[d.type_note.eq(""), "type_note"] = pd.NA
d["confirmed_by"] = d.confirmed_by.replace("", pd.NA)

cols = ["match_id", "ra", "dec", "label", "description", "object_class", "object_type", "cmd_class", "colour_class",
        "class_confidence", "type_confidence", "type_cmd_conflict", "type_note_cmd",
        "type_source", "period_days", "amplitude", "lc_type_detail", "rule_period", "tier", "type_note",
        "confirmed_by", "evidence", "cmd_basis", "filter_pair", "V_mag", "V_I", "V_I_0", "M_V", "distance_modulus",
        "E_B_V", "single_band", "M_single", "distance_reference", "distance_source", "saturated", "field_type", "target", "group_id", "morphology", "ci",
        "gaia_source_id", "gaia_sptype", "gaia_teff", "gaia_logg", "vsx_name", "vsx_type", "vsx_match_check", "vsx_rejected", "simbad_name",
        "simbad_type", "tns_name", "in_vsx", "in_simbad", "in_gaia", "in_milliquas", "in_sn_list",
        "n_catalogues", "n_neighbours_5as", "resolved_from", "verdict", "reason"]
out = d[cols].rename(columns={"verdict": "tde_verdict", "reason": "tde_reason", "tier": "period_tier",
                              "rule_period": "hubble_period_days", "amplitude": "hcv_amplitude"})
out.to_parquet(f"{OUT}/hcv_labeled.parquet", index=False)
out.to_csv(f"{OUT}/hcv_labeled.csv", index=False)

print("sources:", len(out), " unlabelled:", out.label.isna().sum())
print(out.groupby(["object_class", "object_type"]).size().to_string(), "\n")
print("type confidence:", out.type_confidence.value_counts().to_dict())
print("type source:", out.type_source.value_counts().to_dict())
st = out[out.object_class == "star"]
print("\nstars:", len(st), " CMD basis:", st.cmd_basis.value_counts().to_dict())
print("type vs CMD conflicts:", int(out.type_cmd_conflict.sum()),
      out[out.type_cmd_conflict].groupby(["object_type", "type_source"]).size().to_dict())
print("\nmost common descriptions:\n", st.description.value_counts().head(15).to_string())

