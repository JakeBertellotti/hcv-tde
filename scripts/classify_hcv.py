"""Evidence-based class for every HCV source.

Each source gets a class, a confidence and the evidence behind it, combining:
  catalogue labels   VSX, Milliquas, Asiago SN, TNS (from the funnel) and SIMBAD object types
  Gaia DR3           parallax / proper motion (a moving source is a star), Gaia's own
                     star / galaxy / quasar probabilities
  HST morphology     concentration index: point-like (star) vs extended (galaxy, or a blend)
  field              what Hubble was pointing at (globular cluster, Milky Way bulge, Magellanic
                     Clouds, Local Group galaxy, nearby galaxy, deep field / galaxy cluster)
  light curve        the funnel's light-curve checks (no real flare, periodic, repeated, single flare)

Writes data/classify/hcv_classes.parquet (+ .csv) and data/classify/hcv_galaxies.csv.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data")
C = D / "classify"
ci_thr = json.loads((D / "funnel_settings.json").read_text())["ci_threshold"]

v = pd.read_parquet(D / "funnel_verdicts.parquet")
cat = pd.read_parquet(D / "hcv_catalog.parquet")[["match_id", "group_id", "auto_class", "expert_class",
                                                  "filters", "num_lc"]]
fields = pd.read_csv(C / "group_fields.csv")[["group_id", "target", "field_type"]]
df = v.merge(cat, on="match_id", how="left").merge(fields, on="group_id", how="left")

# ---------------------------------------------------------------- morphology (all sources)
mp = C / "morphology_all.parquet"
if mp.exists():
    morph = pd.read_parquet(mp)
else:  # partial: whatever is cached so far
    parts = [D / "hsc_morphology.parquet", D / "funnel_noperiodic/hsc_morphology.parquet"]
    parts += sorted((D / "cache/hsc_morphology").glob("morph_*.parquet"))
    morph = pd.concat([pd.read_parquet(p) for p in parts if p.exists()])
morph = morph.dropna(subset=["ci"]).drop_duplicates("match_id")[["match_id", "ci", "ci_sigma", "kron_radius"]]
df = df.drop(columns=["ci", "ci_sigma", "kron_radius"]).merge(morph, on="match_id", how="left")
df["morphology"] = np.where(df.ci.isna(), "unknown", np.where(df.ci >= ci_thr, "extended", "point-like"))

# ---------------------------------------------------------------- Gaia DR3
g = pd.read_parquet(C / "gaia_matches.parquet").sort_values("sep_arcsec").drop_duplicates("match_id")
pm_sig = np.hypot(g.pmra / g.pmra_error, g.pmdec / g.pmdec_error)
g["gaia_moving"] = (g.parallax_over_error > 5) | (pm_sig > 5)
g["gaia_pm_sig"] = pm_sig
g = g.rename(columns={"source_id": "gaia_source_id", "sep_arcsec": "gaia_sep_arcsec", "phot_g_mean_mag": "gaia_g",
                      "parallax": "gaia_parallax", "parallax_over_error": "gaia_plx_snr", "p_star": "gaia_p_star",
                      "p_galaxy": "gaia_p_galaxy", "p_quasar": "gaia_p_quasar", "phot_variable_flag": "gaia_var_flag",
                      "in_qso_candidates": "gaia_qso_cand", "in_galaxy_candidates": "gaia_gal_cand", "ruwe": "gaia_ruwe"})
gcols = ["match_id", "gaia_source_id", "gaia_sep_arcsec", "gaia_g", "gaia_parallax", "gaia_plx_snr", "gaia_pm_sig",
         "gaia_moving", "gaia_ruwe", "gaia_p_star", "gaia_p_galaxy", "gaia_p_quasar", "gaia_qso_cand",
         "gaia_gal_cand", "gaia_var_flag"]
df = df.merge(g[gcols], on="match_id", how="left")
gc = pd.read_parquet(C / "gaia_classes.parquet").rename(columns={"source_id": "gaia_source_id"})
for c in ["gaia_var_class", "gaia_sptype", "gaia_evolstage"]:
    gc[c] = gc[c].where(gc[c].astype(str).str.strip().ne("") & gc[c].notna())
gc = g[["match_id", "gaia_source_id"]].astype({"gaia_source_id": "int64"}).merge(   # exact 19-digit IDs, before
    gc[["gaia_source_id", "gaia_var_class", "gaia_var_score", "gaia_sptype", "gaia_teff", "gaia_logg"]],  # NaNs make them floats
    on="gaia_source_id").drop(columns="gaia_source_id")
df = df.merge(gc, on="match_id", how="left")
df["gaia_source_id"] = df["gaia_source_id"].astype("Int64")
GAIA_VAR = {"RR": "RR Lyrae", "ECL": "eclipsing binary", "LPV": "long-period / Mira", "CEP": "Cepheid",
            "DSCT|GDOR|SXPHE": "delta Scuti / SX Phe", "YSO": "young star (YSO)", "CV": "CV / nova"}

# ---------------------------------------------------------------- SIMBAD
SIMBAD_CLASS = {  # SIMBAD otype -> (broad class, sub-type)
    **{k: ("variable star", "Cepheid") for k in ["Ce*", "cC*", "Ce?", "WV*"]},
    **{k: ("variable star", "RR Lyrae") for k in ["RR*", "RR?"]},
    **{k: ("variable star", "eclipsing binary") for k in ["EB*", "EB?", "SB*"]},
    # C*? = possible carbon star; BS*, HB* = evolutionary stages, not variable types (mapped to "star" below)
    **{k: ("variable star", "long-period / Mira") for k in ["LP*", "Mi*", "LP?", "Mi?", "AB*", "C*", "C*?", "S*"]},
    **{k: ("variable star", "delta Scuti / SX Phe") for k in ["dS*", "SX*"]},
    **{k: ("variable star", "CV / nova") for k in ["CV*", "No*", "CV?", "No?"]},
    **{k: ("variable star", "young star (YSO)") for k in ["Y*O", "TT*", "Or*", "Ae*", "Y*?", "TT?"]},
    **{k: ("variable star", "X-ray binary") for k in ["XB*", "LXB", "HXB", "XB?", "LX?"]},
    **{k: ("variable star", "other variable") for k in ["V*", "V*?", "Ir*", "Pu*", "RS*", "BY*", "Ro*", "gD*", "Er*",
                                                        "El*", "RV*", "Psr", "WD*", "ZZ*", "WR*", "Be*", "s*b"]},
    **{k: ("star", "star") for k in ["*", "MS*", "BS*", "HB*", "RG*",
                                     "**", "PM*", "HS*", "s*r", "s*y", "RB*", "AB?", "BD*",
                                     "LM*", "SG*", "s?r", "PM?", "HV*", "HB?", "WD?", "Pe*", "OH*", "pA*", "PN", "RB?"]},
    **{k: ("AGN / quasar", "AGN / quasar") for k in ["AGN", "QSO", "Sy1", "Sy2", "SyG", "LIN", "Bla", "BLL", "QSO?",
                                                     "AG?", "Bz?", "BL?", "Q?", "LeQ"]},
    **{k: ("supernova", "supernova") for k in ["SN*", "SN?", "SNR"]},
    **{k: ("galaxy", "galaxy") for k in ["G", "GiG", "GiC", "BiC", "IG", "PaG", "SBG", "bCG", "EmG", "H2G", "LSB", "G?",
                                         "rG", "LeG", "gLe", "GiP", "HzG", "Gr?", "ClG?", "LeI"]},
}
sm = pd.read_parquet(C / "simbad_matches.parquet")
sm["otype"] = sm.otype.str.strip()
sm = sm[sm.otype.isin(SIMBAD_CLASS)]                         # ignore clusters, nebulae, generic IR/X/radio
sm = sm[sm.sep_arcsec <= 0.5].sort_values("sep_arcsec").drop_duplicates("match_id")
sm = sm.rename(columns={"main_id": "simbad_name", "otype": "simbad_type", "sep_arcsec": "simbad_sep_arcsec",
                        "rvz_redshift": "simbad_z"})
df = df.merge(sm[["match_id", "simbad_name", "simbad_type", "simbad_sep_arcsec", "simbad_z"]], on="match_id", how="left")

# ---------------------------------------------------------------- light-curve type (funnel checks)
LC = {2: "no significant flare", 3: "periodic", 4: "repeated or fast variability"}
# ---------------------------------------------------------------- VSX (every match, all types)
VSX_TYPES = [(r"^SN", ("supernova", "supernova")), (r"^(RR)", ("variable star", "RR Lyrae")),
             (r"^(DCEP|CEP|CW|ACEP|T2CEP|BLHER|RV)", ("variable star", "Cepheid")),
             (r"^(E|EA|EB|EW|EC|ELL)", ("variable star", "eclipsing binary")),
             (r"^(M|SR|L|LB|LC|LPV)", ("variable star", "long-period / Mira")),
             (r"^(DSCT|HADS|SXPHE)", ("variable star", "delta Scuti / SX Phe")),
             (r"^(N|NA|NB|NC|NR|UG|CV|NL|ZAND|AM|DQ)", ("variable star", "CV / nova")),
             (r"^(INS|IN|ISB|TTS|UXOR|FU)", ("variable star", "young star (YSO)")),
             (r"^(QSO|AGN|BLLAC)", ("AGN / quasar", "AGN / quasar"))]
def vsx_type(t):
    t = str(t).strip().upper()
    for rx, cs in VSX_TYPES:
        if re.match(rx, t):
            return cs
    return ("variable star", "other variable")
vx = pd.read_parquet(C / "vsx_matches.parquet").rename(columns={"Name": "vsx_name", "Type": "vsx_type",
                                                                 "Period": "vsx_period", "sep_arcsec": "vsx_sep_arcsec"})
df = df.merge(vx, on="match_id", how="left")

df["lc_type"] = df.check.map(LC).fillna("single slow flare")

# ---------------------------------------------------------------- combine
FUNNEL_CAT = {"Periodic": ("variable star", "periodic (VSX)"), "Nova/CV": ("variable star", "CV / nova"),
              "AGN": ("AGN / quasar", "AGN / quasar"), "SNIa": ("supernova", "SN Ia"), "SNII": ("supernova", "SN II")}
STELLAR = {"Milky Way field / cluster", "Milky Way globular cluster", "Magellanic Clouds", "Local Group galaxy"}

cls, sub, conf, ev = [], [], [], []
for r in df.itertuples():
    e = [f"field: {r.field_type} ({r.target})", f"HST: {r.morphology}" + ("" if pd.isna(r.ci) else f" (CI {r.ci:.2f})")]
    c = s = k = None
    if isinstance(r.label, str) and r.label in FUNNEL_CAT:
        c, s = FUNNEL_CAT[r.label]; k = "high"; e.insert(0, f"catalogue: {r.catalog} {r.catalog_name}")
    elif isinstance(r.vsx_name, str):
        c, s = vsx_type(r.vsx_type); k = "medium" if ":" in str(r.vsx_type) else "high"
        e.insert(0, f"VSX: {r.vsx_name.strip()} ({str(r.vsx_type).strip()})")
    elif isinstance(r.gaia_var_class, str):
        if r.gaia_var_class == "AGN":
            c, s = "AGN / quasar", "AGN / quasar (Gaia variability)"
        else:
            c, s = "variable star", GAIA_VAR.get(r.gaia_var_class, "other variable")
        k = "high" if r.gaia_var_score >= 0.5 else "medium"
        e.insert(0, f"Gaia DR3 variability class: {r.gaia_var_class} (score {r.gaia_var_score:.2f})")
    elif isinstance(r.simbad_type, str):
        c, s = SIMBAD_CLASS[r.simbad_type]; e.insert(0, f"SIMBAD: {r.simbad_name} ({r.simbad_type})")
        k = "medium" if c == "star" else "high"
    elif isinstance(r.agn_evidence, str) and r.agn_evidence.strip():
        c, s, k = "AGN / quasar", "AGN / quasar", "medium"; e.insert(0, f"AGN evidence: {r.agn_evidence}")
    if r.gaia_moving is True:
        e.append(f"Gaia: moving/parallax ({r.gaia_pm_sig:.0f} sigma PM, plx S/N {r.gaia_plx_snr:.1f})")
        if c is None or c in ("galaxy", "AGN / quasar"):
            if c is not None:
                e.append("conflict: catalogue says extragalactic, Gaia says it moves")
                k = "low"
            else:
                c, s, k = "star", "star (Gaia astrometry)", "high"
    elif pd.notna(r.gaia_p_quasar) and (r.gaia_p_quasar > 0.5 or r.gaia_p_galaxy > 0.5):
        e.append(f"Gaia: P(quasar) {r.gaia_p_quasar:.2f}, P(galaxy) {r.gaia_p_galaxy:.2f}")
        # Gaia's classifier mislabels many stars in crowded stellar fields (e.g. 30 Dor) as quasars,
        # so there it is recorded as evidence only.
        if c is None and r.field_type not in STELLAR:
            c, s, k = ("AGN / quasar", "AGN / quasar (Gaia)", "medium") if r.gaia_p_quasar >= r.gaia_p_galaxy \
                else ("galaxy", "galaxy (Gaia)", "medium")
    if c is None:
        f, m = r.field_type, r.morphology
        if f in STELLAR:
            if m == "point-like":
                c, s, k = "star", f"star in {f}", "high"
            elif m == "unknown":
                c, s, k = "star", f"star in {f}", "medium"
            else:
                c, s, k = "unclear", "extended in a crowded stellar field: blend or background galaxy", "low"
        elif f == "Nearby galaxy":
            if m == "point-like":
                c, s, k = "star", "star in a nearby galaxy (or compact cluster)", "medium"
            elif m == "extended":
                c, s, k = "galaxy", "extended in a nearby galaxy: nucleus, star cluster, HII region or background galaxy", "low"
            else:
                c, s, k = "star", "star in a nearby galaxy (or compact cluster)", "low"
        else:  # deep field / galaxy cluster / unknown
            if m == "extended":
                c, s, k = "galaxy", "variable galaxy (AGN or supernova)", "medium"
            elif m == "point-like":
                c, s, k = "unclear", "point-like: Milky Way star or quasar", "low"
            else:
                c, s, k = "unclear", "no morphology", "low"
    if isinstance(r.gaia_sptype, str) and r.gaia_sptype != "unknown":
        e.append(f"Gaia spectral type {r.gaia_sptype}" + ("" if pd.isna(r.gaia_teff) else f" (Teff {r.gaia_teff:.0f} K)"))
    cls.append(c); sub.append(s); conf.append(k); ev.append("; ".join(e + [f"light curve: {r.lc_type}"]))
df["hcv_class"], df["subclass"], df["confidence"], df["evidence"] = cls, sub, conf, ev

keep = ["match_id", "ra", "dec", "hcv_class", "subclass", "confidence", "evidence", "field_type", "target", "group_id",
        "morphology", "ci", "lc_type", "amplitude", "n_good", "auto_class", "expert_class", "label", "catalog",
        "catalog_name", "vsx_name", "vsx_type", "vsx_period", "gaia_var_class", "gaia_var_score", "gaia_sptype", "gaia_teff", "gaia_logg", "simbad_name", "simbad_type", "simbad_z", "tns_name", "known_agn", "agn_evidence", "host_pgc",
        "nucleus_offset_arcsec", "verdict", "reason"] + gcols[1:]
out = df[keep].copy()

# Global-catalogue view (v0, anchored on the HCV): which catalogues know each source,
# and whether any of them already lists it as variable.
var_simbad = out.simbad_type.map(lambda t: SIMBAD_CLASS.get(t, ("",))[0] in
                                 ("variable star", "AGN / quasar", "supernova") if isinstance(t, str) else False)
out["in_vsx"] = out.vsx_name.notna()
out["in_milliquas"] = out.catalog.eq("Milliquas")
out["in_sn_list"] = out.catalog.eq("AsiagoSN") | out.tns_name.notna()
out["in_simbad"] = out.simbad_name.notna()
out["in_gaia"] = out.gaia_source_id.notna()
out["gaia_variable"] = out.gaia_var_flag.eq("VARIABLE") | out.gaia_var_class.notna()
out["known_variable"] = out.in_vsx | out.in_milliquas | out.in_sn_list | var_simbad | out.gaia_variable
out["n_catalogues"] = out[["in_vsx", "in_milliquas", "in_sn_list", "in_simbad", "in_gaia"]].sum(axis=1)
out.to_parquet(C / "hcv_classes.parquet", index=False)
out.to_csv(C / "hcv_classes.csv", index=False)

gal = out[out.hcv_class.isin(["galaxy", "AGN / quasar", "supernova"])].sort_values(["hcv_class", "confidence"])
gal.to_csv(C / "hcv_galaxies.csv", index=False)

pd.set_option("display.width", 200)
print(f"morphology known for {out.ci.notna().sum()} / {len(out)}")
print(out.groupby(["hcv_class", "confidence"]).size().unstack(fill_value=0))
print(out.groupby("subclass").size().sort_values(ascending=False).head(25))
print(pd.crosstab(out.field_type, out.hcv_class))
print("galaxy-type sources:", len(gal))
print("\nGlobal-catalogue view:")
print("in any catalogue:", (out.n_catalogues > 0).sum(), " already known as variable:", out.known_variable.sum(),
      " not in any catalogue:", (out.n_catalogues == 0).sum())
print(out[["in_vsx", "in_milliquas", "in_sn_list", "in_simbad", "in_gaia", "gaia_variable", "known_variable"]].sum())
print(pd.crosstab(out.field_type, out.known_variable))
