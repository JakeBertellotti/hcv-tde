"""Physics-rule star types for HCV variables, checked against catalogued types and field controls.

Needs data/classify/periods.parquet (scripts/periods.py). No machine learning, no field or
brightness in the rules; the field is used only afterwards, as a check.

A source is "periodic" when the Lomb-Scargle peak is significant (FAP < 1e-3), the
Fourier fit explains at least half the scatter, and the fold has no phase gap over 30%.

  eclipsing binary   brief fadings: the 2P fold is preferred and shows two separate dips
                     (orbit = 2P), or the fold at P is strongly dip-shaped (orbit = P);
                     no colour dependence of amplitude (blue/red ratio 0.8-1.25 when measurable)
  pulsators          not dip-shaped; amplitude larger in the blue (ratio >= 1.1) when measurable
      short-period pulsator (delta Sct / HADS)  0.05-0.2 d
      RR Lyrae                                  0.2-1.0 d, amplitude 0.1-1.6 mag
      Cepheid                                   1-100 d,   amplitude 0.1-1.8 mag
      long-period / Mira                        >= 80 d with at least 1.5 cycles, amplitude >= 0.2 mag
  everything else    "periodic, type unclear" or "variable, no clear period"

Grade "colour-confirmed" when the blue/red amplitude test was measurable and passed,
"shape only" otherwise.

Checks:
  catalogued stars   how often the rules give the catalogue type
  VSX periods        how often the HCV period matches the VSX period (also half/double)
  Nearby galaxies    hosts at >= 7 Mpc: individual RR Lyrae and ordinary eclipsing binaries are
                     far too faint for Hubble, so calls there are false positives; Cepheids are real
  globular clusters  Cepheids are rare there (a few type II), RR Lyrae common

Writes data/classify/star_rule_types.parquet (+ .csv), star_rule_report.json and
data/plots/star_rule_period_amplitude.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter

C = "data/classify"
TYPES = ["RR Lyrae", "Cepheid", "eclipsing binary", "long-period / Mira"]
COLOURS = {"RR Lyrae": "#2a78d6", "Cepheid": "#eb6834", "eclipsing binary": "#1baf7a",
           "long-period / Mira": "#eda100"}

s = pd.read_parquet(f"{C}/star_types.parquet",
                    columns=["match_id", "ra", "dec", "field_type", "target", "hcv_class", "catalogue_type",
                             "label_sources", "amp_snr"])
p = pd.read_parquet(f"{C}/periods.parquet")
v = pd.read_parquet(f"{C}/vsx_matches.parquet")[["match_id", "Name", "Type", "Period"]] \
      .rename(columns={"Name": "vsx_name", "Type": "vsx_type", "Period": "vsx_period"})
d = s.merge(p, on="match_id", how="inner").merge(v, on="match_id", how="left")

# ------------------------------------------------------------------ rules
periodic = (d.fap < 1e-3) & (d.fve >= 0.5) & (d.gap_P <= 0.3)

# aliases: periods shared by far more unrelated stars than the neighbouring periods (Hubble orbit 0.067 d,
# 1 d, programme cadences, half-year / year roll-angle changes). Found from the data, 0.01-dex bins,
# flagged where the count exceeds 4x the running median (and >= 15), widened by one bin each side.
_lp = np.log10(d.P[periodic]); _bins = np.arange(-1.31, 3.8, 0.01)
_h, _ = np.histogram(_lp, _bins)
_flag = binary_dilation((_h > 4 * np.maximum(median_filter(_h, 41, mode="nearest"), 1)) & (_h >= 15), iterations=1)
_idx = np.clip(np.digitize(np.log10(d.P.fillna(1)), _bins) - 1, 0, len(_h) - 1)
alias = d.P.notna() & _flag[_idx]
ALIAS_RANGES = [(round(10 ** _bins[i], 4), round(10 ** _bins[i + 1], 4)) for i in np.where(_flag)[0]]
print("alias period bins (d):", ALIAS_RANGES)
d["alias"] = alias
periodic_all = periodic.copy()
periodic = periodic & ~alias
two_dip = (d.dbic_2P > 6) & (d.n_dips_2P == 2) & (d.shape_skew_2P > 0.2) & (d.gap_2P <= 0.3)
dip_at_P = d.shape_skew > 0.5
ar = d.amp_ratio
grey = ar.between(0.8, 1.25)
bluer = ar >= 1.1
has_ar = ar.notna()

eb = periodic & (two_dip | dip_at_P) & (grey | ~has_ar)
d["orbit_P"] = np.where(two_dip, 2 * d.P, d.P)
eb &= d.orbit_P.between(0.1, 200)

puls = periodic & ~(two_dip | dip_at_P) & (bluer | ~has_ar)
P, A = d.P, d.amp_P
cycles = d.span / P
rule = pd.Series(np.where(periodic, "periodic, type unclear",
                         np.where(periodic_all, "periodic at an alias period", "variable, no clear period")), index=d.index)
rule[puls & P.between(0.05, 0.2)] = "short-period pulsator"
rule[puls & P.between(0.2, 1.0) & A.between(0.1, 1.6)] = "RR Lyrae"
rule[puls & P.between(1.0, 100) & A.between(0.1, 1.8)] = "Cepheid"
rule[puls & (P >= 80) & (cycles >= 1.5) & (A >= 0.2)] = "long-period / Mira"
rule[eb] = "eclipsing binary"
d["rule_type"] = rule
d["rule_period"] = np.where(rule == "eclipsing binary", d.orbit_P, np.where(periodic, d.P, np.nan))
d["grade"] = np.where(rule.isin(TYPES + ["short-period pulsator"]),
                      np.where(has_ar, "colour-confirmed", "shape only"), "")
# tiers set by the period significance; the Nearby-galaxy control gave eclipsing-binary false-call rates of
# 0.6% (possible), 0.26% (probable) and 0.05% (secure) of stars, and RR Lyrae 1.0% / 0.17% / 0.02%
d["tier"] = np.where(~rule.isin(TYPES + ["short-period pulsator"]), "",
                     np.where(d.fap < 1e-8, "secure", np.where(d.fap < 1e-5, "probable", "possible")))

# ------------------------------------------------------------------ checks
cat = d[d.catalogue_type.notna()]
conf = pd.crosstab(cat.catalogue_type, cat.rule_type)
print("catalogued stars: rule type (columns) vs catalogue type (rows)\n", conf.to_string(), "\n")
recall = {t: round(float((cat[cat.catalogue_type == t].rule_type == t).mean()), 3) for t in TYPES}
typed = cat[cat.rule_type.isin(TYPES)]
prec_cat = {t: round(float((typed[typed.rule_type == t].catalogue_type == t).mean()), 3)
            if (typed.rule_type == t).any() else None for t in TYPES}
print("recall on catalogued:", recall)
print("agreement when a type is called (catalogued only):", prec_cat)

vp = d[d.vsx_period.notna() & (d.vsx_period > 0) & periodic]
ratio = vp.rule_period / vp.vsx_period
match = lambda r: (np.abs(r - 1) < 0.02)
per = {"n": int(len(vp)), "same": round(float(match(ratio).mean()), 3),
       "half_or_double": round(float((match(ratio * 2) | match(ratio / 2)).mean()), 3)}
print("period vs VSX (periodic sources with a VSX period):", per)
per_type = vp.assign(ok=match(ratio)).groupby("catalogue_type").ok.agg(["mean", "size"]).round(2)
print(per_type.to_string(), "\n")

new = d[d.catalogue_type.isna()]
by_field = pd.crosstab(new.field_type, new.rule_type)
print("untyped stars: rule type by field\n", by_field.to_string(), "\n")
ng = new[new.field_type == "Nearby galaxy"]
fp_rate = {t: round(float((ng.rule_type == t).mean()), 4) for t in ["RR Lyrae", "eclipsing binary"]}
print("untyped stars by tier\n", pd.crosstab(new.rule_type, new.tier).to_string(), "\n")
sec = new[new.tier == "secure"]
print("secure untyped calls by field\n", pd.crosstab(sec.field_type, sec.rule_type).to_string(), "\n")
for t in ["secure", "probable", "possible"]:
    c = cat[(cat.tier == t) & cat.rule_type.isin(TYPES)]
    print(f"catalogued, {t}: {len(c)} typed, {(c.rule_type == c.catalogue_type).mean():.0%} agree with catalogue")
print("Nearby galaxies (should be ~0 RR Lyrae / eclipsing binaries):", (ng.rule_type.value_counts()).to_dict())

# false-positive estimate: the Nearby-galaxy call rate is what the rules produce on stars that cannot
# be RR Lyrae or ordinary eclipsing binaries; scale it to each field's star count
est = {}
for t, r in fp_rate.items():
    called = (new.rule_type == t).groupby(new.field_type).sum()
    expected_fp = new.groupby("field_type").size() * r
    est[t] = pd.DataFrame({"called": called, "expected_false": expected_fp.round(0)})
    print(f"{t}: calls vs false positives expected from the Nearby-galaxy rate\n", est[t].to_string(), "\n")

cols = ["match_id", "ra", "dec", "field_type", "target", "catalogue_type", "label_sources", "vsx_name", "vsx_type",
        "vsx_period", "rule_type", "tier", "alias", "grade", "rule_period", "P", "fap", "fve", "amp_P", "amp_ratio", "shape_skew",
        "rise_frac", "n_dips_2P", "dip_ratio_2P", "dbic_2P", "n_pts", "span"]
d[cols].to_parquet(f"{C}/star_rule_types.parquet", index=False)
d[cols].to_csv(f"{C}/star_rule_types.csv", index=False)
json.dump({"alias_ranges_days": ALIAS_RANGES, "confusion_catalogued": conf.to_dict(), "recall_catalogued": recall, "agreement_catalogued": prec_cat,
           "period_vs_vsx": per, "untyped_by_field": by_field.to_dict(),
           "nearby_galaxy_rate": fp_rate,
           "fp_estimate": {t: e.to_dict() for t, e in est.items()},
           "counts_all": d.rule_type.value_counts().to_dict(),
           "counts_untyped": new.rule_type.value_counts().to_dict(),
           "untyped_by_tier": pd.crosstab(new.rule_type, new.tier).to_dict(),
           "untyped_secure_by_field": pd.crosstab(new[new.tier == "secure"].field_type, new[new.tier == "secure"].rule_type).to_dict(),
           "catalogued_by_tier": {t: {"agree": int(((cat.tier == t) & (cat.rule_type == cat.catalogue_type)).sum()),
                                      "typed": int(((cat.tier == t) & cat.rule_type.isin(TYPES)).sum())}
                                  for t in ["secure", "probable", "possible"]},
           "counts_untyped_colour_confirmed": new[new.grade == "colour-confirmed"].rule_type.value_counts().to_dict()},
          open(f"{C}/star_rule_report.json", "w"), indent=1, default=str)

# ------------------------------------------------------------------ period-amplitude diagram
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
cat_p = cat[cat.rule_period.notna()]
for ax, sub, title in [(axes[0], cat_p, "Catalogued stars with a significant HCV period"),
                       (axes[1], new[new.rule_type.isin(TYPES) & new.tier.isin(["secure", "probable"])], "Untyped stars, secure + probable rule types")]:
    key = "catalogue_type" if sub is cat_p else "rule_type"
    bg = d[periodic & ~d.rule_type.isin(TYPES)]
    ax.scatter(np.log10(bg.P), bg.amp_P, s=2, c="#c3c2b7", lw=0, alpha=0.4, rasterized=True)
    for t in TYPES:
        q = sub[sub[key] == t]
        x = np.log10(q.rule_period)
        ax.scatter(x, q.amp_P, s=9, c=COLOURS[t], lw=0.3, edgecolors="#fcfcfb", label=f"{t} ({len(q)})",
                   rasterized=True)
    ax.set_title(title, fontsize=10, color="#0b0b0b")
    ax.set_xlabel("log10 period (days)", color="#52514e")
    ax.grid(color="#e8e7e3", lw=0.6); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#c3c2b7")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
axes[0].set_ylabel("Hubble amplitude, peak to peak (mag)", color="#52514e")
axes[0].set_ylim(0, 2.2)
fig.text(0.5, -0.01, "grey: other periodic HCV stars", ha="center", fontsize=8, color="#52514e")
fig.tight_layout(); fig.savefig("data/plots/star_rule_period_amplitude.png", dpi=130, bbox_inches="tight")


