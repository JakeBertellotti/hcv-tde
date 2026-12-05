"""Final HCV star types: physics-rule types (rule_types.py) adjusted by what the external checks showed
(check_external.py), with a reliability note per call.

  eclipsing binary       kept; OGLE confirmed type and period for every match in the bulge
  Cepheid                kept, but reliability depends on the field: ~70% of calls in Cepheid host galaxies
                         are catalogued Cepheids; none of the bulge calls were (OGLE); untested elsewhere
  RR Lyrae, short-period pulsator
                         relabelled "short-period variable, type uncertain": in the bulge these calls were
                         OGLE eclipsing binaries, in distant galaxies aliased Cepheids. The light-curve
                         shape type is kept in shape_type.
  long-period / Mira     kept, untested (few calls)

Writes data/classify/star_types_final.parquet (+ .csv) and prints the counts.
"""
import numpy as np
import pandas as pd

C = "data/classify"
SHORT = "short-period variable, type uncertain"

d = pd.read_parquet(f"{C}/star_rule_types.parquet")
x = pd.read_csv(f"{C}/external_matches.csv", low_memory=False,
                usecols=["match_id", "check", "ext_cat", "ext_id", "ext_type", "ext_period", "sep"])
x = x.sort_values("sep").drop_duplicates("match_id")
d = d.merge(x, on="match_id", how="left")

d["shape_type"] = d.rule_type
d["star_type"] = d.rule_type.replace({"RR Lyrae": SHORT, "short-period pulsator": SHORT})

host = d.field_type.eq("Nearby galaxy")
notes = {
    "eclipsing binary": "reliable: OGLE confirmed type and period for all 110 bulge matches",
    SHORT: "a real short-period variable, but RR Lyrae / delta Sct shapes were mostly binaries or aliased Cepheids",
    "long-period / Mira": "untested (few calls)",
}
d["reliability"] = d.star_type.map(notes).fillna("")
cep = d.star_type.eq("Cepheid")
d.loc[cep & host, "reliability"] = "about 70% of such calls are catalogued Cepheids (SH0ES, M101, NGC 4258)"
d.loc[cep & d.field_type.str.startswith("Milky Way"), "reliability"] = \
    "unreliable: none of the bulge calls is an OGLE Cepheid; type II Cepheids are rare"
d.loc[cep & d.field_type.isin(["Local Group galaxy", "Magellanic Clouds"]), "reliability"] = "untested"

d["confirmed_by"] = np.where(d.ext_type.notna() & (
    (d.ext_type == d.shape_type) | ((d.shape_type == "eclipsing binary") & (d.ext_type == "ellipsoidal binary"))),
    d.ext_cat + " " + d.ext_id.astype(str), "")

cols = ["match_id", "ra", "dec", "field_type", "target", "catalogue_type", "vsx_name", "star_type", "tier",
        "reliability", "confirmed_by", "shape_type", "rule_period", "amp_P", "amp_ratio", "fap", "alias",
        "ext_cat", "ext_id", "ext_type", "ext_period", "n_pts", "span"]
out = d[cols]
out.to_parquet(f"{C}/star_types_final.parquet", index=False)
out.to_csv(f"{C}/star_types_final.csv", index=False)

new = out[out.catalogue_type.isna()]
typed = ["eclipsing binary", "Cepheid", SHORT, "long-period / Mira"]
print("untyped stars, final type by tier\n", pd.crosstab(new.star_type, new.tier).to_string(), "\n")
sp = new[new.star_type.isin(typed) & new.tier.isin(["secure", "probable"])]
print("untyped, secure + probable, by field\n", pd.crosstab(sp.field_type, sp.star_type).to_string(), "\n")
print("calls confirmed by an external catalogue:", (out.confirmed_by != "").sum(),
      " of which previously untyped:", (new.confirmed_by != "").sum())
