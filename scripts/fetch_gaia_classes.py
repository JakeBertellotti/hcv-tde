"""Gaia DR3 star classes for the HCV sources that have a Gaia counterpart: the variability
classifier (vari_classifier_result) and astrophysical parameters (spectral type, Teff, logg,
evolutionary stage). Joined by Gaia source_id on the ESA archive (position joins there were
failing in Nov 2026; ID joins work)."""
import numpy as np, pandas as pd
from astropy.table import Table
from astroquery.gaia import Gaia

g = pd.read_parquet("data/classify/gaia_matches.parquet")
ids = np.unique(g.source_id.astype(np.int64).values)
Table({"sid": ids}).write("data/classify/gaia/ids.xml", format="votable", overwrite=True)
q = """SELECT u.sid AS source_id, v.best_class_name AS gaia_var_class, v.best_class_score AS gaia_var_score,
  a.spectraltype_esphs AS gaia_sptype, a.teff_gspphot AS gaia_teff, a.logg_gspphot AS gaia_logg,
  a.mh_gspphot AS gaia_mh, a.evolstage_flame AS gaia_evolstage, a.classprob_dsc_combmod_whitedwarf AS gaia_p_wd,
  a.classprob_dsc_combmod_binarystar AS gaia_p_binary
FROM tap_upload.ids AS u
LEFT JOIN gaiadr3.vari_classifier_result AS v ON v.source_id = u.sid
LEFT JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = u.sid"""
r = Gaia.launch_job_async(q, upload_resource="data/classify/gaia/ids.xml", upload_table_name="ids").get_results().to_pandas()
for c in r.columns:
    if r[c].dtype == object:
        r[c] = r[c].astype(str).replace({"None": None, "nan": None, "": None})
r.to_parquet("data/classify/gaia_classes.parquet", index=False)
print(len(r), "Gaia sources;", r.gaia_var_class.notna().sum(), "with a variability class;",
      r.gaia_sptype.notna().sum(), "with a spectral type")
print(r.gaia_var_class.value_counts().to_string())
print(r.gaia_sptype.value_counts().to_string())
