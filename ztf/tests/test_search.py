import json

import numpy as np
import pandas as pd
import pytest

from synthetic import make_sample
from tdeclf.dataset import build_dataset
from tdeclf.features import FEATURE_COLUMNS, build_feature_table
from tdeclf.search import _paged, featurize, final_model, median_params, tns_labels


def test_tns_labels_match_by_ztf_internal_name(tmp_path):
    tns = tmp_path / "tns.csv"
    with open(tns, "w") as f:
        f.write('"2026-10-01 00:00:00"\n')
        pd.DataFrame({"objid": [1, 2, 3], "name_prefix": ["TDE", "SN", "AT"], "name": ["2024a", "2024b", "2024c"],
                      "type": ["TDE-H", "SN Ia", None],
                      "internal_names": ["ZTF24aaaaaaa, ATLAS24x", "ZTF24bbbbbbb", "ZTF24ccccccc"]}).to_csv(f, index=False)
    pool = pd.DataFrame({"oid": ["ZTF24aaaaaaa", "ZTF24bbbbbbb", "ZTF24ccccccc", "ZTF24ddddddd"]})
    out = tns_labels(pool, tns).set_index("oid")
    assert out.loc["ZTF24aaaaaaa", "tns_type"] == "TDE-H" and out.loc["ZTF24aaaaaaa", "tns_name"] == "TDE 2024a"
    assert out.loc["ZTF24bbbbbbb", "tns_type"] == "SN Ia"
    assert pd.isna(out.loc["ZTF24ccccccc", "tns_type"])        # unclassified on TNS
    assert pd.isna(out.loc["ZTF24ddddddd", "tns_type"])        # not on TNS


def test_median_params(tmp_path):
    f = tmp_path / "bp.json"
    f.write_text(json.dumps({"params": [{"n_estimators": 100, "learning_rate": 0.1},
                                        {"n_estimators": 300, "learning_rate": 0.02},
                                        {"n_estimators": 200, "learning_rate": 0.05}]}))
    p = median_params(f)
    assert p == {"n_estimators": 200, "learning_rate": 0.05} and isinstance(p["n_estimators"], int)


def test_featurize_and_final_model():
    labels, lcs = make_sample(n=60, tde_frac=0.25, seed=3)
    data = build_dataset(build_feature_table(labels, lcs), None, max_peak_mag=None)
    model = final_model(data, dict(n_estimators=50, num_leaves=7, min_child_samples=3), seed=0)
    f = featurize(labels["oid"], lcs, {})
    assert set(FEATURE_COLUMNS) <= set(f.columns) and len(f) > 0
    p = model.predict_proba(f[FEATURE_COLUMNS].astype(float))[:, 1]
    tde = f["oid"].isin(labels.loc[labels["is_tde"], "oid"])
    assert p[tde.to_numpy()].mean() > p[~tde.to_numpy()].mean()


def test_featurize_empty():
    f = featurize(["ZTFnone"], {}, {})
    assert f.empty and "oid" in f.columns and set(FEATURE_COLUMNS) <= set(f.columns)


def test_paged_stops_on_short_page():
    class Fake:
        calls = 0

        def query_objects(self, page, page_size, format, **q):
            Fake.calls += 1
            n = page_size if page < 3 else 2
            return pd.DataFrame({"oid": [f"o{page}_{i}" for i in range(n)]})

    out = _paged(Fake(), page_size=5, classifier="x", class_name="y")
    assert len(out) == 12 and Fake.calls == 3
