import numpy as np
import pandas as pd
import pytest

from tdeclf.labels import add_repeat_negatives, angular_sep_arcsec, build_labels, is_tde_type, load_bts, load_tns, parse_coord


def test_parse_coord():
    assert parse_coord("12:00:00", is_ra=True) == pytest.approx(180.0)
    assert parse_coord("-00:30:00", is_ra=False) == pytest.approx(-0.5)
    assert parse_coord("+45:30:36", is_ra=False) == pytest.approx(45.51)
    assert parse_coord(123.4, is_ra=True) == pytest.approx(123.4)


def test_tde_type():
    assert all(map(is_tde_type, ["TDE", "TDE-H-He", "tde-featureless"]))
    assert not any(map(is_tde_type, ["SN Ia", "-", None, float("nan")]))


def test_angular_sep():
    assert angular_sep_arcsec(10, 0, 10, 1 / 3600) == pytest.approx(1.0, rel=1e-6)


@pytest.fixture
def catalogues(tmp_path):
    bts = tmp_path / "bts.csv"
    pd.DataFrame({
        "ZTFID": ["ZTF20aaaaaaa", "ZTF20bbbbbbb", "ZTF20ccccccc", "ZTF20ddddddd", "ZTF20eeeeeee"],
        "IAUID": ["SN 2020a", "AT 2020b", "SN 2020c", "AT 2020d", "-"],
        "RA": ["01:00:00.0", "02:00:00.0", "03:00:00.0", "04:00:00.0", "05:00:00.0"],
        "Dec": ["+10:00:00", "+20:00:00", "+30:00:00", "+40:00:00", "+50:00:00"],
        "type": ["SN Ia", "TDE", "SN II", "-", "-"],
    }).to_csv(bts, index=False)

    tns = tmp_path / "tns.csv"
    rows = pd.DataFrame({
        "objid": [1, 2, 3, 4, 5],
        "name": ["2020b", "2020c", "2020dd", "2021x", "2021y"],
        "ra": [30.0, 45.0, 60.0 + 0.5 / 3600, 100.0, 110.0],
        "declination": [20.0, 30.0, 40.0, -5.0, -6.0],
        "type": ["TDE-H", "TDE", "TDE-He", "TDE", "SN Ia"],
        "internal_names": ["ZTF20bbbbbbb", "", "ATLAS20x", "ZTF21fffffff, ATLAS21y", "ZTF21ggggggg"],
    })
    with open(tns, "w") as f:  # official dump: timestamp line before the header
        f.write('"2026-10-01 00:00:00"\n')
        rows.to_csv(f, index=False)
    return bts, tns


def test_build_labels(catalogues):
    bts, tns = catalogues
    labels = build_labels(load_bts(bts), load_tns(tns), match_radius_arcsec=2.0).set_index("oid")

    assert labels.loc["ZTF20bbbbbbb", "is_tde"]                        # matched by ZTF ID
    assert labels.loc["ZTF20bbbbbbb", "source"] == "bts+tns"
    assert labels.loc["ZTF20ccccccc", "is_tde"]                        # IAU match; conflict, TNS wins
    assert labels.loc["ZTF20ddddddd", "is_tde"]                        # positional match rescues unclassified
    assert labels.loc["ZTF21fffffff", "source"] == "tns"               # new TNS-only TDE
    assert "ZTF21ggggggg" not in labels.index                          # non-TDE TNS rows ignored
    assert "ZTF20eeeeeee" not in labels.index                          # unclassified dropped
    assert not labels.loc["ZTF20aaaaaaa", "is_tde"]
    assert labels["is_tde"].sum() == 4


def test_conflict_policy_bts(catalogues):
    bts, tns = catalogues
    labels = build_labels(load_bts(bts), load_tns(tns), conflict_policy="bts").set_index("oid")
    assert not labels.loc["ZTF20ccccccc", "is_tde"]


def test_cone_fallback(catalogues):
    bts, tns = catalogues

    class FakeAlerce:
        def query_objects(self, ra, dec, radius, format):
            return pd.DataFrame({"oid": ["ZTF20far", "ZTF20near"], "meanra": [ra + 0.01, ra],
                                 "meandec": [dec, dec + 1e-5]})

    tns_df = load_tns(tns)
    tns_df["ztf_ids"] = [[] if n == "2021x" else ids for n, ids in zip(tns_df["tns_name"], tns_df["ztf_ids"])]
    labels = build_labels(load_bts(bts), tns_df, alerce_client=FakeAlerce())
    assert "ZTF20near" in set(labels["oid"])


def test_add_repeat_negatives_skips_labelled_and_unnamed():
    labels = pd.DataFrame({"oid": ["ZTF20aaaaaaa"], "is_tde": [True], "source": ["bts"]})
    tns_all = pd.DataFrame({
        "tns_name": ["2020q", "2021r", "2021s", "2021t"], "ra": [1.0, 2.0, 3.0, 4.0], "dec": [0.0] * 4,
        "tns_type": ["AGN", "CV", "SN Ia", "QSO"],
        "ztf_ids": [["ZTF20aaaaaaa"], ["ZTF21bbbbbbb"], ["ZTF21ccccccc"], []],
    })
    out = add_repeat_negatives(labels, tns_all).set_index("oid")
    assert list(out.index) == ["ZTF20aaaaaaa", "ZTF21bbbbbbb"]          # labelled kept as is; SN and unnamed skipped
    assert out.loc["ZTF21bbbbbbb", "source"] == "tns_neg" and not out.loc["ZTF21bbbbbbb", "is_tde"]
    assert out.loc["ZTF20aaaaaaa", "is_tde"]
