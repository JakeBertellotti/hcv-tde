import numpy as np
import pandas as pd
import pytest

from synthetic import make_alerce_detections
from tdeclf.features import FEATURE_COLUMNS, extract_features, fit_band, flare_model, history_features
from tdeclf.lightcurves import LightCurveStore, normalize_detections


def test_normalize_detections_drops_other_bands_and_sentinels():
    det = pd.DataFrame({"fid": [1, 2, 3], "mjd": [3.0, 1.0, 2.0], "magpsf": [18, 18.5, 19],
                        "sigmapsf": [0.1] * 3, "isdiffpos": [1, -1, 1], "distnr": [0.2, -999, 0.3]})
    lc = normalize_detections("ZTF", det)
    assert list(lc["band"]) == ["r", "g"]           # sorted by mjd, fid 3 dropped
    assert lc.loc[0, "flux"] < 0                      # negative difference flux
    assert np.isnan(lc.loc[0, "distnr"])


def test_store_caches(tmp_path):
    class FakeClient:
        calls = 0

        def query_detections(self, oid, format):
            FakeClient.calls += 1
            return make_alerce_detections(np.random.default_rng(0), True)

    store = LightCurveStore(tmp_path, client=FakeClient())
    assert store.download_all(["ZTF1", "ZTF2", "ZTF1"]) == []
    store.get("ZTF1")
    assert FakeClient.calls == 2
    assert store.has("ZTF2") and len(store.get("ZTF2")) > 0


def test_store_does_not_cache_failures(tmp_path):
    class Broken:
        def query_detections(self, oid, format):
            raise ConnectionError("down")

    store = LightCurveStore(tmp_path, client=Broken(), retries=1)
    assert store.download_all(["ZTF1"]) == ["ZTF1"]
    assert not store.has("ZTF1")


def test_fit_recovers_parameters():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(-60, 250, 60))
    true = (np.log10(500.0), 0.0, np.log10(20.0), 5 / 3, np.log10(30.0))
    f = flare_model(t, *true)
    fit = fit_band(t, f + rng.normal(0, 5, len(t)), np.full(len(t), 5.0))
    assert fit.ok
    assert fit.params[1] == pytest.approx(0.0, abs=3)
    assert 10 ** fit.params[2] == pytest.approx(20.0, rel=0.2)
    assert fit.params[3] == pytest.approx(5 / 3, abs=0.4)


def test_fit_too_few_points():
    assert not fit_band([1, 2, 3], [1, 2, 1], [0.1] * 3, min_points=5).ok


def test_features_separate_tde_from_sn():
    rng = np.random.default_rng(2)

    def class_medians(is_tde):
        rows = [extract_features(normalize_detections("x", make_alerce_detections(rng, is_tde)))[0]
                for _ in range(20)]
        assert set(FEATURE_COLUMNS) <= set(rows[0])
        return pd.DataFrame(rows)[FEATURE_COLUMNS].median()  # NaN-skipping

    tde, sn = class_medians(True), class_medians(False)
    assert tde["g_rise_time"] > sn["g_rise_time"]
    assert tde["g_decay_index"] < sn["g_decay_index"]
    assert tde["peak_gr"] < sn["peak_gr"]
    assert tde["host_offset"] < sn["host_offset"]
    assert tde["color_slope"] < sn["color_slope"]


def test_color_slope_never_extrapolates():
    # g stops 3 d after peak and there are too few colour pairs: no slope beats a made-up one.
    rng = np.random.default_rng(2)
    make_alerce_detections(rng, True)
    lc = normalize_detections("b", make_alerce_detections(rng, False))
    assert np.isnan(extract_features(lc)[0]["color_slope"])


def test_real_post_peak_lightcurve_has_sane_colour():
    # ZTF18aamigmk (SN Ia) was only caught after peak. An unbounded fit put the
    # r-band peak before the data with a 1-day rise, giving g-r = -23.8.
    from pathlib import Path
    lc = pd.read_parquet(Path(__file__).parent / "data" / "ZTF18aamigmk.parquet")
    f, _ = extract_features(lc)
    assert abs(f["peak_gr"]) < 1.0
    assert np.isnan(f["g_rise_time"])  # no pre-peak data: rise is unconstrained


def test_history_features_count_repeat_activity():
    def lc(times, flux):
        return pd.DataFrame({"mjd": times, "flux": flux})

    once = lc(np.arange(0, 120, 4.0), np.r_[np.linspace(10, 100, 10), np.linspace(100, 10, 20)])
    h = history_features(once)
    assert h["n_episodes"] == 1 and h["pre_flare_det"] == 0 and h["det_span"] == 116

    # three seasons a year apart, brightest in the last: two earlier episodes before the flare
    t = np.concatenate([np.arange(0, 60, 5.0), np.arange(365, 425, 5.0), np.arange(730, 790, 5.0)])
    f = np.r_[np.full(12, 20.0), np.full(12, 30.0), np.full(12, 50.0)]
    f[-6] = 80.0
    h = history_features(lc(t, f))
    assert h["n_episodes"] == 3 and h["pre_flare_det"] == 24
