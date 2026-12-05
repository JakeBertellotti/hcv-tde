import numpy as np
import pandas as pd
import pytest

from synthetic import make_alerce_detections
from tdeclf.lightcurves import normalize_detections
from tdeclf.rubin import ZP_NJY, cadences, resample, to_ztf_format

hcv_transfer = pytest.importorskip("hcv_tde.transfer")


def test_to_ztf_format_converts_njy_to_ab_mag():
    # 3631 Jy = AB mag 0; 1 microjansky = 23.9 mag; 1000 nJy = 1 microjansky.
    lc = to_ztf_format("x", [1.0, 2.0], ["g", "r"], [1000.0, -500.0], [10.0, 10.0])
    assert lc.loc[0, "mag"] == pytest.approx(23.9) and lc.loc[0, "flux"] == pytest.approx(1.0)
    assert np.isnan(lc.loc[1, "mag"]) and lc.loc[1, "isdiffpos"] == -1      # negative difference flux
    assert lc.loc[0, "mag_err"] == pytest.approx(1.0857 * 0.01)


def test_cadences_keep_rubin_bands_and_enough_points():
    src = pd.DataFrame({"diaObjectId": [1] * 6 + [2] * 3, "mjd": range(9), "band": list("ugrizy") + list("grr"),
                        "flux_err_njy": [100.0] * 9})
    cad = cadences(src, min_points=5)
    assert len(cad) == 1 and list(cad[0]["band"]) == list("ugrizy")


def _template():
    rng = np.random.default_rng(1)
    lc = normalize_detections("tde", make_alerce_detections(rng, True))
    return hcv_transfer.build_template(lc, "tde", "TDE", hcv_transfer.TransferConfig(min_pre_peak_days=0))


def test_resample_uses_only_real_epochs_and_5_sigma_detections():
    tpl = _template()
    assert tpl is not None
    t = np.arange(61000.0, 61300.0, 3.0)
    cad = pd.DataFrame({"mjd": t, "band": np.resize(list("gri"), len(t)), "flux_err_njy": np.full(len(t), 200.0)})
    rng = np.random.default_rng(0)
    got = None
    for _ in range(50):
        lc, m_peak = resample(tpl, cad, rng, distnr=0.2)
        if lc is not None:
            got = lc
            break
    assert got is not None
    assert set(got["mjd"]) <= set(t) and set(got["band"]) <= {"g", "r", "i"}
    snr = np.abs(got["flux"] * 1000) / (got["flux_err"] * 1000)
    assert (snr >= 5).all()
    assert (got["distnr"] == 0.2).all()


def test_resample_too_faint_gives_nothing():
    tpl = _template()
    t = np.arange(61000.0, 61300.0, 3.0)
    cad = pd.DataFrame({"mjd": t, "band": "r", "flux_err_njy": np.full(len(t), 10 ** (-0.4 * (22.0 - ZP_NJY)))})
    lc, _ = resample(tpl, cad, np.random.default_rng(0), peak_mag_range=(26.0, 26.5))   # far below the noise
    assert lc is None
