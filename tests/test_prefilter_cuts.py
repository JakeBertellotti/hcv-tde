import numpy as np
import pandas as pd
import pytest

from hcv_tde.config import PrefilterConfig, ScoreConfig, TDE_INDEX
from hcv_tde.cuts import TDECuts, apply_cuts
from hcv_tde.lightcurve import LightCurve
from hcv_tde.pipeline import combine_scores
from hcv_tde.prefilter import count_reversals, evaluate, pava, unimodal_fit
from hcv_tde.template import tde_mag


def test_pava_is_monotone_and_mean_preserving():
    y = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    fit = pava(y, np.ones(5))
    assert np.all(np.diff(fit) >= 0)
    assert fit.sum() == y.sum()


def test_unimodal_fit_exact_on_unimodal_data():
    y = np.array([0, 1, 3, 5, 4, 2, 1.0])
    fit, k = unimodal_fit(y, np.ones(len(y)))
    assert np.allclose(fit, y) and k == 3


def test_reversals():
    t = np.arange(10.0) * 10
    single = np.array([22, 21, 20, 19, 20, 21, 22, 23, 23.5, 24.0])
    double = np.array([22, 20, 22, 20, 22, 20, 22, 20, 22, 20.0])
    e = np.full(10, 0.02)
    assert count_reversals(t, single, e) == 1
    assert count_reversals(t, double, e) >= 5


def test_prefilter_keeps_tde_rejects_flat_and_periodic():
    cfg = PrefilterConfig()
    t = np.arange(58000.0, 58300.0, 5.0)
    f = np.full(len(t), "ACS_F814W")
    e = np.full(len(t), 0.03)
    tde = LightCurve(t, tde_mag(t, f, 58060, 21, 20, 50, TDE_INDEX, {}), e, f)
    flat = LightCurve(t, np.full(len(t), 22.0), e, f)
    per = LightCurve(t, 22 + 1.5 * np.sin(2 * np.pi * t / 40), e, f)
    assert evaluate(tde, cfg)["passed"]
    assert not evaluate(flat, cfg)["passed"]
    assert not evaluate(per, cfg)["passed"]


def test_cuts_flag_and_nan_passes():
    df = pd.DataFrame(dict(index=[-1.7, -4.0, np.nan], sigma_rise=[20, 20, 20], tau=[50, 50, 50],
                           chi2_red=[1.0, 1.0, 1.0], delta_bic=[50, 50, 50]))
    out = apply_cuts(df, TDECuts())
    assert out["passes_cuts"].tolist() == [True, False, True]
    assert out["failed_cuts"][1] == "index"


def test_combine_scores_ordering():
    df = pd.DataFrame(dict(p_TDE=[0.9, 0.9, 0.1], chi2_red=[1.0, 8.0, 1.0], index=[-1.67, -1.67, -1.67],
                           success=[True, True, True], near_nucleus=[False, False, False],
                           passes_cuts=[True, True, True]))
    s = combine_scores(df, ScoreConfig(), TDE_INDEX, 0.5)
    assert s[0] > s[1] > 0 and s[0] > s[2]
    assert s.between(0, 1).all()


def test_prior_dominated_index_earns_nothing():
    # Same fit, but in row 1 the index error equals the prior width: the data added nothing,
    # so a TDE-like index there is just the prior coming back and must not raise the score.
    base = dict(p_TDE=[0.1, 0.1, 0.1], chi2_red=[1.0, 1.0, 1.0], index=[-1.67, -1.67, -1.67],
                success=[True, True, True], near_nucleus=[False, False, False], passes_cuts=[True, True, True])
    s = combine_scores(pd.DataFrame(base | dict(index_err=[0.1, 0.5, 0.6])), ScoreConfig(), TDE_INDEX, 0.5)
    no_index = combine_scores(pd.DataFrame(base | dict(index=[np.nan] * 3)), ScoreConfig(), TDE_INDEX, 0.5)
    assert s[0] > s[1]
    assert s[1] == pytest.approx(no_index[1]) and s[2] == pytest.approx(no_index[2])
