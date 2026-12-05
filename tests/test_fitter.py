import numpy as np
import pytest

from hcv_tde.config import FitConfig, TDE_INDEX
from hcv_tde.lightcurve import LightCurve
from hcv_tde.template import MIN_LOG10_SHAPE, TDEFitter, log10_shape, tde_mag

TRUE = dict(t_peak=58060.0, m_peak=21.0, sigma=20.0, tau=50.0, p=TDE_INDEX)


def make_lc(rng=None, filters=("ACS_F814W",), offsets=None, noise=0.0, rise="gaussian",
            t=None, **over):
    par = {**TRUE, **over}
    t = np.arange(58000.0, 58300.0, 5.0) if t is None else np.asarray(t, float)
    filt = np.array([filters[i % len(filters)] for i in range(len(t))])
    offsets = offsets or {f: 0.0 for f in filters}
    mag = tde_mag(t, filt, par["t_peak"], par["m_peak"], par["sigma"], par["tau"], par["p"], offsets, rise)
    err = np.full(len(t), max(noise, 0.01))
    if noise:
        mag = mag + (rng or np.random.default_rng(1)).normal(0, noise, len(t))
    return LightCurve(t, mag, err, filt)


class TestShape:
    def test_peak_is_zero_and_continuous(self):
        for rise in ("gaussian", "exponential"):
            v = log10_shape(np.array([59.999, 60.0, 60.001]), 60.0, 10.0, 30.0, -5 / 3, rise)
            assert np.allclose(v, 0.0, atol=1e-3)

    def test_decay_slope_matches_index(self):
        t = np.array([1e3, 1e4])          # far past peak, shape -> (t/tau)^p, one decade apart
        v = log10_shape(t, 0.0, 10.0, 1.0, -1.2)
        assert (v[1] - v[0]) == pytest.approx(-1.2, rel=1e-3)

    def test_floor(self):
        v = log10_shape(np.array([-1e4]), 0.0, 5.0, 30.0, -1.0)
        assert v[0] == MIN_LOG10_SHAPE

    def test_bad_rise(self):
        with pytest.raises(ValueError):
            log10_shape(np.array([0.0]), 0.0, 1.0, 1.0, -1.0, "linear")


class TestFit:
    def test_recovers_noiseless_single_filter(self):
        r = TDEFitter().fit(make_lc())
        assert r.success
        assert r.t_peak == pytest.approx(TRUE["t_peak"], abs=1.0)
        assert r.index == pytest.approx(TRUE["p"], abs=0.05)
        assert r.m_peak == pytest.approx(TRUE["m_peak"], abs=0.02)
        assert r.chi2_red < 0.1

    @pytest.mark.parametrize("p_true", [-1.0, -1.67, -2.5])
    def test_recovers_index_with_noise(self, p_true):
        rng = np.random.default_rng(7)
        lc = make_lc(rng, noise=0.03, p=p_true, t=np.arange(58000.0, 58600.0, 6.0))
        r = TDEFitter().fit(lc)
        assert r.index == pytest.approx(p_true, abs=0.3)
        assert 0.3 < r.chi2_red < 3.0

    def test_per_filter_offsets(self):
        filters = ("ACS_F435W", "ACS_F606W", "ACS_F814W")
        offsets = {"ACS_F435W": -0.6, "ACS_F606W": -0.25, "ACS_F814W": 0.0}
        lc = make_lc(np.random.default_rng(3), filters=filters, offsets=offsets, noise=0.02,
                     t=np.arange(58000.0, 58300.0, 2.0))
        r = TDEFitter().fit(lc)
        ref = r.ref_filter
        for f in filters:
            assert r.offsets[f] - r.offsets[ref] == pytest.approx(offsets[f] - offsets[ref], abs=0.05)
        assert r.index == pytest.approx(TRUE["p"], abs=0.3)

    def test_single_point_filter_offset_is_fixed(self):
        lc = make_lc()
        lc = LightCurve(np.append(lc.t, 58100.0), np.append(lc.mag, 22.0), np.append(lc.err, 0.01),
                        np.append(lc.filt, "WFC3_F160W"))
        r = TDEFitter().fit(lc)
        assert r.success and "WFC3_F160W" in r.offsets
        assert r.dof == len(lc) - 5

    def test_exponential_rise(self):
        lc = make_lc(rise="exponential", sigma=8.0, noise=0.02)
        r = TDEFitter(FitConfig(rise="exponential")).fit(lc)
        assert r.rise == "exponential"
        assert r.t_peak == pytest.approx(TRUE["t_peak"], abs=3.0)
        assert r.sigma_rise == pytest.approx(8.0, rel=0.3)

    def test_best_rise_picks_lower_chi2(self):
        lc = make_lc(rise="exponential", sigma=8.0, noise=0.02)
        best = TDEFitter(FitConfig(rise="best")).fit(lc)
        gauss = TDEFitter(FitConfig(rise="gaussian")).fit(lc)
        assert best.chi2 <= gauss.chi2 + 1e-6

    def test_prior_pulls_poorly_constrained_index(self):
        # Only a short stretch of decline: index weakly constrained by data.
        t = np.concatenate([np.arange(58000.0, 58060.0, 5.0), [58070.0, 58075.0]])
        lc = make_lc(np.random.default_rng(11), noise=0.05, p=-3.0, t=t)
        tight = TDEFitter(FitConfig(index_prior_sigma=0.05)).fit(lc)
        loose = TDEFitter(FitConfig(index_prior_sigma=10.0)).fit(lc)
        assert abs(tight.index - TDE_INDEX) <= abs(loose.index - TDE_INDEX) + 1e-6
        assert tight.index == pytest.approx(TDE_INDEX, abs=0.15)

    def test_index_stays_in_bounds(self):
        r = TDEFitter().fit(make_lc(p=-4.9))
        lo, hi = FitConfig().index_bounds
        assert lo <= r.index <= hi

    def test_tde_beats_constant(self):
        r = TDEFitter().fit(make_lc(noise=0.03))
        assert r.delta_bic > 100

    def test_flat_lightcurve_does_not_prefer_tde(self):
        rng = np.random.default_rng(5)
        t = np.arange(58000.0, 58300.0, 5.0)
        lc = LightCurve(t, 22 + rng.normal(0, 0.03, len(t)), np.full(len(t), 0.03), np.full(len(t), "ACS_F814W"))
        r = TDEFitter().fit(lc)
        assert r.delta_bic < 10

    def test_too_few_points(self):
        lc = make_lc(t=[58000.0, 58050.0, 58100.0])
        assert not TDEFitter().fit(lc).success

    def test_model_reproduces_data(self):
        lc = make_lc(filters=("ACS_F606W", "ACS_F814W"), offsets={"ACS_F606W": -0.3, "ACS_F814W": 0.0})
        r = TDEFitter().fit(lc)
        assert np.max(np.abs(r.model(lc.t, lc.filt) - lc.mag)) < 0.05
