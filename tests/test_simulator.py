import numpy as np
import pytest

from hcv_tde.config import PrefilterConfig, SimConfig
from hcv_tde.lightcurve import filter_wavelength_nm
from hcv_tde.prefilter import evaluate
from hcv_tde.simulator import (LAM_REF, MODELS, Cadence, bb_color, model_agn, model_periodic,
                               model_tde, random_cadence, simulate, simulate_batch,
                               simulate_training_set)


def dense_cadence(n=120, filters=("ACS_F475W", "ACS_F814W"), base=22.0, err=0.02):
    t = np.repeat(np.linspace(50000, 50600, n // len(filters)), len(filters))
    f = np.tile(filters, n // len(filters))
    return Cadence(t, f, np.full(len(t), err), np.full(len(t), base))


class TestFilters:
    @pytest.mark.parametrize("name,nm", [("ACS_F814W", 814), ("WFC3_F160W", 1600), ("WFC3_F110W", 1100),
                                         ("WFPC2_F555W", 555), ("WFC3_F275W", 275), ("ACS_F850LP", 850)])
    def test_wavelengths(self, name, nm):
        assert filter_wavelength_nm(name) == nm


class TestColour:
    def test_zero_at_reference(self):
        assert bb_color(LAM_REF, 20000) == pytest.approx(0.0, abs=1e-12)

    def test_hot_is_blue(self):
        assert bb_color(435, 30000) < 0 < bb_color(435, 4000)

    def test_hotter_is_bluer(self):
        assert bb_color(435, 30000) < bb_color(435, 10000)


class TestModels:
    @pytest.mark.parametrize("cls", list(MODELS))
    def test_models_finite(self, cls):
        rng = np.random.default_rng(0)
        t = np.linspace(0, 500, 200)
        lam = np.full(200, 600.0)
        m, params = MODELS[cls](rng, t, lam, 22.0, 100.0)
        assert m.shape == t.shape and np.all(np.isfinite(m))
        assert isinstance(params, dict)

    def test_tde_single_peak_at_t0(self):
        rng = np.random.default_rng(1)
        t = np.linspace(0, 600, 601)
        m, p = model_tde(rng, t, np.full(len(t), LAM_REF), 20.0, 200.0)
        k = np.argmin(m)
        assert abs(t[k] - 200.0) <= 1.0
        assert np.all(np.diff(m[: k + 1]) <= 1e-9)      # brightening (mag falling) before peak
        assert np.all(np.diff(m[k:]) >= -1e-9)          # fading after
        assert -3.0 <= p["index"] <= -0.8

    def test_tde_index_distribution(self):
        rng = np.random.default_rng(2)
        t, lam = np.array([0.0]), np.array([600.0])
        idx = [model_tde(rng, t, lam, 20.0, 0.0)[1]["index"] for _ in range(2000)]
        assert np.mean(idx) == pytest.approx(-5 / 3, abs=0.03)

    def test_periodic_repeats(self):
        rng = np.random.default_rng(3)
        t = np.linspace(0, 50, 100)
        lam = np.full(len(t), 600.0)
        state = rng.bit_generator.state
        m1, p = model_periodic(rng, t, lam, 20.0, 0.0)
        rng.bit_generator.state = state
        m2, _ = model_periodic(rng, t + p["period"], lam, 20.0, 0.0)
        assert np.allclose(m1, m2, atol=1e-6)

    def test_agn_drw_variance(self):
        rng = np.random.default_rng(4)
        t = np.linspace(0, 1e6, 4000)           # spacing ~ tau: many independent samples
        lam = np.full(len(t), LAM_REF)
        m, p = model_agn(rng, t, lam, 20.0, 0.0)
        assert np.var(m) == pytest.approx(p["sf_inf"] ** 2 / 2, rel=0.3)

    def test_agn_shares_signal_across_filters_at_same_time(self):
        rng = np.random.default_rng(5)
        t = np.array([0.0, 0.0, 100.0, 100.0])
        lam = np.array([LAM_REF, LAM_REF, LAM_REF, LAM_REF])
        m, _ = model_agn(rng, t, lam, 20.0, 0.0)
        assert m[0] == m[1] and m[2] == m[3]


class TestResampling:
    @pytest.mark.parametrize("cls", list(MODELS))
    def test_uses_real_cadence(self, cls):
        cad = dense_cadence()
        lc, params = simulate(cls, cad, np.random.default_rng(6))
        if lc is None:
            pytest.skip("source fell below detection for this draw")
        assert set(lc.t) <= set(cad.t)
        assert set(lc.filters) <= set(cad.filt)
        assert params["cls"] == cls

    def test_error_scales_with_brightness(self):
        cad = dense_cadence(err=0.05)
        lc, _ = simulate("TDE", cad, np.random.default_rng(7))
        assert lc is not None
        # Background-limited: err / ref_err == 10^(0.4 (m_true - m_ref)); brighter -> smaller.
        o = np.argsort(lc.mag)
        assert np.corrcoef(lc.mag[o], np.log10(lc.err[o]))[0, 1] > 0.9

    def test_non_detections_dropped(self):
        cad = dense_cadence(base=25.0, err=0.3)
        for seed in range(20):
            lc, _ = simulate("TDE", cad, np.random.default_rng(seed), det_err_limit=0.5)
            if lc is not None:
                assert np.all(lc.err <= 0.5)

    def test_deterministic(self):
        cad = dense_cadence()
        a, _ = simulate("SNIa", cad, np.random.default_rng(8))
        b, _ = simulate("SNIa", cad, np.random.default_rng(8))
        assert np.array_equal(a.mag, b.mag)

    def test_noise_level(self, monkeypatch):
        # A constant source isolates the injected noise: pulls should be unit Gaussian.
        monkeypatch.setitem(MODELS, "Const", lambda rng, t, lam, m_ref, t0: (np.full(len(t), m_ref), {}))
        cad = dense_cadence(n=2000, err=0.05)
        lc, p = simulate("Const", cad, np.random.default_rng(9))
        pull = (lc.mag - p["m_ref"]) / lc.err
        assert np.std(pull) == pytest.approx(1.0, abs=0.08)
        assert np.mean(pull) == pytest.approx(0.0, abs=0.08)


class TestBatch:
    def test_prefiltered_batch_passes_prefilter(self):
        pcfg = PrefilterConfig()
        cfg = SimConfig(n_per_class=5, apply_prefilter=True)
        cads = [dense_cadence()] * 3 + [random_cadence(np.random.default_rng(s)) for s in range(2)]
        out = simulate_batch("TDE", cads, 5, cfg, pcfg, seed=1)
        assert len(out) == 5
        assert all(evaluate(lc, pcfg)["passed"] for lc, _ in out)

    def test_training_set_labels(self):
        cfg = SimConfig(n_per_class=4, apply_prefilter=False)
        cads = [dense_cadence()]
        sims = simulate_training_set(cads, cfg, PrefilterConfig(), n_jobs=1)
        labels = [p["cls"] for _, p in sims]
        assert sorted(set(labels)) == sorted(cfg.classes)
        assert len({lc.source_id for lc, _ in sims}) == len(sims)
