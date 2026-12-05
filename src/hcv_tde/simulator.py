"""Simulated light curves for TDEs, SNe Ia, SNe II, AGN and periodic variables.

Each class is a function ``(rng, t, lam_nm, m_ref) -> (mag, params)`` that returns
noiseless magnitudes at times ``t`` in filters with wavelengths ``lam_nm``. Simulations are
then resampled onto a real HCV cadence: real epochs, real filters and an error model scaled
from the real errors (background-limited: sigma_mag grows as 10^(0.4 dm)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PrefilterConfig, SimConfig, TDE_INDEX
from .lightcurve import LightCurve, filter_wavelength_nm
from .prefilter import evaluate as prefilter_evaluate
from .template import log10_shape

HC_OVER_K = 1.4388e7  # nm K
LAM_REF = 600.0


def bb_color(lam_nm, temp_k) -> np.ndarray:
    """Blackbody AB-like colour m(lam) - m(LAM_REF) at temperature T (f_nu ratio)."""
    lam = np.asarray(lam_nm, float)
    temp = np.asarray(temp_k, float)

    def log_bnu(x):
        return -3 * np.log10(x) - np.log10(np.expm1(HC_OVER_K / (x * temp)))

    return -2.5 * (log_bnu(lam) - log_bnu(LAM_REF))


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# --------------------------------------------------------------------------- class models

def model_tde(rng, t, lam, m_ref, t0):
    rise = "gaussian" if rng.random() < 0.6 else "exponential"
    p = float(np.clip(rng.normal(TDE_INDEX, 0.25), -3.0, -0.8))
    sigma = _logu(rng, 5, 60) if rise == "gaussian" else _logu(rng, 3, 30)
    tau = _logu(rng, 20, 200)
    temp = rng.uniform(1.5e4, 4.0e4)
    cooling = rng.uniform(0, 20)  # K/day, TDEs cool little
    temp_t = np.clip(temp - cooling * np.clip(t - t0, 0, None), 1.0e4, None)
    m = m_ref - 2.5 * log10_shape(t, t0, sigma, tau, p, rise) + bb_color(lam, temp_t)
    return m, dict(rise=rise, index=p, sigma=sigma, tau=tau, temp=temp)


def model_snia(rng, t, lam, m_ref, t0):
    tr, tf = rng.uniform(1, 4), rng.uniform(15, 40)
    f_tail, t_tail = rng.uniform(0.05, 0.2), rng.uniform(60, 110)
    def bazin(dt):
        sig = 1 / (1 + np.exp(np.clip(-dt / tr, -50, 50)))
        return sig * (np.exp(np.clip(-dt / tf, -50, 50)) + f_tail * np.exp(np.clip(-dt / t_tail, -50, 50)))

    dt = t - t0
    flux = bazin(dt) / bazin(np.linspace(-20, 60, 801)).max()   # peak at m_ref
    temp = np.where(dt < 0, 11000.0, np.maximum(6000.0, 11000.0 - 170.0 * dt))
    m = m_ref - 2.5 * np.log10(np.clip(flux, 1e-6, None)) + bb_color(lam, temp)
    return m, dict(t_rise=tr, t_fall=tf)


def model_snii(rng, t, lam, m_ref, t0):
    tr = rng.uniform(2, 8)
    plateau, slope = rng.uniform(70, 120), rng.uniform(0.0, 0.015)
    drop, width = rng.uniform(1.5, 3.0), rng.uniform(5, 20)
    dt = t - t0
    m = np.where(dt < 0, -2.5 * np.log10(np.exp(np.clip(dt / tr, -14, 0))), 0.0)
    after = dt >= 0
    m[after] = (slope * dt[after]
                + drop / (1 + np.exp(np.clip(-(dt[after] - plateau) / width, -50, 50)))
                + 0.0098 * np.clip(dt[after] - plateau, 0, None))
    temp = np.where(dt < 0, 15000.0, 5000.0 + 10000.0 * np.exp(-np.clip(dt, 0, None) / 20))
    return m_ref + m + bb_color(lam, temp), dict(plateau=plateau, drop=drop)


def model_agn(rng, t, lam, m_ref, t0):
    tau, sf_inf = _logu(rng, 50, 1000), rng.uniform(0.3, 1.5)
    ut, inv = np.unique(t, return_inverse=True)
    x = np.empty(len(ut))
    x[0] = rng.normal(0, sf_inf / np.sqrt(2))
    for i in range(1, len(ut)):  # exact Ornstein-Uhlenbeck update
        a = np.exp(-(ut[i] - ut[i - 1]) / tau)
        x[i] = a * x[i - 1] + rng.normal(0, sf_inf / np.sqrt(2) * np.sqrt(1 - a ** 2))
    chroma = (lam / LAM_REF) ** -0.5           # bluer when brighter
    m = m_ref + x[inv] * chroma + bb_color(lam, rng.uniform(8000, 20000))
    return m, dict(tau=tau, sf_inf=sf_inf)


def model_periodic(rng, t, lam, m_ref, t0):
    period = _logu(rng, 0.2, 600)
    amp = rng.uniform(0.3, 3.0) * (1.5 if period > 100 else 1.0)   # Mira-like at long periods
    k = np.arange(1, rng.integers(1, 5) + 1)
    a = rng.uniform(0.3, 0.8) ** (k - 1)
    ph0 = rng.uniform(0, 2 * np.pi, len(k))
    grid = np.linspace(0, 1, 256)
    s_grid = np.sum(a[:, None] * np.cos(2 * np.pi * k[:, None] * grid + ph0[:, None]), axis=0)
    lo, hi = s_grid.min(), s_grid.max()
    phase = ((t - t0) / period) % 1.0
    s = np.sum(a[:, None] * np.cos(2 * np.pi * k[:, None] * phase + ph0[:, None]), axis=0)
    s = (s - lo) / (hi - lo) - 0.5
    chroma = (lam / LAM_REF) ** -0.5
    m = m_ref + amp * s * chroma + bb_color(lam, rng.uniform(3000, 9000))
    return m, dict(period=period, amplitude=amp)


MODELS = {"TDE": model_tde, "SNIa": model_snia, "SNII": model_snii,
          "AGN": model_agn, "Periodic": model_periodic}


# --------------------------------------------------------------------------- cadences

@dataclass
class Cadence:
    t: np.ndarray
    filt: np.ndarray
    err: np.ndarray
    mag: np.ndarray       # real magnitudes, anchor for the error model

    @classmethod
    def from_lightcurve(cls, lc: LightCurve) -> "Cadence":
        return cls(lc.t.copy(), lc.filt.copy(), lc.err.copy(), lc.mag.copy())


def random_cadence(rng, n_visits=None) -> Cadence:
    """HST-like cadence for offline demos: clustered visits in 1-4 filters."""
    filters = rng.choice(["ACS_F435W", "ACS_F475W", "ACS_F606W", "ACS_F814W",
                          "WFC3_F555W", "WFC3_F160W"], size=rng.integers(1, 5), replace=False)
    n_visits = n_visits or int(rng.integers(5, 30))
    span = _logu(rng, 30, 3000)
    tv = np.sort(rng.uniform(0, span, n_visits)) + 50000
    t, f = [], []
    for tt in tv:
        for flt in rng.choice(filters, size=rng.integers(1, len(filters) + 1), replace=False):
            t.append(tt + rng.uniform(0, 0.2)); f.append(flt)
    t, f = np.array(t), np.array(f)
    base = rng.uniform(21, 25.5)
    mag = np.full(len(t), base)
    err = 0.005 * 10 ** (0.4 * (mag - 21.0)) * rng.uniform(0.8, 1.2, len(t))
    return Cadence(t, f, err, mag)


# --------------------------------------------------------------------------- simulation

def draw_peak(cadence: Cadence, rng: np.random.Generator) -> tuple[float, float]:
    """Peak time t0 and peak magnitude m_ref for a transient placed on ``cadence``."""
    t = cadence.t
    span = max(np.ptp(t), 1.0)
    t0 = rng.uniform(t.min() - 0.5 * span - 60, t.max() - 0.1 * span)
    m_ref = float(np.median(cadence.mag)) + rng.uniform(-2.0, 0.5)
    return t0, m_ref


def observe(m_true: np.ndarray, cadence: Cadence, rng: np.random.Generator,
            det_err_limit: float = 0.5, min_points: int = 5) -> LightCurve | None:
    """Observe noiseless magnitudes with ``cadence``'s error model. NaN magnitudes are
    epochs where the source is not there to detect; they are dropped like faint points."""
    m_true = np.asarray(m_true, float)
    with np.errstate(invalid="ignore"):
        err = np.clip(cadence.err * 10 ** (0.4 * (m_true - cadence.mag)), 0.003, None)
        detected = np.isfinite(m_true) & (err <= det_err_limit)
    if detected.sum() < min_points:
        return None
    mag = m_true[detected] + rng.normal(0, err[detected])
    return LightCurve(cadence.t[detected], mag, err[detected], cadence.filt[detected])


def simulate(cls: str, cadence: Cadence, rng: np.random.Generator,
             det_err_limit: float = 0.5, min_points: int = 5) -> tuple[LightCurve | None, dict]:
    """Simulate one light curve of class ``cls`` observed with ``cadence``."""
    lam = np.array([filter_wavelength_nm(f) for f in cadence.filt])
    t0, m_ref = draw_peak(cadence, rng)
    m_true, params = MODELS[cls](rng, cadence.t, lam, m_ref, t0)
    params.update(cls=cls, t0=t0, m_ref=m_ref)
    return observe(m_true, cadence, rng, det_err_limit, min_points), params


def simulate_batch(cls: str, cadences: list[Cadence], n: int, cfg: SimConfig,
                   pcfg: PrefilterConfig, seed: int) -> list[tuple[LightCurve, dict]]:
    rng = np.random.default_rng(seed)
    out, attempts = [], 0
    while len(out) < n and attempts < n * cfg.max_attempts_factor:
        attempts += 1
        cad = cadences[rng.integers(len(cadences))]
        lc, params = simulate(cls, cad, rng, cfg.detection_err_limit, pcfg.min_points)
        if lc is None:
            continue
        if cfg.apply_prefilter and not prefilter_evaluate(lc, pcfg)["passed"]:
            continue
        out.append((lc, params))
    return out


def simulate_training_set(cadences: list[Cadence], cfg: SimConfig, pcfg: PrefilterConfig,
                          n_jobs: int = -1, chunk: int = 100):
    """Returns a list of (LightCurve, params) with ``params['cls']`` as the label."""
    from joblib import Parallel, delayed

    jobs = []
    for ci, cls in enumerate(cfg.classes):
        for j in range(0, cfg.n_per_class, chunk):
            jobs.append((cls, min(chunk, cfg.n_per_class - j), cfg.seed + 1000 * ci + j))
    batches = Parallel(n_jobs=n_jobs)(
        delayed(simulate_batch)(cls, cadences, n, cfg, pcfg, seed) for cls, n, seed in jobs)
    sims = [s for b in batches for s in b]
    for i, (lc, _) in enumerate(sims):
        lc.source_id = f"sim{i}"
    return sims
