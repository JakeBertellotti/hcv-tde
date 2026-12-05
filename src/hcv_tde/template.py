"""TDE template: Gaussian or exponential rise, then a power-law decline.

Flux shape (peak = 1):
    t <  t_peak:  exp(-(t - t_peak)^2 / (2 sigma^2))        [gaussian]
                  exp((t - t_peak) / sigma)                  [exponential]
    t >= t_peak:  ((t - t_peak + tau) / tau)^p               [p ~ -5/3 for fallback accretion]

Magnitudes: m(t, f) = m_peak + delta_f - 2.5 log10(shape(t)), with delta_ref = 0.
Per-filter offsets absorb the (assumed constant) colour of the transient between HST bands.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .config import FitConfig
from .lightcurve import LightCurve
from .prefilter import filter_offsets

MIN_LOG10_SHAPE = -6.0          # floor at 15 mag below peak keeps residuals finite
LOG10_SIGMA_BOUNDS = (0.0, 2.7)  # rise width 1 - 500 d
LOG10_TAU_BOUNDS = (0.0, 3.0)    # decay timescale 1 - 1000 d


def log10_shape(t: np.ndarray, t_peak: float, sigma: float, tau: float, p: float,
                rise: str = "gaussian") -> np.ndarray:
    dt = np.asarray(t, float) - t_peak
    out = np.empty_like(dt)
    before = dt < 0
    if rise == "gaussian":
        out[before] = -dt[before] ** 2 / (2 * sigma ** 2) / np.log(10)
    elif rise == "exponential":
        out[before] = dt[before] / sigma / np.log(10)
    else:
        raise ValueError(f"unknown rise {rise!r}")
    out[~before] = p * np.log10((dt[~before] + tau) / tau)
    return np.maximum(out, MIN_LOG10_SHAPE)


def tde_mag(t, filt, t_peak, m_peak, sigma, tau, p, offsets: dict[str, float], rise="gaussian"):
    filt = np.asarray(filt).astype(str)
    delta = np.array([offsets.get(f, 0.0) for f in filt])
    return m_peak + delta - 2.5 * log10_shape(t, t_peak, sigma, tau, p, rise)


@dataclass
class FitResult:
    success: bool
    rise: str = "gaussian"
    t_peak: float = np.nan
    t_peak_err: float = np.nan
    m_peak: float = np.nan
    sigma_rise: float = np.nan
    tau: float = np.nan
    index: float = np.nan
    index_err: float = np.nan
    chi2: float = np.nan
    dof: int = 0
    chi2_red: float = np.nan
    chi2_const: float = np.nan
    delta_bic: float = np.nan     # BIC(constant per filter) - BIC(TDE); larger favours the TDE
    ref_filter: str = ""
    offsets: dict = field(default_factory=dict)

    def model(self, t, filt) -> np.ndarray:
        return tde_mag(t, filt, self.t_peak, self.m_peak, self.sigma_rise, self.tau,
                       self.index, self.offsets, self.rise)

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "offsets"}
        d["offsets"] = ";".join(f"{k}:{v:.3f}" for k, v in self.offsets.items())
        return d


class TDEFitter:
    def __init__(self, cfg: FitConfig | None = None):
        self.cfg = cfg or FitConfig()

    def fit(self, lc: LightCurve) -> FitResult:
        if self.cfg.rise == "best":
            fits = [self._fit(lc, r) for r in ("gaussian", "exponential")]
            ok = [f for f in fits if f.success]
            return min(ok, key=lambda f: f.chi2) if ok else fits[0]
        return self._fit(lc, self.cfg.rise)

    # ------------------------------------------------------------------ internals

    def _fit(self, lc: LightCurve, rise: str) -> FitResult:
        cfg = self.cfg
        if len(lc) < 4:
            return FitResult(False, rise)
        err = np.hypot(lc.err, cfg.mag_err_floor)
        ref = lc.best_filter()
        off0 = filter_offsets(lc, ref)
        counts = lc.counts()
        # Offsets of single-point filters are fixed: a free offset would just absorb the point.
        free = [f for f in lc.filters if f != ref and counts[f] >= 2]
        fixed = {f: off0[f] for f in lc.filters if f != ref and f not in free}
        fixed[ref] = 0.0
        fidx = {f: i for i, f in enumerate(free)}
        fsel = np.array([fidx.get(f, -1) for f in lc.filt])
        fixed_delta = np.array([fixed.get(f, 0.0) for f in lc.filt])

        def unpack(theta):
            delta = fixed_delta.copy()
            if free:
                m = fsel >= 0
                delta[m] = theta[5:][fsel[m]]
            return theta[0], theta[1], 10 ** theta[2], 10 ** theta[3], theta[4], delta

        def resid(theta):
            tp, mp, sig, tau, p, delta = unpack(theta)
            model = mp + delta - 2.5 * log10_shape(lc.t, tp, sig, tau, p, rise)
            r = (lc.mag - model) / err
            prior = (p - cfg.index_prior_mean) / cfg.index_prior_sigma
            return np.append(r, prior)

        tmin, tmax = lc.t.min(), lc.t.max()
        span = max(tmax - tmin, 10.0)
        aligned = lc.mag - np.array([off0[f] for f in lc.filt])
        lo = [tmin - max(300.0, span), aligned.min() - 6, LOG10_SIGMA_BOUNDS[0],
              LOG10_TAU_BOUNDS[0], cfg.index_bounds[0]] + [-6.0] * len(free)
        hi = [tmax, aligned.max() + 1, LOG10_SIGMA_BOUNDS[1],
              LOG10_TAU_BOUNDS[1], cfg.index_bounds[1]] + [6.0] * len(free)
        lo, hi = np.array(lo), np.array(hi)

        best = None
        for x0 in self._starts(lc.t, aligned, off0, free, rise):
            x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
            try:
                sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=2000)
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        if best is None:
            return FitResult(False, rise)

        tp, mp, sig, tau, p, _ = unpack(best.x)
        r = best.fun[:-1]
        chi2 = float(np.sum(r ** 2))
        npar = 5 + len(free)
        dof = max(len(lc) - npar, 1)
        perr = self._param_errors(best.jac, chi2 / dof)
        offsets = dict(fixed)
        offsets.update({f: float(best.x[5 + i]) for f, i in fidx.items()})
        chi2_const, k_const = self._constant_chi2(lc, err)
        n = len(lc)
        delta_bic = (chi2_const + k_const * np.log(n)) - (chi2 + npar * np.log(n))
        return FitResult(
            success=bool(best.success or best.status > 0), rise=rise,
            t_peak=float(tp), t_peak_err=float(perr[0]), m_peak=float(mp),
            sigma_rise=float(sig), tau=float(tau), index=float(p), index_err=float(perr[4]),
            chi2=chi2, dof=int(dof), chi2_red=chi2 / dof, chi2_const=chi2_const,
            delta_bic=float(delta_bic), ref_filter=ref, offsets=offsets,
        )

    def _starts(self, t, aligned, off0, free, rise):
        cfg = self.cfg
        k = int(np.argmin(aligned))
        span = max(np.ptp(t), 10.0)
        tp_guesses = [t[k], t[k] - 0.05 * span, t[0] - 0.1 * span, t[max(k - 1, 0)]]
        shape_guesses = [(np.log10(15), np.log10(40)), (np.log10(40), np.log10(120)),
                         (np.log10(5), np.log10(15))]
        offs = [off0[f] for f in free]
        starts = [np.array([tp, aligned.min(), ls, lt, cfg.index_prior_mean] + offs)
                  for ls, lt in shape_guesses for tp in tp_guesses]
        # Spread the n_starts picks evenly over the (shape x peak-time) grid.
        if len(starts) <= cfg.n_starts:
            return starts
        idx = np.unique(np.linspace(0, len(starts) - 1, max(cfg.n_starts, 1)).round().astype(int))
        return [starts[i] for i in idx]

    @staticmethod
    def _param_errors(jac, scale):
        # The jacobian includes the prior row, so these are posterior (prior-informed) errors.
        try:
            cov = np.linalg.pinv(jac.T @ jac) * max(scale, 1.0)
            return np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            return np.full(jac.shape[1], np.nan)

    @staticmethod
    def _constant_chi2(lc: LightCurve, err) -> tuple[float, int]:
        chi2 = 0.0
        for f in lc.filters:
            s = lc.filt == f
            w = 1 / err[s] ** 2
            mu = np.sum(w * lc.mag[s]) / w.sum()
            chi2 += float(np.sum(w * (lc.mag[s] - mu) ** 2))
        return chi2, len(lc.filters)
