"""Cadence-agnostic light-curve features for the classifier.

Deliberately excludes the template-fit parameters so the classifier and the template fit
are independent pieces of evidence when combined into the final score.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from .config import PrefilterConfig
from .lightcurve import LightCurve, filter_wavelength_nm
from .prefilter import evaluate as prefilter_evaluate, merged_aligned


def _wlinfit(x, y, w, deg=1):
    """Weighted polynomial fit; returns (coeffs, reduced chi2)."""
    c = np.polyfit(x, y, deg, w=np.sqrt(w))
    chi2 = np.sum(w * (y - np.polyval(c, x)) ** 2)
    return c, chi2 / max(len(x) - deg - 1, 1)


def _decline_features(t, m, e, k):
    out = dict(decl_chi2_lin=np.nan, decl_chi2_log=np.nan, decl_loglin_ratio=np.nan,
               decl_log_slope=np.nan, decl_curvature=np.nan, decl_rate=np.nan)
    post = slice(k, None)
    tt, mm, ww = t[post] - t[k], m[post], 1 / e[post] ** 2
    if len(tt) < 3 or tt[-1] <= 0:
        return out
    c, out["decl_chi2_lin"] = _wlinfit(tt, mm, ww)
    out["decl_rate"] = c[0]
    best = (np.inf, np.nan)
    for t0 in (5.0, 20.0, 60.0):  # power law in flux == linear in log(dt + t0)
        cl, chi = _wlinfit(np.log10(tt + t0), mm, ww)
        if chi < best[0]:
            best = (chi, cl[0])
    out["decl_chi2_log"], out["decl_log_slope"] = best
    out["decl_loglin_ratio"] = np.log10((out["decl_chi2_lin"] + 1e-3) / (out["decl_chi2_log"] + 1e-3))
    if len(tt) >= 4:
        out["decl_curvature"] = _wlinfit(tt / max(tt[-1], 1), mm, ww, deg=2)[0][0]
    return out


def _color_features(lc: LightCurve, window: float = 1.0):
    out = dict(color_mean=np.nan, color_slope=np.nan, color_std=np.nan, lam_ratio=np.nan)
    counts = lc.counts()
    usable = [f for f, n in counts.items() if n >= 2]
    if len(usable) < 2:
        return out
    lam = {f: filter_wavelength_nm(f) for f in usable}
    blue, red = min(usable, key=lam.get), max(usable, key=lam.get)
    if lam[blue] == lam[red]:
        return out
    out["lam_ratio"] = np.log10(lam[red] / lam[blue])
    tb, mb = lc.t[lc.filt == blue], lc.mag[lc.filt == blue]
    tr, mr = lc.t[lc.filt == red], lc.mag[lc.filt == red]
    tc, col = [], []
    for ti, mi in zip(tb, mb):
        j = np.argmin(np.abs(tr - ti))
        if abs(tr[j] - ti) <= window:
            tc.append(ti); col.append(mi - mr[j])
    if not col:
        return out
    col = np.array(col)
    out["color_mean"] = col.mean() / out["lam_ratio"]       # per dex of wavelength
    out["color_std"] = col.std()
    if len(col) >= 2 and np.ptp(tc) > 0:
        out["color_slope"] = np.polyfit(np.array(tc) / 100.0, col, 1)[0]
    return out


def _periodogram(t, m, e):
    if len(t) < 8 or np.ptp(t) < 1:
        return dict(ls_power=np.nan, ls_log_period=np.nan)
    from scipy.signal import lombscargle

    # Grid oversampled 5x relative to the 1/span frequency resolution, capped for speed.
    fmin, fmax = 1 / np.ptp(t), 5.0
    freq = np.linspace(fmin, fmax, int(min(20000, max(100, 5 * (fmax - fmin) * np.ptp(t)))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        power = lombscargle(t, m - np.average(m, weights=1 / e ** 2), 2 * np.pi * freq, normalize=True)
    if len(power) == 0 or not np.all(np.isfinite(power)):
        return dict(ls_power=np.nan, ls_log_period=np.nan)
    i = int(np.argmax(power))
    return dict(ls_power=float(power[i]), ls_log_period=float(np.log10(1 / freq[i])))


def extract_features(lc: LightCurve, pcfg: PrefilterConfig | None = None) -> dict:
    pcfg = pcfg or PrefilterConfig()
    lc = lc.select(lc.err <= pcfg.max_mag_err)
    pre = prefilter_evaluate(lc, pcfg)
    f = dict(
        n_points=len(lc), n_filters=len(lc.filters),
        log_span=np.log10(max(np.ptp(lc.t), 0.1)) if len(lc) else np.nan,
        n_epochs=len(np.unique(np.round(lc.t))),
        amplitude=pre["amplitude"], amplitude_sig=np.log10(max(pre["amplitude_sig"], 1e-3)),
        unimodal_r2=pre["unimodal_r2"], reversals=pre["reversals"], decline_frac=pre["decline_frac"],
    )
    if len(lc) < 3:
        return f
    t, m, e = merged_aligned(lc)
    w = 1 / e ** 2
    mu = np.sum(w * m) / w.sum()
    f.update(
        std=m.std(), mad=np.median(np.abs(m - np.median(m))),
        skew=stats.skew(m), kurtosis=stats.kurtosis(m),
        eta=np.sum(np.diff(m) ** 2) / (len(m) - 1) / max(m.var(), 1e-9),
        log_chi2_flat=np.log10(max(np.sum(w * (m - mu) ** 2) / (len(m) - 1), 1e-3)),
        frac_bright=np.mean(m < np.median(m) - e),
    )
    k = int(np.argmin(m))
    f.update(
        peak_pos=(t[k] - t[0]) / max(np.ptp(t), 1e-3),
        rise_time=np.log10(t[k] - t[0] + 1), decline_time=np.log10(t[-1] - t[k] + 1),
        rise_amp=m[0] - m[k], decline_amp=m[-1] - m[k],
        rise_rate=(m[0] - m[k]) / max(t[k] - t[0], 1.0),
    )
    f.update(_decline_features(t, m, e, k))
    f.update(_color_features(lc))
    f.update(_periodogram(t, m, e))
    return f
