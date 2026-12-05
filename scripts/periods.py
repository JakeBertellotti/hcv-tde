"""Careful period and light-curve-shape analysis for HCV stars with significant variability.

For each source (points with mag_err < 0.5, each filter median-subtracted):
  Lomb-Scargle over 0.05 d .. full span, 10x oversampled, peak refined on a fine grid,
  Baluev false-alarm probability.
  Fourier fits with a separate offset per filter: up to 3 harmonics at P and 6 at 2P (fewer when points are few; mild prior on amplitudes) (2P = the
  eclipsing-binary hypothesis: LS usually finds half the orbit when the two eclipses look alike).
  Shape of the fitted curve:
    shape_skew   skewness of the model in magnitudes: > 0 means brief fadings (eclipses),
                 < 0 means brief brightenings (RRab / Cepheid maxima)
    rise_frac    fraction of the cycle spent getting brighter (RRab ~0.15, eclipses ~0.5)
    n_dips_2P, dip_ratio  separate minima in the 2P fold and the shallower/deeper depth ratio
  Per-filter amplitudes at P in the two best-sampled filters: pulsators vary more in the blue,
  eclipses don't (amp_ratio = blue / red).

Writes data/classify/periods.parquet. Run with -I.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from joblib import Parallel, delayed
from scipy.signal import find_peaks
from scipy.stats import skew

from hcv_tde.lightcurve import filter_wavelength_nm

MAX_ERR, PMIN = 0.5, 0.05


def design(t, fid, nf, period, k):
    ph = 2 * np.pi * t / period
    off = np.eye(nf)[fid]
    harm = [f(j * ph) for j in range(1, k + 1) for f in (np.cos, np.sin)]
    return np.column_stack([off] + harm)


SIGMA_PRIOR = 0.5   # mag: mild Gaussian prior on each harmonic coefficient, stops sparse folds exploding


def fit(t, y, w, fid, nf, period, k):
    X = design(t, fid, nf, period, k)
    sw = np.sqrt(w)
    reg = np.zeros((2 * k, X.shape[1])); reg[:, nf:] = np.eye(2 * k) / SIGMA_PRIOR
    A = np.vstack([X * sw[:, None], reg]); b = np.r_[y * sw, np.zeros(2 * k)]
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    chi2 = np.sum(w * (y - X @ coef) ** 2)
    return coef[nf:], chi2, X.shape[1]


def max_gap(t, period):
    ph = np.sort((t / period) % 1)
    return float(np.max(np.diff(np.r_[ph, ph[0] + 1]))) if len(ph) else 1.0


def model_curve(h, k, n=400):
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return sum(h[2 * (j - 1)] * np.cos(j * ph) + h[2 * j - 1] * np.sin(j * ph) for j in range(1, k + 1))


def shape(m):
    amp = np.ptp(m)
    i_faint, i_bright = int(np.argmax(m)), int(np.argmin(m))
    rise = ((i_bright - i_faint) % len(m)) / len(m)          # faintest -> brightest, forward in phase
    pk, _ = find_peaks(np.r_[m, m[:2]], prominence=0.15 * amp)  # dips = maxima in magnitude
    pk = pk[pk < len(m)]
    depths = np.sort(m[pk] - np.median(m))[::-1] if len(pk) else np.array([])
    ratio = depths[1] / depths[0] if len(depths) >= 2 and depths[0] > 0 else np.nan
    return amp, skew(m), rise, len(pk), ratio


def analyse(mid, g):
    g = g[(g.mag_err < MAX_ERR) & np.isfinite(g.mag)]
    out = {"match_id": mid, "n_pts": len(g)}
    if len(g) < 10:
        return out
    t = g.mjd.values; e = g.mag_err.values.clip(0.005)
    y = (g.mag - g.groupby("filter").mag.transform("median")).values
    filt = g["filter"].values
    fl, fid = np.unique(filt, return_inverse=True); nf = len(fl)
    span = np.ptp(t)
    out["span"] = span
    if span < 0.1:
        return out
    fmin, fmax = 1 / span, 1 / PMIN
    n = int(min(150000, max(5000, 5 * span * fmax)))
    freq = np.linspace(fmin, fmax, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ls = LombScargle(t, y, e)
        pw = ls.power(freq, method="fast", assume_regular_frequency=True)
        if not np.all(np.isfinite(pw)):
            return out
        f0 = freq[int(np.argmax(pw))]
        fine = np.linspace(max(fmin, f0 - 2 * (freq[1] - freq[0])), f0 + 2 * (freq[1] - freq[0]), 101)
        pf = ls.power(fine, method="slow")
        f1 = fine[int(np.argmax(pf))]
        out["ls_power"] = float(pf.max())
        out["fap"] = float(ls.false_alarm_probability(pf.max(), minimum_frequency=fmin, maximum_frequency=fmax,
                                                       method="baluev"))
    P = 1 / f1
    out["P"] = P
    w = 1 / e ** 2
    chi0 = np.sum(w * (y - np.array([np.average(y[fid == i], weights=w[fid == i]) for i in range(nf)])[fid]) ** 2)
    N = len(t)
    kp = int(min(3, max(1, (N - nf - 4) // 4)))
    k2 = int(min(6, max(1, (N - nf - 4) // 4)))
    out["k_P"], out["k_2P"] = kp, k2
    out["gap_P"], out["gap_2P"] = max_gap(t, P), max_gap(t, 2 * P)
    hP, chiP, kP = fit(t, y, w, fid, nf, P, kp)
    h2, chi2P, k2n = fit(t, y, w, fid, nf, 2 * P, k2)
    out["fve"] = 1 - chiP / chi0 if chi0 > 0 else np.nan
    out["chi2_red_P"] = chiP / max(N - kP, 1)
    out["dbic_2P"] = (chiP + kP * np.log(N)) - (chi2P + k2n * np.log(N))   # > 0: the 2P fold is better
    out["amp_P"], out["shape_skew"], out["rise_frac"], out["n_dips_P"], _ = shape(model_curve(hP, kp))
    out["amp_2P"], out["shape_skew_2P"], _, out["n_dips_2P"], out["dip_ratio_2P"] = shape(model_curve(h2, k2))

    # per-filter amplitude at P in the two best-sampled filters
    cnt = pd.Series(filt).value_counts()
    cnt = cnt[cnt >= 8]
    if len(cnt) >= 2:
        amps = {}
        for f in cnt.index[:2]:
            s = filt == f
            h, _, _ = fit(t[s], y[s], w[s], np.zeros(s.sum(), int), 1, P, 2)
            amps[f] = np.ptp(model_curve(h, 2))
        (fa, aa), (fb, ab) = amps.items()
        wa, wb = filter_wavelength_nm(fa), filter_wavelength_nm(fb)
        if wa != wb and min(aa, ab) > 0:
            out["amp_ratio"] = aa / ab if wa < wb else ab / aa
            out["wl_ratio"] = max(wa, wb) / min(wa, wb)
    return out


if __name__ == "__main__":
    s = pd.read_parquet("data/classify/star_types.parquet", columns=["match_id", "amp_snr", "catalogue_type"])
    ids = s[(s.amp_snr >= 5) | s.catalogue_type.notna()].match_id
    if len(sys.argv) > 1:
        ids = ids.sample(int(sys.argv[1]), random_state=0)
    lc = pd.read_parquet("data/hcv_lightcurves.parquet", filters=[("match_id", "in", ids.tolist())])
    groups = list(lc.groupby("match_id", sort=False))
    print("sources:", len(groups), flush=True)
    res = Parallel(n_jobs=-5, batch_size=64, verbose=2)(delayed(analyse)(m, g) for m, g in groups)
    df = pd.DataFrame(res)
    out = "data/classify/periods.parquet" if len(sys.argv) == 1 else "data/classify/periods_test.parquet"
    df.to_parquet(out, index=False)
    print(df.describe().T.round(3).to_string())

