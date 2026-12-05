"""Light-curve features for every HCV source, for the star-type classifier.

Per source:
  primary filter (most points): brightness, noise, amplitude, shape statistics
    (skew, kurtosis, von Neumann eta, fraction beyond 1 sigma)
  all filters, each median-subtracted: Lomb-Scargle period (0.05 d to the full span),
    its power, the second-best period, and a two-harmonic Fourier fit at the best period
    (amplitude, R21, phi21, how much of the scatter it explains)
  colour: median magnitude difference between the two best-sampled filters, per dex of
    wavelength, and their amplitude ratio (pulsators vary more in blue; eclipses don't)

Writes data/classify/lc_features.parquet. Run with -I; uses all cores but 4.
"""
import warnings
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew

from hcv_tde.lightcurve import filter_wavelength_nm

MAX_ERR = 0.5


def fourier(t, y, w, period, k=2):
    ph = 2 * np.pi * t / period
    X = np.column_stack([np.ones_like(t)] + [f(j * ph) for j in range(1, k + 1) for f in (np.cos, np.sin)])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    a = [np.hypot(coef[2 * j - 1], coef[2 * j]) for j in range(1, k + 1)]
    phi = [np.arctan2(-coef[2 * j], coef[2 * j - 1]) for j in range(1, k + 1)]
    resid = y - X @ coef
    return a, phi, resid


def features(mid, g):
    g = g[(g.mag_err < MAX_ERR) & np.isfinite(g.mag)]
    out = {"match_id": mid, "n_total": len(g), "n_filters": g["filter"].nunique()}
    if len(g) < 5:
        return out
    counts = g["filter"].value_counts()
    p = g[g["filter"] == counts.index[0]].sort_values("mjd")
    m, e, t = p.mag.values, p.mag_err.values, p.mjd.values
    out.update(n_primary=len(p), primary_wl=filter_wavelength_nm(counts.index[0]),
               span_log=np.log10(max(np.ptp(g.mjd.values), 1e-3)), mag_med=np.median(m), err_med=np.median(e))
    sd = np.std(m)
    out.update(std=sd, mad=np.median(np.abs(m - np.median(m))), amp=np.percentile(m, 95) - np.percentile(m, 5),
               chi2_red=np.mean(((m - np.median(m)) / e) ** 2), beyond1=np.mean(np.abs(m - m.mean()) > sd),
               skew=skew(m) if len(m) > 3 else np.nan, kurt=kurtosis(m) if len(m) > 4 else np.nan,
               eta=np.sum(np.diff(m) ** 2) / (len(m) - 1) / sd ** 2 if sd > 0 and len(m) > 2 else np.nan,
               frac_bright=np.mean(m < np.median(m)))
    out["amp_snr"] = out["amp"] / max(out["err_med"], 1e-3)

    # period search on all filters, each median-subtracted
    a = g.copy()
    a["y"] = a.mag - a.groupby("filter").mag.transform("median")
    t, y, e = a.mjd.values, a.y.values, a.mag_err.values
    span = np.ptp(t)
    if len(a) >= 8 and span > 0.05:
        fmin, fmax = 1 / max(span, 0.1), 20.0
        n = int(min(100000, max(2000, 5 * span * fmax)))
        freq = np.linspace(fmin, fmax, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pw = LombScargle(t, y, e).power(freq, method="fast", assume_regular_frequency=True)
        if np.all(np.isfinite(pw)):
            i = int(np.argmax(pw)); f1 = freq[i]
            mask = np.abs(freq - f1) > 2 / max(span, 0.1)
            j = int(np.argmax(np.where(mask, pw, -1)))
            out.update(period_log=np.log10(1 / f1), ls_power=pw[i], period2_log=np.log10(1 / freq[j]),
                       ls_power2=pw[j])
            amps, phis, resid = fourier(t, y, 1 / e ** 2, 1 / f1)
            out.update(f_amp1=amps[0], f_r21=amps[1] / amps[0] if amps[0] > 0 else np.nan,
                       f_phi21=(phis[1] - 2 * phis[0]) % (2 * np.pi),
                       f_var_explained=1 - np.var(resid) / np.var(y) if np.var(y) > 0 else np.nan)

    # colour from the two best-sampled filters
    if len(counts) >= 2:
        f1, f2 = counts.index[:2]
        w1, w2 = filter_wavelength_nm(f1), filter_wavelength_nm(f2)
        if w1 != w2:
            b, r = (f1, f2) if w1 < w2 else (f2, f1)
            mb, mr = g[g["filter"] == b].mag, g[g["filter"] == r].mag
            dex = abs(np.log10(w2 / w1))
            out.update(colour_per_dex=(mb.median() - mr.median()) / dex,
                       amp_ratio_blue_red=(np.ptp(mb) / np.ptp(mr)) if np.ptp(mr) > 0 else np.nan)
    return out


if __name__ == "__main__":
    lc = pd.read_parquet("data/hcv_lightcurves.parquet")
    groups = list(lc.groupby("match_id", sort=False))
    res = Parallel(n_jobs=-5, batch_size=256, verbose=2)(delayed(features)(mid, g) for mid, g in groups)
    df = pd.DataFrame(res)
    df.to_parquet("data/classify/lc_features.parquet", index=False)
    print(df.shape); print(df.describe().T.round(3).to_string())
