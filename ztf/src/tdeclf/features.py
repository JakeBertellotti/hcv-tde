"""Per-band parametric light-curve fits and the feature table.

Model (flux space, per band), following van Velzen et al. 2021:

    F(t) = A exp(-(t - tp)^2 / (2 s^2))      t <= tp   (Gaussian rise)
    F(t) = A ((t - tp + t0) / t0)^(-p)       t >  tp   (power-law decay)

Features:
    rise_time    half-max to peak, s * sqrt(2 ln 2)   [days]
    decay_index  p                                     (TDEs ~ 5/3)
    peak_mag     AB magnitude of A (difference flux)
    peak_gr      g - r of the two band models at the g-band peak
    color_slope  d(g - r)/dt over the post-peak window  [mag / 100 d]
    host_offset  median ZTF `distnr`                     [arcsec]

History features, from the whole light curve rather than the fitted flare window (a TDE
flares once; AGN, CVs and variable stars keep varying):
    n_episodes      groups of >= 2 detections separated by >= 200 days without one
    pre_flare_det   detections more than 150 days before the brightest point
    det_span        first to last detection                [days]
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .lightcurves import ZP_UJY

log = logging.getLogger(__name__)

HALF_MAX = np.sqrt(2 * np.log(2))
FLARE_WINDOW = (-150.0, 400.0)  # days around the brightest point kept for fitting
PARAM_NAMES = ["log_amp", "tp", "log_sigma", "decay_index", "log_t0"]

FLARE_COLUMNS = [
    "g_rise_time", "g_decay_index", "g_peak_mag",
    "r_rise_time", "r_decay_index", "r_peak_mag",
    "peak_gr", "color_slope", "host_offset",
]
HISTORY_COLUMNS = ["n_episodes", "pre_flare_det", "det_span"]
# History alone makes repeaters look more TDE-like (long TDE tails also give long spans);
# it helps only together with the repeat-variable negatives (labels.add_repeat_negatives).
FEATURE_COLUMNS = FLARE_COLUMNS + HISTORY_COLUMNS
EPISODE_GAP = 200.0


def flare_model(t, log_amp, tp, log_sigma, p, log_t0):
    t = np.asarray(t, dtype=float)
    amp, sigma, t0 = 10 ** log_amp, 10 ** log_sigma, 10 ** log_t0
    dt = t - tp
    rise = amp * np.exp(-0.5 * (np.minimum(dt, 0) / sigma) ** 2)
    decay = amp * ((np.maximum(dt, 0) + t0) / t0) ** (-p)
    return np.where(dt <= 0, rise, decay)


@dataclass
class BandFit:
    params: np.ndarray | None
    n_obs: int
    n_pre_peak: int = 0
    chi2_red: float = np.nan

    @property
    def ok(self) -> bool:
        return self.params is not None

    def evaluate(self, t) -> np.ndarray:
        return flare_model(t, *self.params)

    def features(self, band: str) -> dict:
        out = {f"{band}_n_obs": self.n_obs, f"{band}_n_pre_peak": self.n_pre_peak,
               f"{band}_chi2": self.chi2_red}
        if self.ok:
            log_amp, tp, log_sigma, p, log_t0 = self.params
            out |= {
                # With <2 points before peak the rise width is unconstrained by data.
                f"{band}_rise_time": 10 ** log_sigma * HALF_MAX if self.n_pre_peak >= 2 else np.nan,
                f"{band}_decay_index": p,
                f"{band}_peak_mag": ZP_UJY - 2.5 * log_amp,
                f"{band}_tp": tp,
            }
        else:
            out |= {f"{band}_rise_time": np.nan, f"{band}_decay_index": np.nan,
                    f"{band}_peak_mag": np.nan, f"{band}_tp": np.nan}
        out |= {f"{band}_{n}": (v if self.ok else np.nan)
                for n, v in zip(PARAM_NAMES, self.params if self.ok else [None] * 5)}
        return out


def fit_band(t, flux, flux_err, min_points: int = 5, t0_fixed: float | None = 30.0) -> BandFit:
    """Fit the flare model to one band. p and t0 are strongly degenerate on sparse
    data (big t0 + big p looks like small t0 + small p), so by default t0 is held
    fixed and the decay index is comparable across objects. t0_fixed=None fits it."""
    t, flux, flux_err = map(lambda a: np.asarray(a, dtype=float), (t, flux, flux_err))
    n = len(t)
    if n < min_points or np.nanmax(flux, initial=-np.inf) <= 0:
        return BandFit(None, n)

    i_max = int(np.argmax(flux))
    amp0, t_max = flux[i_max], t[i_max]
    err = np.maximum(flux_err, 0.02 * amp0)  # floor so a few tiny errors don't dominate

    # The peak may precede the first detection, but not by much, and can't be more
    # than ~1.9 mag brighter than anything observed: wider bounds let sparse bands
    # "fit" a near-vertical rise to an imaginary peak.
    lo = [np.log10(amp0) - 1.0, t.min() - 30, 0.0, 0.0, 0.0]
    hi = [np.log10(amp0) + 0.75, t.max(), np.log10(300), 5.0, np.log10(300)]
    n_free = 5 if t0_fixed is None else 4
    lo, hi = lo[:n_free], hi[:n_free]

    def full(theta):
        return theta if t0_fixed is None else np.append(theta, np.log10(t0_fixed))

    def resid(theta):
        return (flare_model(t, *full(theta)) - flux) / err

    best = None
    for sigma0, t00 in [(15, 30), (30, 10), (8, 100)]:
        x0 = np.clip([np.log10(amp0), t_max, np.log10(sigma0), 5 / 3, np.log10(t00)][:n_free],
                     np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=3.0)
        except ValueError:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return BandFit(None, n)

    chi2 = float(np.sum(resid(best.x) ** 2) / max(n - len(best.x), 1))
    return BandFit(full(best.x), n, int(np.sum(t < best.x[1])), chi2)


def paired_colors(lc: pd.DataFrame, window: float) -> pd.DataFrame:
    """g - r from g/r detections taken within `window` days of each other."""
    pos = lc[lc["flux"] > 0]
    g = pos[pos["band"] == "g"].sort_values("mjd")
    r = pos[pos["band"] == "r"].sort_values("mjd")
    if g.empty or r.empty:
        return pd.DataFrame(columns=["mjd", "gr"])
    m = pd.merge_asof(g[["mjd", "mag"]], r[["mjd", "mag"]].rename(columns={"mjd": "mjd_r"}),
                      left_on="mjd", right_on="mjd_r", direction="nearest",
                      tolerance=window, suffixes=("_g", "_r")).dropna()
    return pd.DataFrame({"mjd": m["mjd"], "gr": m["mag_g"] - m["mag_r"]})


def select_flare(lc: pd.DataFrame) -> pd.DataFrame:
    """Keep the main flare; drops unrelated earlier/later activity (e.g. AGN flickering)."""
    pos = lc[lc["flux"] > 0]
    if pos.empty:
        return lc.iloc[0:0]
    t_peak = pos.loc[pos["flux"].idxmax(), "mjd"]
    keep = (lc["mjd"] >= t_peak + FLARE_WINDOW[0]) & (lc["mjd"] <= t_peak + FLARE_WINDOW[1])
    return lc[keep]


def history_features(lc: pd.DataFrame) -> dict:
    """Activity outside the main flare, from all positive detections."""
    pos = lc[lc["flux"] > 0].sort_values("mjd")
    if pos.empty:
        return dict.fromkeys(HISTORY_COLUMNS, np.nan)
    t = pos["mjd"].to_numpy()
    t_peak = pos.loc[pos["flux"].idxmax(), "mjd"]
    groups = np.split(t, np.where(np.diff(t) >= EPISODE_GAP)[0] + 1)
    return {"n_episodes": sum(len(g) >= 2 for g in groups),
            "pre_flare_det": int(np.sum(t < t_peak + FLARE_WINDOW[0])),
            "det_span": float(t[-1] - t[0])}


def extract_features(lc: pd.DataFrame, min_points: int = 5, color_window: float = 1.0,
                     slope_window: float = 100.0, t0_fixed: float | None = 30.0
                     ) -> tuple[dict, dict[str, BandFit]]:
    history = history_features(lc)
    lc = select_flare(lc)
    fits = {b: fit_band(*(lc.loc[lc["band"] == b, c] for c in ("mjd", "flux", "flux_err")),
                        min_points=min_points, t0_fixed=t0_fixed)
            for b in ("g", "r")}
    feats = {"n_det": len(lc)}
    for b, f in fits.items():
        feats |= f.features(b)

    # Reference epoch: g peak if available (g is better sampled near peak for blue TDEs).
    ref = fits["g"] if fits["g"].ok else fits["r"]
    t_ref = ref.params[1] if ref.ok else np.nan

    peak_gr = np.nan
    if fits["g"].ok and fits["r"].ok:
        # Evaluate colour only where both bands have data; a model far outside its
        # band's coverage is extrapolation, not a measurement.
        t_g, t_r = (lc.loc[lc["band"] == b, "mjd"] for b in ("g", "r"))
        lo, hi = max(t_g.min(), t_r.min()), min(t_g.max(), t_r.max())
        if lo <= hi:
            t_col = float(np.clip(t_ref, lo, hi))
            fg, fr = fits["g"].evaluate(t_col), fits["r"].evaluate(t_col)
            if fg > 0 and fr > 0:
                peak_gr = float(-2.5 * np.log10(fg / fr))
        if abs(peak_gr) > 2.5:  # no real transient is this extreme: a failed fit
            peak_gr = np.nan
    feats["peak_gr"] = peak_gr

    color_slope = np.nan
    if np.isfinite(t_ref):
        cols = paired_colors(lc, color_window)
        dt = cols["mjd"] - t_ref
        cols = cols[(dt >= 0) & (dt <= slope_window)]
        if len(cols) >= 3 and np.ptp(cols["mjd"]) > 5:
            color_slope = float(np.polyfit(cols["mjd"] - t_ref, cols["gr"], 1)[0] * 100)
        elif fits["g"].ok and fits["r"].ok and np.isfinite(peak_gr):
            # Too few same-night pairs: use the models' colour change instead, but only
            # out to the last epoch both bands cover. Extrapolated tails are meaningless.
            t_last = min(lc.loc[lc["band"] == b, "mjd"].max() for b in ("g", "r"))
            t1 = min(t_ref + slope_window / 2, t_last)
            fg, fr = fits["g"].evaluate(t1), fits["r"].evaluate(t1)
            if t1 - t_ref >= 5 and fg > 0 and fr > 0:
                color_slope = float((-2.5 * np.log10(fg / fr) - peak_gr) / (t1 - t_ref) * 100)
    feats["color_slope"] = color_slope

    feats["host_offset"] = float(np.nanmedian(lc["distnr"])) if lc["distnr"].notna().any() else np.nan
    return feats | history, fits


def build_feature_table(labels: pd.DataFrame, lightcurves: dict[str, pd.DataFrame],
                        **kwargs) -> pd.DataFrame:
    rows = []
    for i, oid in enumerate(labels["oid"], 1):
        lc = lightcurves.get(oid)
        if lc is None or lc.empty:
            continue
        feats, _ = extract_features(lc, **kwargs)
        rows.append({"oid": oid, **feats})
        if i % 500 == 0:
            log.info("Features: %d/%d", i, len(labels))
    feats = pd.DataFrame(rows)
    return labels.merge(feats, on="oid", how="inner")
