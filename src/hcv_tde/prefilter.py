"""Cheap cuts that keep large-amplitude, single-peaked light curves."""

from __future__ import annotations

import numpy as np

from .config import PrefilterConfig
from .lightcurve import LightCurve


def pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression via pool-adjacent-violators."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wsum = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wsum
            s = sizes[-2] + sizes[-1]
            vals[-2:], wts[-2:], sizes[-2:] = [v], [wsum], [s]
    return np.repeat(vals, sizes)


def unimodal_fit(y: np.ndarray, w: np.ndarray, max_splits: int = 150) -> tuple[np.ndarray, int]:
    """Best weighted fit that rises then falls. Returns (fit, index of peak)."""
    n = len(y)
    if n < 3:
        return y.copy(), int(np.argmax(y))
    splits = np.unique(np.linspace(0, n - 1, min(n, max_splits)).round().astype(int))
    best, best_sse, best_k = None, np.inf, 0
    for k in splits:
        left = pava(y[:k + 1], w[:k + 1])
        right = pava(y[k + 1:][::-1], w[k + 1:][::-1])[::-1] if k + 1 < n else np.empty(0)
        fit = np.concatenate([left, right])
        sse = np.sum(w * (y - fit) ** 2)
        if sse < best_sse:
            best, best_sse, best_k = fit, sse, k
    return best, int(np.argmax(best))


def filter_offsets(lc: LightCurve, ref: str | None = None, window: float = 2.0) -> dict[str, float]:
    """Rough per-filter magnitude offsets relative to ``ref`` (m_f - m_ref).

    Uses near-simultaneous pairs where possible, otherwise interpolation of the reference
    light curve, otherwise the difference of medians.
    """
    ref = ref or lc.best_filter()
    tr, mr = lc.t[lc.filt == ref], lc.mag[lc.filt == ref]
    out = {ref: 0.0}
    for f in lc.filters:
        if f == ref:
            continue
        tf, mf = lc.t[lc.filt == f], lc.mag[lc.filt == f]
        diffs = []
        for ti, mi in zip(tf, mf):
            d = np.abs(tr - ti)
            j = np.argmin(d)
            if d[j] <= window:
                diffs.append(mi - mr[j])
        if not diffs and len(tr) > 1:
            inside = (tf >= tr.min()) & (tf <= tr.max())
            if inside.any():
                diffs = list(mf[inside] - np.interp(tf[inside], tr, mr))
        out[f] = float(np.median(diffs)) if diffs else float(np.median(mf) - np.median(mr))
    return out


def merged_aligned(lc: LightCurve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = filter_offsets(lc)
    m = lc.mag - np.array([off[f] for f in lc.filt])
    return lc.t, m, lc.err


def filter_amplitude(mag: np.ndarray, err: np.ndarray) -> tuple[float, float]:
    """Peak-to-peak amplitude (outlier-resistant for n >= 8) and its significance."""
    o = np.argsort(mag)
    lo, hi = (o[1], o[-2]) if len(mag) >= 8 else (o[0], o[-1])
    amp = mag[hi] - mag[lo]
    return float(amp), float(amp / np.hypot(err[hi], err[lo]))


def count_reversals(t, m, e, bin_days: float = 1.0, nsig: float = 3.0, min_step: float = 0.1) -> int:
    """Number of significant direction changes after averaging points within ``bin_days``."""
    edges = np.concatenate([[0], np.where(np.diff(t) > bin_days)[0] + 1, [len(t)]])
    bm, be = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        w = 1 / e[a:b] ** 2
        bm.append(np.sum(w * m[a:b]) / w.sum())
        be.append(1 / np.sqrt(w.sum()))
    bm, be = np.array(bm), np.array(be)
    # Zig-zag filter: the anchor is the running extreme in the current direction, and a
    # new direction is only registered once we move significantly away from it.
    signs = []
    anchor = 0
    for i in range(1, len(bm)):
        d = bm[i] - bm[anchor]
        if signs and np.sign(d) == signs[-1]:
            anchor = i                      # extends the current run
        elif abs(d) > max(min_step, nsig * np.hypot(be[i], be[anchor])):
            signs.append(np.sign(d))
            anchor = i
    return max(0, len(signs) - 1)


def evaluate(lc: LightCurve, cfg: PrefilterConfig) -> dict:
    """Pre-filter metrics for one light curve; ``passed`` says whether it survives."""
    lc = lc.select(lc.err <= cfg.max_mag_err)
    res = dict(n_points=len(lc), amplitude=0.0, amplitude_sig=0.0, amp_filter="",
               unimodal_r2=0.0, reversals=99, decline_frac=0.0, passed=False)
    if len(lc) < cfg.min_points:
        return res
    for f in lc.filters:
        sel = lc.filt == f
        if sel.sum() >= 2:
            amp, sig = filter_amplitude(lc.mag[sel], lc.err[sel])
            if amp > res["amplitude"]:
                res.update(amplitude=amp, amplitude_sig=sig, amp_filter=f)

    t, m, e = merged_aligned(lc)
    y, w = -m, 1 / e ** 2                # brightness increases upward
    fit, k = unimodal_fit(y, w)
    ybar = np.sum(w * y) / w.sum()
    sst = np.sum(w * (y - ybar) ** 2)
    res["unimodal_r2"] = float(1 - np.sum(w * (y - fit) ** 2) / sst) if sst > 0 else 0.0
    res["reversals"] = count_reversals(t, m, e)
    span = fit.max() - fit.min()
    res["decline_frac"] = float((fit[k] - fit[-1]) / span) if span > 0 else 0.0
    res["peak_mjd_guess"] = float(t[k])

    res["passed"] = bool(
        res["amplitude"] > cfg.min_amplitude
        and res["amplitude_sig"] > 5
        and res["unimodal_r2"] >= cfg.min_unimodal_r2
        and res["reversals"] <= cfg.max_reversals
        and res["decline_frac"] >= cfg.min_decline_frac
    )
    return res
