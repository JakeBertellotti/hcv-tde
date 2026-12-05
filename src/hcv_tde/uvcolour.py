"""Empirical rest-frame UV behaviour of real transients, attached to the ZTF templates.

ZTF templates (hcv_tde.transfer.ZTFTemplate) give colours at other wavelengths from the blackbody temperature
that matches g - r. Below ~430 nm that extrapolation is wrong for real objects (measured from Swift UVOT):
SNe Ia are 0.7 (U) to 3.5 (UVM2) mag FAINTER than the blackbody fixed by their own optical colour, while
TDEs are 0.2-0.8 mag BRIGHTER (their optical colour is near the Rayleigh-Jeans limit and understates T).

For every real Swift object this module stores its UV departure curve
    delta_f(phase) = [m_f - m_ref] - [blackbody colour (f vs ref) at the object's optical temperature]
for f in U, UVW1, UVM2 (UVW2 is not used: red leak), with phase in rest-frame days from optical peak.
UVTemplate(base, curve) evaluates   m(dt, lam) = base.evaluate(dt, lam) + delta(dt, lam), where delta is
interpolated in rest wavelength: 0 at >= 433 nm (B), linear between the filter pivots, the UVM2 value below.

Data (real, public): SOUSA (Brown et al., github.com/pbrown801/SOUSA; SNe, Vega -> AB with Breeveld+2011) and
manyTDE (Mummery et al. 2024, github.com/sjoertvv/manyTDE; host-subtracted UVOT + ZTF). Built by
scripts/uv_colours.py into data/uvot/uv_departures.parquet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LAM_B = 433.0                                     # nm: departures are zero from B redwards
FILTERS = ("UVM2", "UVW1", "U")                   # used; UVW2 excluded (red leak)


@dataclass
class UVCurve:
    name: str
    cls: str
    lam: np.ndarray                               # rest pivot (nm) per filter, increasing
    phase: list                                   # per filter: rest days from optical peak (sorted)
    delta: list                                   # per filter: smoothed departure (mag)

    def at(self, dt: np.ndarray, lam: np.ndarray) -> np.ndarray:
        dt = np.asarray(dt, float).ravel()
        lam = np.broadcast_to(np.asarray(lam, float), np.shape(dt)).ravel()
        ys = np.vstack([np.stack([np.interp(dt, p, d) for p, d in zip(self.phase, self.delta)]),
                        np.zeros((1, dt.size))])                       # (nf+1, n): edge-held in phase
        xs = np.append(self.lam, LAM_B)
        j = np.clip(np.searchsorted(xs, lam), 1, len(xs) - 1)
        w = np.clip((lam - xs[j - 1]) / (xs[j] - xs[j - 1]), 0.0, 1.0)
        k = np.arange(dt.size)
        out = (1 - w) * ys[j - 1, k] + w * ys[j, k]
        out[lam >= LAM_B] = 0.0
        return out


def build_curves(dep: pd.DataFrame, smooth_days: float = 6.0, min_points: int = 3) -> dict:
    """dep: rows (name, cls, phase, filt, lam_rest, delta). Returns {cls: [UVCurve]}. A filter an object lacks
    is filled with the class-median curve of that filter (phase bins of 5 d)."""
    dep = dep[dep.filt.isin(FILTERS) & np.isfinite(dep.delta) & (dep.phase > -40) & (dep.phase < 400)]
    med = {}
    for (c, f), g in dep.groupby(["cls", "filt"]):
        b = np.floor(g.phase / 5) * 5 + 2.5
        m = g.groupby(b).delta.median()
        med[(c, f)] = (m.index.to_numpy(float), m.to_numpy(float), float(g.lam_rest.median()))
    out = {}
    for (nm, c), g in dep.groupby(["name", "cls"]):
        lam, ph, de, have = [], [], [], 0
        for f in FILTERS:
            h = g[g.filt == f].sort_values("phase")
            if len(h) >= min_points:
                t = h.phase.to_numpy(float)
                sm = np.array([np.median(h.delta.to_numpy()[np.abs(t - ti) <= smooth_days / 2]) for ti in t])
                lam.append(float(h.lam_rest.median())); ph.append(t); de.append(sm); have += 1
            elif (c, f) in med:
                p, d, l = med[(c, f)]
                lam.append(l); ph.append(p); de.append(d)
        if have == 0 or len(lam) < len(FILTERS):
            continue
        o = np.argsort(lam)
        out.setdefault(c, []).append(UVCurve(nm, c, np.array(lam)[o], [ph[i] for i in o], [de[i] for i in o]))
    return out


class UVTemplate:
    """A ZTF template whose rest-frame UV follows a real Swift object of the same class."""

    def __init__(self, base, curve: UVCurve):
        self.base, self.curve = base, curve
        self.oid, self.label = base.oid, base.label
        self.t, self.tail_end = base.t, base.tail_end

    @property
    def peak_mag(self) -> float:
        return self.base.peak_mag

    def evaluate(self, dt, lam) -> np.ndarray:
        dt = np.asarray(dt, float)
        lam = np.broadcast_to(np.asarray(lam, float), dt.shape)
        m = self.base.evaluate(dt, lam)
        uv = lam < LAM_B
        if uv.any():
            m = m.copy()
            m[uv] = m[uv] + self.curve.at(dt[uv], lam[uv])
        return m


def attach(templates: dict, curves: dict, seed: int = 0) -> dict:
    """{cls: [ZTFTemplate]} -> {cls: [UVTemplate]}; Swift curves of the same class assigned in a seeded
    random cycle (every curve used before any repeats). Classes without curves are returned unchanged."""
    rng = np.random.default_rng(seed)
    out = {}
    for c, tps in templates.items():
        cv = curves.get(c, [])
        if not cv:
            out[c] = list(tps)
            continue
        order = []
        while len(order) < len(tps):
            order += list(rng.permutation(len(cv)))
        out[c] = [UVTemplate(tp, cv[i]) for tp, i in zip(tps, order)]
    return out
