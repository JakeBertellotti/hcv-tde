"""Synthetic ZTF-like light curves for offline tests.

TDEs: slow Gaussian rise, ~t^-5/3 decay, blue and roughly constant colour, nuclear.
Others: fast rise, steep decay, reddening with time, offset from the host centre.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tdeclf.features import flare_model
from tdeclf.lightcurves import ZP_UJY, mag_to_flux

T0 = 59000.0


def make_alerce_detections(rng: np.random.Generator, is_tde: bool, peak_mag: float = 17.8,
                           hard: bool = False) -> pd.DataFrame:
    """Raw ALeRCE-style detections (fid, mjd, magpsf, sigmapsf, isdiffpos, distnr).
    hard=True draws overlapping class distributions (nuclear SNe, slow SNe, red TDEs)."""
    if hard:
        if is_tde:
            sigma, p, t0 = rng.uniform(10, 35), rng.normal(5 / 3, 0.35), 30.0
            gr0, dgr, offset = rng.normal(-0.25, 0.25), rng.normal(0.05, 0.2), abs(rng.normal(0.3, 0.4))
        else:
            sigma, p, t0 = rng.uniform(5, 25), rng.uniform(1.5, 4.0), 20.0
            gr0, dgr, offset = rng.normal(0.0, 0.25), rng.normal(0.4, 0.35), abs(rng.normal(0.9, 0.9))
        peak_mag = rng.uniform(17.0, 18.5)
    elif is_tde:
        sigma, p, t0, gr0, dgr, offset = rng.uniform(15, 35), rng.normal(5 / 3, 0.2), 30.0, -0.3, 0.0, 0.15
    else:
        sigma, p, t0, gr0, dgr, offset = rng.uniform(4, 12), rng.uniform(2.8, 4.5), 15.0, 0.0, 0.8, 2.5
    rows = []
    for fid, band_off in ((1, 0.0), (2, -gr0)):
        t_end = 200 if is_tde or hard else 60  # SNe drop below the limit within ~2 months
        t = np.sort(rng.uniform(T0 - 3 * sigma, T0 + t_end, rng.integers(20, 40)))
        amp = 10 ** (-0.4 * (peak_mag + band_off - ZP_UJY))
        flux = flare_model(t, np.log10(amp), T0, np.log10(sigma), p, np.log10(t0))
        if fid == 2:  # reddening: r brightens relative to g after peak
            flux = flux * 10 ** (0.4 * dgr * np.clip((t - T0) / 100, 0, None))
        mag = ZP_UJY - 2.5 * np.log10(np.clip(flux, 1e-3, None))
        keep = mag < 20.5
        err = 0.03 + 0.05 * np.clip(mag - 17, 0, None)
        mag = mag + rng.normal(0, err)
        rows.append(pd.DataFrame({
            "fid": fid, "mjd": t[keep], "magpsf": mag[keep], "sigmapsf": err[keep],
            "isdiffpos": 1, "distnr": np.abs(rng.normal(offset, 0.1, keep.sum())),
        }))
    return pd.concat(rows, ignore_index=True)


def make_sample(n: int = 80, tde_frac: float = 0.2, seed: int = 0, hard: bool = False):
    """(labels table, {oid: normalized light curve})."""
    from tdeclf.lightcurves import normalize_detections
    rng = np.random.default_rng(seed)
    labels, lcs = [], {}
    for i in range(n):
        is_tde = i < int(n * tde_frac)
        oid = f"ZTF20{chr(97 + i % 26)}{i:06d}"
        lcs[oid] = normalize_detections(oid, make_alerce_detections(rng, is_tde, hard=hard))
        labels.append({"oid": oid, "iau_name": None, "ra": rng.uniform(0, 360),
                       "dec": rng.uniform(-30, 80), "bts_type": "TDE" if is_tde else "SN Ia",
                       "tns_type": None, "source": "bts", "is_tde": is_tde})
    return pd.DataFrame(labels), lcs


__all__ = ["make_alerce_detections", "make_sample", "mag_to_flux"]
