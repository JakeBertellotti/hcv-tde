"""Light-curve container and HST filter helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LightCurve:
    t: np.ndarray        # MJD
    mag: np.ndarray
    err: np.ndarray
    filt: np.ndarray     # filter names, e.g. "ACS_F814W"
    source_id: int | str = -1

    def __post_init__(self):
        order = np.argsort(self.t, kind="stable")
        self.t = np.asarray(self.t, float)[order]
        self.mag = np.asarray(self.mag, float)[order]
        self.err = np.asarray(self.err, float)[order]
        self.filt = np.asarray(self.filt).astype(str)[order]

    def __len__(self) -> int:
        return len(self.t)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, source_id=None) -> "LightCurve":
        sid = source_id if source_id is not None else (df["match_id"].iloc[0] if "match_id" in df else -1)
        return cls(df["mjd"].to_numpy(), df["mag"].to_numpy(), df["mag_err"].to_numpy(),
                   df["filter"].to_numpy(), sid)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"match_id": self.source_id, "filter": self.filt, "mjd": self.t,
                             "mag": self.mag, "mag_err": self.err})

    def select(self, mask: np.ndarray) -> "LightCurve":
        return LightCurve(self.t[mask], self.mag[mask], self.err[mask], self.filt[mask], self.source_id)

    @property
    def filters(self) -> list[str]:
        return list(np.unique(self.filt))

    def counts(self) -> dict[str, int]:
        f, n = np.unique(self.filt, return_counts=True)
        return dict(zip(f, n))

    def best_filter(self) -> str:
        """The filter with the most points (ties broken by time span)."""
        c = self.counts()
        return max(c, key=lambda f: (c[f], np.ptp(self.t[self.filt == f])))


_FILTER_RE = re.compile(r"F(\d{3,4})(LP|W|M|N|X)", re.IGNORECASE)


def filter_wavelength_nm(name: str) -> float:
    """Approximate pivot wavelength (nm) from an HST filter name like 'WFC3_F160W'.

    HST filters encode the wavelength in nm, except near-IR (WFC3/IR, NICMOS) filters
    whose 3-digit code is in units of 10 nm (F160W -> 1600 nm).
    """
    m = _FILTER_RE.search(name)
    if not m:
        return 600.0
    code = m.group(1)
    val = float(code)
    upper = name.upper()
    is_ir = "IR" in upper.replace("WFC3_UVIS", "") or "NIC" in upper
    if len(code) == 3 and val < 200 and (is_ir or (upper.startswith("WFC3") and val >= 98)):
        val *= 10
    return val
