"""Assemble model inputs: tabular features, raw-observation sequences, labels, groups."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, select_flare

log = logging.getLogger(__name__)

SEQ_CHANNELS = ["t", "flux", "flux_err", "mag"]  # per-observation inputs, plus a band id


@dataclass
class Dataset:
    table: pd.DataFrame            # one row per object: labels + features
    X: pd.DataFrame                # FEATURE_COLUMNS, NaN where a fit failed
    y: np.ndarray                  # 1 = TDE
    groups: np.ndarray             # GroupKFold groups
    seqs: list[np.ndarray] | None  # per object (n_obs, len(SEQ_CHANNELS) + 1)

    def __len__(self):
        return len(self.y)


def make_groups(table: pd.DataFrame, by: str = "oid", cell_deg: float = 2.0) -> np.ndarray:
    """'oid': each object is its own group (duplicates across catalogues collapse to one).
    'sky': coarse equal-area-ish sky cells, so near neighbours never straddle folds."""
    if by == "oid":
        return pd.factorize(table["oid"])[0]
    if by == "sky":
        dec_bin = np.floor(table["dec"] / cell_deg)
        ra_bin = np.floor(table["ra"] * np.cos(np.radians(table["dec"])) / cell_deg)
        return pd.factorize(dec_bin.astype(str) + "_" + ra_bin.astype(str))[0]
    raise ValueError(f"unknown group_by={by!r}")


def lightcurve_to_sequence(lc: pd.DataFrame) -> np.ndarray:
    """Raw detections -> (n, 5) float32: [t/100 rel. to peak, flux/peak, err/peak,
    (mag-18)/2, band]. Normalising by peak flux makes shapes comparable; the mag
    channel keeps absolute brightness information."""
    lc = select_flare(lc).sort_values("mjd")
    if lc.empty:
        return np.zeros((0, len(SEQ_CHANNELS) + 1), dtype=np.float32)
    peak = lc["flux"].max()
    t_peak = lc.loc[lc["flux"].idxmax(), "mjd"]
    return np.column_stack([
        (lc["mjd"] - t_peak) / 100.0,
        lc["flux"] / peak,
        lc["flux_err"] / peak,
        (lc["mag"] - 18.0) / 2.0,
        (lc["band"] == "r").astype(float),
    ]).astype(np.float32)


def build_dataset(table: pd.DataFrame, lightcurves: dict[str, pd.DataFrame] | None,
                  max_peak_mag: float | None = 18.5, min_detections: int = 6,
                  group_by: str = "oid", peak_cut_sources: tuple[str, ...] = ("tns",)) -> Dataset:
    """max_peak_mag applies only to rows whose `source` is in peak_cut_sources.
    BTS rows were already magnitude-selected by BTS's own photometry; re-cutting
    them on our fitted alert-photometry peak discards ~30% of BTS TDEs."""
    t = table.copy()
    n0 = len(t)
    t = t[t["n_det"] >= min_detections]
    if max_peak_mag is not None:
        peak = t[["g_peak_mag", "r_peak_mag"]].min(axis=1)
        applies = t["source"].isin(peak_cut_sources) if peak_cut_sources else True
        t = t[~applies | (peak <= max_peak_mag)]
    t = t[t[["g_peak_mag", "r_peak_mag"]].notna().any(axis=1)]  # at least one band fit
    t = t.reset_index(drop=True)
    log.info("Dataset: kept %d/%d objects (%d TDEs)", len(t), n0, t["is_tde"].sum())

    seqs = None
    if lightcurves is not None:
        seqs = [lightcurve_to_sequence(lightcurves[o]) for o in t["oid"]]
    return Dataset(table=t, X=t[FEATURE_COLUMNS].astype(float), y=t["is_tde"].astype(int).to_numpy(),
                   groups=make_groups(t, group_by), seqs=seqs)
