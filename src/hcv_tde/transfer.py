"""Transfer training: real ZTF light curves seen through real HCV cadences.

The simulator (``simulator.py``) invents TDE and supernova light curves from analytic
models. Here the same job is done with spectroscopically classified ZTF transients from
the ``ztf/`` project (tdeclf: BTS + TNS labels, ALeRCE g/r photometry):

1. Each ZTF object becomes a *template*: nightly-binned, lightly smoothed g and r
   magnitudes over the main flare, the decline extended past the last detection by the
   object's own late-time power law.
2. The template is placed on a real HCV cadence exactly as a simulation is
   (``simulator.draw_peak`` / ``simulator.observe``): random peak epoch, peak magnitude
   scaled to the field's depth, errors scaled from that source's real HCV errors.
3. Colour in any HST filter comes from a blackbody whose temperature reproduces the ZTF
   g - r colour at that epoch, so F336W ... F814W are predicted from two optical bands.

Each object is resampled onto many cadences. ``group`` (the ZTF object ID) keeps every
copy of one object on the same side of any train/validation split.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PrefilterConfig, SimConfig, TransferConfig
from .lightcurve import LightCurve, filter_wavelength_nm
from .prefilter import evaluate as prefilter_evaluate
from .simulator import Cadence, bb_color, draw_peak, observe

log = logging.getLogger(__name__)

LAM_G, LAM_R = 477.0, 623.0       # ZTF g and r effective wavelengths (nm)
TAIL_T0 = 20.0                    # days; the tail is linear in mag vs log10(t - t_peak + TAIL_T0)
_T_GRID = np.geomspace(2500.0, 60000.0, 400)
_GR_GRID = bb_color(LAM_G, _T_GRID) - bb_color(LAM_R, _T_GRID)   # falls as T rises


def hcv_class(ztf_type, is_tde: bool) -> str | None:
    """ZTF spectroscopic type -> HCV classifier class (None = no matching class)."""
    if is_tde:
        return "TDE"
    t = str(ztf_type).strip().upper()
    if t.startswith("SN IA"):
        return "SNIa"
    if t.startswith("SN II"):
        return "SNII"
    if t.startswith("SN I") or t.startswith("SLSN") or t == "SN":
        return "OtherSN"
    return None   # novae, LBVs, CVs, AGN, ...: no class in the HCV classifier


def temperature_from_gr(gr) -> np.ndarray:
    """Blackbody temperature (K) whose ZTF g - r equals ``gr`` (clipped to 2,500-60,000 K)."""
    return np.interp(gr, _GR_GRID[::-1], _T_GRID[::-1])


@dataclass
class ZTFTemplate:
    oid: str
    label: str
    t: np.ndarray          # days from the ZTF peak, a daily grid over the observed flare
    m_r: np.ndarray        # r-band(-equivalent) magnitude on that grid
    gr: np.ndarray         # g - r colour on that grid
    tail_slope: float      # mag per dex of (t + TAIL_T0) past the last observed day; 0 = no tail
    tail_end: float        # last day (from peak) the extended tail reaches

    @property
    def peak_mag(self) -> float:
        return float(np.min(self.m_r))

    def evaluate(self, dt, lam) -> np.ndarray:
        """Magnitude at days-from-peak ``dt`` in filters of wavelength ``lam`` (nm).
        NaN before the first ZTF point and after the tail: the source isn't detectable there."""
        dt = np.asarray(dt, float)
        m = np.interp(dt, self.t, self.m_r, left=np.nan, right=np.nan)
        gr = np.interp(dt, self.t, self.gr, left=np.nan, right=self.gr[-1])
        tail = (dt > self.t[-1]) & (dt <= self.tail_end)
        m[tail] = self.m_r[-1] + self.tail_slope * (np.log10(dt[tail] + TAIL_T0)
                                                    - np.log10(self.t[-1] + TAIL_T0))
        temp = temperature_from_gr(gr)
        return m + bb_color(lam, temp) - bb_color(LAM_R, temp)


def _running_median(t: np.ndarray, m: np.ndarray, width: float) -> np.ndarray:
    return np.array([np.median(m[np.abs(t - ti) <= width / 2]) for ti in t])


def build_template(lc: pd.DataFrame, oid: str, label: str, cfg: TransferConfig) -> ZTFTemplate | None:
    """ZTF detections (tdeclf cache format: mjd, band, mag, flux) -> template, or None if too sparse."""
    lc = lc[(lc["flux"] > 0) & lc["mag"].notna() & lc["band"].isin(["g", "r"])]
    if len(lc) < cfg.min_detections:
        return None
    t_pk = lc.loc[lc["flux"].idxmax(), "mjd"]
    lc = lc[(lc["mjd"] >= t_pk + cfg.flare_window[0]) & (lc["mjd"] <= t_pk + cfg.flare_window[1])]
    if len(lc) < cfg.min_detections:
        return None

    curves = {}
    for b, d in lc.groupby("band"):
        nightly = d.groupby(np.round(d["mjd"] - t_pk))["mag"].median()
        if len(nightly) >= 3:
            tn = nightly.index.to_numpy(float)
            curves[b] = (tn, _running_median(tn, nightly.to_numpy(float), cfg.smooth_days))
    if not curves:
        return None
    grid = np.arange(min(c[0].min() for c in curves.values()), max(c[0].max() for c in curves.values()) + 1)
    on_grid = {b: np.interp(grid, tn, mn, left=np.nan, right=np.nan) for b, (tn, mn) in curves.items()}
    mg, mr = on_grid.get("g", np.full(len(grid), np.nan)), on_grid.get("r", np.full(len(grid), np.nan))
    paired = np.isfinite(mg) & np.isfinite(mr)
    gr_typ = float(np.median(mg[paired] - mr[paired])) if paired.any() else 0.0
    gr = np.where(paired, mg - mr, gr_typ)
    m_r = np.where(np.isfinite(mr), mr, mg - gr)
    if grid.max() < 10:     # needs some decline to be a useful template
        return None
    if grid.min() > -cfg.min_pre_peak_days:   # no rise data: the source would "switch on" at peak
        return None

    t_last, slope = float(grid[-1]), 0.0
    late = grid >= max(0.5 * t_last, 10.0)
    if late.sum() >= 3:
        s = np.polyfit(np.log10(grid[late] + TAIL_T0), m_r[late], 1)[0]
        slope = float(s) if s > 0 else 0.0            # fading only; a re-brightening gets no tail
    tail_end = t_last + cfg.tail_extend * t_last if slope > 0 else t_last
    return ZTFTemplate(str(oid), label, grid, m_r, gr, slope, tail_end)


def _load_one(root: Path, oid: str, label: str, cfg: TransferConfig) -> ZTFTemplate | None:
    path = root / "cache" / "lightcurves" / f"{oid}.parquet"
    if not path.exists():
        return None
    return build_template(pd.read_parquet(path), oid, label, cfg)


def load_ztf_templates(cfg: TransferConfig, n_jobs: int = -1) -> list[ZTFTemplate]:
    """Templates for every labelled ZTF object whose class the HCV classifier knows."""
    from joblib import Parallel, delayed

    root = Path(cfg.ztf_root)
    table = pd.read_parquet(root / "work" / "features.parquet")
    ztf_type = table["bts_type"].where(table["bts_type"].notna(), table["tns_type"])
    table = table.assign(cls=[hcv_class(t, bool(d)) for t, d in zip(ztf_type, table["is_tde"])])
    table = table[table["cls"].isin(cfg.classes)]
    tpls = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_load_one)(root, oid, cls, cfg) for oid, cls in zip(table["oid"], table["cls"]))
    tpls = [t for t in tpls if t is not None]
    log.info("ZTF templates: %s (from %d labelled objects)",
             pd.Series([t.label for t in tpls]).value_counts().to_dict(), len(table))
    return tpls


def resample(tpl: ZTFTemplate, cadence: Cadence, rng: np.random.Generator,
             det_err_limit: float = 0.5, min_points: int = 5) -> tuple[LightCurve | None, dict]:
    """``tpl`` observed with a real HCV ``cadence`` (same placement and errors as a simulation)."""
    t0, m_peak = draw_peak(cadence, rng)
    lam = np.array([filter_wavelength_nm(f) for f in cadence.filt])
    m_true = tpl.evaluate(cadence.t - t0, lam) + (m_peak - tpl.peak_mag)
    return (observe(m_true, cadence, rng, det_err_limit, min_points),
            dict(cls=tpl.label, group=tpl.oid, t0=t0, m_ref=m_peak))


def _resample_batch(tpls: list[ZTFTemplate], cadences: list[Cadence], n: int, sim: SimConfig,
                    pcfg: PrefilterConfig, seed: int) -> list[tuple[LightCurve, dict]]:
    rng = np.random.default_rng(seed)
    out, attempts = [], 0
    while len(out) < n and attempts < n * sim.max_attempts_factor:
        attempts += 1
        lc, params = resample(tpls[rng.integers(len(tpls))], cadences[rng.integers(len(cadences))],
                              rng, sim.detection_err_limit, pcfg.min_points)
        if lc is None:
            continue
        if sim.apply_prefilter and not prefilter_evaluate(lc, pcfg)["passed"]:
            continue
        out.append((lc, params))
    return out


def build_transfer_set(tpls: list[ZTFTemplate], cadences: list[Cadence], cfg: TransferConfig,
                       sim: SimConfig, pcfg: PrefilterConfig, n_jobs: int = -1,
                       chunk: int = 100) -> list[tuple[LightCurve, dict]]:
    """``cfg.n_per_class`` resampled light curves per class; ``params['group']`` = ZTF object."""
    from joblib import Parallel, delayed

    by_class = {c: [t for t in tpls if t.label == c] for c in cfg.classes}
    jobs = []
    for ci, (cls, group) in enumerate(by_class.items()):
        if not group:
            log.warning("No ZTF templates for class %s; it is left out", cls)
            continue
        for j in range(0, cfg.n_per_class, chunk):
            jobs.append((group, min(chunk, cfg.n_per_class - j), sim.seed + 7919 * (ci + 1) + j))
    batches = Parallel(n_jobs=n_jobs)(
        delayed(_resample_batch)(g, cadences, n, sim, pcfg, seed) for g, n, seed in jobs)
    out = [s for b in batches for s in b]
    for i, (lc, _) in enumerate(out):
        lc.source_id = f"ztf{i}"
    return out
