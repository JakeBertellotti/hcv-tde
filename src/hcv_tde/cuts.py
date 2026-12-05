"""Recommended physical cuts that reject sources whose light curves do not look like a TDE.

The defaults are motivated by the optical TDE population (e.g. van Velzen et al. 2021,
Hammerstein et al. 2023) and by the contaminant models in ``simulator.py``:

* SNe Ia/II redden quickly after peak; TDEs stay hot (2-4e4 K) and nearly constant in colour.
* SNe II rise in days; TDE rises are weeks.
* Exponential (SN-like) declines force the power-law fit to an extreme index; TDEs sit near -5/3.
* AGN and periodic variables re-brighten, so their single-peak fits are poor.

They are *flags*, not hard drops, unless ``ScoreConfig.apply_cuts`` is set. Run
``hcv-tde cuts`` to see each cut's TDE retention vs contaminant rejection on the simulated
set and tune the thresholds before relying on them.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd


@dataclass
class TDECuts:
    # template fit
    index_min: float = -3.0          # decay index p: TDEs ~ -5/3; steeper = SN-like exponential
    index_max: float = -0.8          # flatter than this looks like a plateau / AGN
    sigma_rise_min: float = 5.0      # days; SNe II and fast transients rise faster
    sigma_rise_max: float = 150.0    # days; slower rises are AGN-like
    tau_max: float = 400.0           # days
    chi2_red_max: float = 5.0        # generous: HCV errors are often underestimated
    delta_bic_min: float = 10.0      # TDE template must beat a per-filter constant decisively
    # light-curve shape (features)
    unimodal_r2_min: float = 0.8
    reversals_max: int = 1
    decline_time_min_days: float = 20.0   # need enough post-peak baseline to measure a decay
    loglin_ratio_min: float = 0.0    # decline better fit linear-in-log(t) (power law) than linear-in-t
    # colour (only applied when two filters overlap in time)
    color_per_dex_max: float = -1.0  # m_blue - m_red per dex of wavelength; T >~ 1.2e4 K is bluer than this
    color_slope_max: float = 0.5     # mag / 100 d reddening; SNe redden ~1-2 mag in 100 d
    # periodicity
    ls_power_max: float = 0.6
    # classifier (off by default; set by ``hcv-tde optimize``)
    p_tde_min: float = -np.inf


def _check(df: pd.DataFrame, cuts: TDECuts) -> dict[str, pd.Series]:
    """Each entry is True where the source passes (NaN inputs pass: absence isn't evidence)."""
    def ok(cond, col):
        return cond | df[col].isna() if col in df else pd.Series(True, index=df.index)

    c = cuts
    tests = {}
    if "index" in df:
        tests["index"] = ok(df["index"].between(c.index_min, c.index_max), "index")
        tests["sigma_rise"] = ok(df["sigma_rise"].between(c.sigma_rise_min, c.sigma_rise_max), "sigma_rise")
        tests["tau"] = ok(df["tau"] <= c.tau_max, "tau")
        tests["chi2_red"] = ok(df["chi2_red"] <= c.chi2_red_max, "chi2_red")
        tests["delta_bic"] = ok(df["delta_bic"] >= c.delta_bic_min, "delta_bic")
    if "unimodal_r2" in df:
        tests["unimodal"] = ok(df["unimodal_r2"] >= c.unimodal_r2_min, "unimodal_r2")
        tests["reversals"] = ok(df["reversals"] <= c.reversals_max, "reversals")
    if "decline_time" in df:   # stored as log10(days + 1)
        tests["decline_time"] = ok(df["decline_time"] >= np.log10(c.decline_time_min_days + 1), "decline_time")
    if "decl_loglin_ratio" in df:
        tests["power_law_decline"] = ok(df["decl_loglin_ratio"] >= c.loglin_ratio_min, "decl_loglin_ratio")
    if "color_mean" in df:
        tests["blue"] = ok(df["color_mean"] <= c.color_per_dex_max, "color_mean")
        tests["no_reddening"] = ok(df["color_slope"] <= c.color_slope_max, "color_slope")
    if "ls_power" in df:
        tests["aperiodic"] = ok(df["ls_power"] <= c.ls_power_max, "ls_power")
    if "p_TDE" in df and np.isfinite(c.p_tde_min):
        tests["classifier"] = ok(df["p_TDE"] >= c.p_tde_min, "p_TDE")
    return tests


def apply_cuts(df: pd.DataFrame, cuts: TDECuts | None = None) -> pd.DataFrame:
    """Adds ``passes_cuts`` and ``failed_cuts`` (comma-separated names) columns."""
    tests = _check(df, cuts or TDECuts())
    out = df.copy()
    if not tests:
        out["passes_cuts"], out["failed_cuts"] = True, ""
        return out
    t = pd.DataFrame(tests)
    out["passes_cuts"] = t.all(axis=1)
    out["failed_cuts"] = t.apply(lambda r: ",".join(k for k, v in r.items() if not v), axis=1)
    return out


def cut_efficiency(df: pd.DataFrame, label_col: str = "label", cuts: TDECuts | None = None) -> pd.DataFrame:
    """Fraction of each simulated class surviving each cut individually and all together.

    Good cuts keep TDE near 1 and push the other columns down.
    """
    tests = _check(df, cuts or TDECuts())
    t = pd.DataFrame(tests)
    t["ALL"] = t.all(axis=1)
    return t.groupby(df[label_col]).mean().T.round(3)


def describe() -> str:
    return "\n".join(f"{f.name:24s} {getattr(TDECuts(), f.name)}" for f in fields(TDECuts))
