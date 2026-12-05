"""Light curve + best-fit TDE template figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .lightcurve import LightCurve, filter_wavelength_nm
from .template import FitResult

# Categorical slots, assigned in fixed order (bluest filter first) - never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def plot_candidate(lc: LightCurve, fit: FitResult, path: Path, title: str = "", subtitle: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    filters = sorted(lc.filters, key=filter_wavelength_nm)[: len(SERIES)]
    tgrid = np.linspace(min(lc.t.min(), fit.t_peak - 3 * fit.sigma_rise) if fit.success else lc.t.min(),
                        lc.t.max() + 0.1 * max(np.ptp(lc.t), 10), 600)
    for i, f in enumerate(filters):
        s = lc.filt == f
        color = SERIES[i]
        ax.errorbar(lc.t[s], lc.mag[s], yerr=lc.err[s], fmt="o", ms=6, color=color, ecolor=color,
                    elinewidth=1, capsize=0, mec=SURFACE, mew=1.5, label=f, zorder=3)
        if fit.success:
            ax.plot(tgrid, fit.model(tgrid, np.full(len(tgrid), f)), color=color, lw=2, alpha=0.85, zorder=2)
    if fit.success:
        ax.axvline(fit.t_peak, color=INK_2, lw=1, ls="--", zorder=1)
        ax.text(fit.t_peak, 0.02, " peak", transform=ax.get_xaxis_transform(), color=INK_2, fontsize=8)
    lo = min(lc.mag.min(), fit.m_peak if fit.success else np.inf) - 0.3
    ax.set_ylim(lc.mag.max() + 0.5, lo)    # magnitudes: brighter is up
    ax.set_xlabel("MJD", color=INK_2)
    ax.set_ylabel("magnitude", color=INK_2)
    ax.grid(color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    leg = ax.legend(frameon=False, fontsize=8, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_title(subtitle, loc="left", color=INK_2, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
