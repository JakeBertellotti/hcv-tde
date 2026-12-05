"""Paths and tunable parameters shared across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# MAST catalogs API (verified columns, Oct 2026):
#   hcvsummary: MatchID, Filter, GroupID, SubGroupID, RA, Dec, AutoClass, ExpertClass,
#               VarQualFlag, FilterDetFlag, NumLC, MeanMag, MeanCorrMag, MAD, Chi2
#   hcv:        MatchID, Filter, MJD, ImageName, Mag, CorrMag, MagErr, CI, D
MAST_API = "https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3"
VIZIER_HCV = "J/A+A/630/A92"
VIZIER_HYPERLEDA = "VII/237/pgc"

TDE_INDEX = -5.0 / 3.0


@dataclass
class Paths:
    root: Path = Path("data")

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def catalog(self) -> Path:
        return self.root / "hcv_catalog.parquet"

    @property
    def lightcurves(self) -> Path:
        return self.root / "hcv_lightcurves.parquet"

    @property
    def prefiltered(self) -> Path:
        return self.root / "prefiltered.parquet"

    @property
    def fits(self) -> Path:
        return self.root / "template_fits.parquet"

    @property
    def training_set(self) -> Path:
        return self.root / "sim_features.parquet"

    @property
    def sim_lightcurves(self) -> Path:
        return self.root / "sim_lightcurves.parquet"

    @property
    def train_set(self) -> Path:          # real labelled + simulated top-up (stage "labels")
        return self.root / "train_features.parquet"

    @property
    def train_lightcurves(self) -> Path:
        return self.root / "train_lightcurves.parquet"

    @property
    def transfer_set(self) -> Path:       # ZTF light curves on HCV cadences + simulated top-up
        return self.root / "transfer_features.parquet"

    @property
    def transfer_lightcurves(self) -> Path:
        return self.root / "transfer_lightcurves.parquet"

    @property
    def model(self) -> Path:
        return self.root / "lgbm_model.txt"

    @property
    def ranked(self) -> Path:
        return self.root / "ranked_candidates.csv"

    @property
    def plots(self) -> Path:
        return self.root / "plots"

    def ensure(self) -> "Paths":
        for p in (self.root, self.cache, self.plots):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class PrefilterConfig:
    min_points: int = 5
    max_mag_err: float = 0.5           # drop detections noisier than this
    min_amplitude: float = 1.0         # mag, in at least one filter
    min_unimodal_r2: float = 0.75      # variance explained by a single-peak fit
    max_reversals: int = 1             # significant direction changes allowed around the peak
    min_decline_frac: float = 0.5      # post-peak fading must be >= this fraction of amplitude
    nucleus_radius_arcsec: float = 2.0  # HyperLEDA positions are good to ~1-2"
    galaxy_search_arcmin: float = 3.0


@dataclass
class FitConfig:
    rise: str = "gaussian"             # "gaussian", "exponential" or "best"
    index_prior_mean: float = TDE_INDEX
    index_prior_sigma: float = 0.5
    index_bounds: tuple[float, float] = (-5.0, -0.3)
    mag_err_floor: float = 0.02
    n_starts: int = 6


@dataclass
class SimConfig:
    classes: tuple[str, ...] = ("TDE", "SNIa", "SNII", "AGN", "Periodic")
    n_per_class: int = 2000
    max_attempts_factor: int = 30      # give up after n_per_class * this many draws
    detection_err_limit: float = 0.5   # simulated points noisier than this are non-detections
    apply_prefilter: bool = True       # train only on sims that would survive the real pre-filter
    seed: int = 42


@dataclass
class LabelConfig:
    radius_arcsec: float = 1.0         # cross-match radius against VSX / Milliquas / Asiago
    min_real_per_class: int = 50       # below this, the class is topped up with simulations
    sim_weight: float = 0.5            # training weight of a simulated example (real = 1)
    require_prefilter: bool = False    # True: only real labelled sources that pass the pre-filter


@dataclass
class TransferConfig:
    """Transfer training: spectroscopically labelled ZTF light curves (from ``ztf/``, the
    tdeclf project) resampled onto real HCV cadences, in place of simulated TDEs and SNe."""
    ztf_root: Path = Path("ztf/data")   # tdeclf data dir: work/features.parquet + cache/lightcurves/
    classes: tuple[str, ...] = ("TDE", "SNIa", "SNII", "OtherSN")   # taken from real ZTF light curves
    sim_classes: tuple[str, ...] = ("AGN", "Periodic")             # no labelled ZTF examples: simulated
    n_per_class: int = 2000
    min_detections: int = 10           # per ZTF object, inside the flare window
    flare_window: tuple[float, float] = (-150.0, 400.0)   # days around the ZTF peak kept as the template
    smooth_days: float = 3.0           # running-median width applied to nightly-binned ZTF magnitudes
    min_pre_peak_days: float = 5.0     # template must start this many days before peak (else its rise is unknown)
    tail_extend: float = 1.0           # extend the decline past the last ZTF point by this x the post-peak span
    folds: int = 5                     # grouped by ZTF object in transfer-eval


@dataclass
class ScoreConfig:
    w_classifier: float = 0.6
    w_fit: float = 0.25
    w_index: float = 0.15
    fit_softness: float = 3.0          # Q_fit = exp(-max(0, chi2_red - 1) / softness)
    nucleus_bonus: float = 0.1         # multiplicative boost for sources near a galaxy nucleus
    n_plots: int = 50
    apply_cuts: bool = False           # True: drop sources failing cuts.TDECuts instead of flagging
    cut_penalty: float = 0.5           # multiplicative score penalty when flagged (apply_cuts=False)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    prefilter: PrefilterConfig = field(default_factory=PrefilterConfig)
    fit: FitConfig = field(default_factory=FitConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    n_jobs: int = -1
