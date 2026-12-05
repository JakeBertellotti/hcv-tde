"""Sparse-light-curve TDE scoring by Bayesian model comparison.

Works with any number of points >= 2 (one filter or many), because nothing is
estimated from the light curve's shape directly: each class is a *generative* model
whose nuisance parameters are integrated out under population priors.

Data model, in AB flux units (m = 25 -> F = 1):

    F_i = c_b(i) + A * s_T(t_i - t0, lam_b(i)) + noise_i            (flare classes)
    F_i = c_b(i) + Fbar_b * chroma_b * x(t_i) + noise_i,  x ~ DRW   (stochastic)
    F_i = c_b(i) + noise_i                                           (constant)

c_b is the (host / quiescent) level in filter b. It is integrated out analytically
under a flat prior, identically in every model, so its normalisation cancels in all
Bayes factors.  For a flare of fixed template T and peak time t0, the log-likelihood
ratio against a constant source is exactly

    log L(A) - log L_const = A * b - 0.5 * A**2 * a,
    a = s^T P s,  b = s^T P F,   P = W - W X (X^T W X)^-1 X^T W  (W = diag 1/sigma^2)

and P only removes each filter's weighted mean.  A (log-uniform, or a luminosity
function when the distance is known), t0 (uniform over the window in which the flare
could touch the data) and T (uniform over each class's template library) are summed
on grids.  t0 values that put the whole flare between visits give exactly a ratio of 1,
which is the built-in Occam penalty for sparse sampling.

Templates are hcv_tde.transfer.ZTFTemplate objects (real ZTF g/r light curves,
HST colours from the blackbody temperature that matches g - r).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

LN10_04 = 0.4 * np.log(10.0)            # dF/F per mag
LAM_REF = 600.0

# Peak absolute magnitude (ZTF r, Planck18 distances, (1+z) K-correction only) per class:
# mean, sigma.  Measured from the hcv-tde ZTF template set with TNS redshifts
# (TDE n=101, SNIa 6006, SNII 1486, OtherSN 544).  Used only when a host distance is given.
LUMINOSITY_PRIOR = {"TDE": (-19.58, 1.33), "SNIa": (-18.99, 0.53), "SNII": (-17.77, 1.15),
                    "OtherSN": (-18.57, 1.74)}
# With superluminous SNe as their own class (run_sparse_hcv.library(slsn=True)); same measurement, ZTF templates
# with TNS distances (SLSN n=80, OtherSN without SLSNe n=58).
LUMINOSITY_PRIOR_SLSN = dict(LUMINOSITY_PRIOR, SLSN=(-20.96, 0.73), OtherSN=(-17.67, 1.29))


# --------------------------------------------------------------------------- data prep

@dataclass
class FluxData:
    t: np.ndarray
    F: np.ndarray            # AB flux, m=25 -> 1
    sig: np.ndarray          # flux error incl. systematic floor
    band: np.ndarray         # integer filter index 0..nb-1
    lam: np.ndarray          # wavelength (nm) per filter index
    filters: list
    Fbar: np.ndarray         # per-point median flux of its filter
    m_ref: float             # median mag in the best-sampled filter


def to_flux(t, mag, err, filt, lam_of, sys_floor_mag=0.02, model_frac: float = 0.0,
            free_offset: bool = True) -> FluxData:
    """``sys_floor_mag``: scalar or per-point systematic floor (mag), added in quadrature.
    ``model_frac``: template-mismatch error, a fraction of each point's transient flux (its excess over the
    filter's median, or over zero for difference photometry) added in quadrature.  No template reproduces a
    real object exactly (colour, shape and host spread), so without it one bright point can give unlimited
    evidence; with it each point's contribution to ln B is capped near 1 / (2 model_frac**2)."""
    t = np.asarray(t, float); mag = np.asarray(mag, float); err = np.asarray(err, float)
    filt = np.asarray(filt).astype(str)
    filters, band = np.unique(filt, return_inverse=True)
    lam = np.array([lam_of(f) for f in filters])
    F = 10 ** (-0.4 * (mag - 25.0))
    sig = F * LN10_04 * np.hypot(err, sys_floor_mag)
    med = np.array([np.median(F[band == k]) for k in range(len(filters))])
    if model_frac > 0:
        excess = np.clip(F - (med[band] if free_offset else 0.0), 0.0, None)
        sig = np.hypot(sig, model_frac * excess)
    counts = np.bincount(band)
    m_ref = float(25 - 2.5 * np.log10(med[np.argmax(counts)]))
    return FluxData(t, F, sig, band, lam, list(filters), med[band], m_ref)


def _filter_sums(v, band, nb):
    return np.bincount(band, weights=v, minlength=nb)


# --------------------------------------------------------------------------- template library

@dataclass
class TemplateLibrary:
    """Templates per class, tabulated on a 1-day grid of days-from-peak per wavelength."""
    templates: dict                          # class -> list[ZTFTemplate]
    dt_min: float = -160.0
    dt_max: float = 1000.0
    z: float = 0.0                           # source redshift the tables are computed for
    lum_prior: dict | None = None            # class -> (mean, sd) peak M; default LUMINOSITY_PRIOR
    _tables: dict = field(default_factory=dict)
    _zlibs: dict = field(default_factory=dict)

    @property
    def classes(self):
        return list(self.templates)

    def at_z(self, z) -> "TemplateLibrary":
        """The same templates seen from redshift ``z``: observed time = (1+z) x rest time and observed
        wavelength = (1+z) x rest wavelength, so each template's blackbody temperature is applied in the
        source frame (a 2e4 K TDE at z=1 is not mistaken for a 1e4 K one).  ZTF templates are treated as
        rest-frame (their own z ~ 0.05 is neglected).  Cached per z rounded to 0.01."""
        if z is None or not np.isfinite(z) or z <= 0:
            return self
        zk = round(float(z), 2)
        if zk not in self._zlibs:
            self._zlibs[zk] = TemplateLibrary(self.templates, self.dt_min * (1 + zk), self.dt_max * (1 + zk), zk,
                                              self.lum_prior)
        return self._zlibs[zk]

    def table(self, cls: str, lam: float) -> np.ndarray:
        """(n_templates, n_dt) normalised flux s_T(dt, lam); 0 where the template is undefined."""
        key = (cls, round(float(lam), 1))
        if key not in self._tables:
            dt = np.arange(self.dt_min, self.dt_max + 1.0)
            rows = []
            for tp in self.templates[cls]:
                m = tp.evaluate(dt / (1 + self.z), np.full(dt.shape, lam / (1 + self.z)))
                s = 10 ** (-0.4 * (m - tp.peak_mag))       # rest r-band peak -> 1
                rows.append(np.where(np.isfinite(s), s, 0.0))
            self._tables[key] = np.asarray(rows, np.float32)
        return self._tables[key]

    def support_max(self) -> float:
        return float(max(tp.tail_end for ts in self.templates.values() for tp in ts)) * (1 + self.z)


# --------------------------------------------------------------------------- flare evidence

def _log_amp_prior(A, cls, dist_mpc, m_ref, z: float = 0.0, prior: dict | None = None):
    """log p(A) on the grid, normalised over the grid (weights sum to 1).
    With templates at redshift z, A is the observed flux of the rest r-band peak, so
    M_r = m_A - DM + 2.5 log10(1+z) (bandwidth term; the colour K-correction is in the template)."""
    if dist_mpc is None or not np.isfinite(dist_mpc) or dist_mpc <= 0:
        lp = np.zeros_like(A)                              # log-uniform in A
    else:
        mu, sd = (prior or LUMINOSITY_PRIOR)[cls]
        M = 25 - 2.5 * np.log10(A) - (5 * np.log10(dist_mpc * 1e6) - 5) + 2.5 * np.log10(1 + max(z, 0.0))
        lp = -0.5 * ((M - mu) / sd) ** 2
    return lp - logsumexp(lp)


def flare_log_bf(d: FluxData, lib: TemplateLibrary, cls: str, dist_mpc=None,
                 t0_step: float = 2.0, n_amp: int = 48, amp_range_mag=(-6.0, 3.0),
                 chunk: int = 48, free_offset: bool = True):
    """log Bayes factor of class ``cls`` (flare) vs. a constant source, plus the MAP t0/A.

    ``free_offset=True`` (HCV: total = host + transient) marginalises a constant level per filter.
    ``free_offset=False`` fixes it at zero, for difference photometry whose baseline is known."""
    w = 1.0 / d.sig ** 2
    nb = len(d.lam)
    Wb = _filter_sums(w, d.band, nb)
    ybar = _filter_sums(w * d.F, d.band, nb) / Wb
    yc = d.F - ybar[d.band] if free_offset else d.F       # filter-mean-removed data

    lo = d.t.min() - min(lib.support_max(), lib.dt_max)
    hi = d.t.max() - lib.dt_min
    t0 = np.arange(lo, hi + t0_step, t0_step)
    # amplitude grid: peak magnitude from (m_ref + amp_range[0]) to (m_ref + amp_range[1])
    mpk = d.m_ref + np.linspace(amp_range_mag[0], amp_range_mag[1], n_amp)
    A = 10 ** (-0.4 * (mpk - 25.0))
    lpA = _log_amp_prior(A, cls, dist_mpc, d.m_ref, lib.z, lib.lum_prior)

    idx = np.rint(d.t[None, :] - t0[:, None] - lib.dt_min).astype(np.int64)   # (n_t0, N)
    n_dt = int(lib.dt_max - lib.dt_min) + 1
    valid = (idx >= 0) & (idx < n_dt)
    idx = np.clip(idx, 0, n_dt - 1)

    tabs = [lib.table(cls, lam) for lam in d.lam]          # per filter (M, n_dt)
    M = tabs[0].shape[0]
    # ~3e6 elements per (templates x t0 x max(N, n_amp)) array keeps each worker < ~100 MB
    chunk = int(max(1, min(chunk, 3e6 // max(1, len(t0) * max(len(d.t), n_amp)))))
    out = []
    best = (-np.inf, np.nan, np.nan)
    for j0 in range(0, M, chunk):
        sl = slice(j0, min(M, j0 + chunk))
        S = np.zeros((sl.stop - sl.start, len(t0), len(d.t)), np.float32)
        for k in range(nb):
            cols = np.where(d.band == k)[0]
            S[:, :, cols] = tabs[k][sl][:, idx[:, cols]] * valid[None, :, cols]
        ws = S * w.astype(np.float32)
        b = np.einsum("mtn,n->mt", ws, yc, dtype=np.float64)
        sw = np.stack([ws[:, :, d.band == k].sum(-1, dtype=np.float64) for k in range(nb)], -1)
        a = np.einsum("mtn,mtn->mt", ws, S, dtype=np.float64)
        if free_offset:
            a = a - np.sum(sw ** 2 / Wb, -1)
        a = np.maximum(a, 0.0)
        del ws, S
        ll = A[None, None, :] * b[..., None] - 0.5 * A[None, None, :] ** 2 * a[..., None] + lpA
        lA = logsumexp(ll, axis=-1)                         # (m, t)
        out.append(lA)
        i = np.unravel_index(np.argmax(ll), ll.shape)
        if ll[i] > best[0]:
            best = (float(ll[i]), float(t0[i[1]]), float(mpk[i[2]]))
    lA = np.concatenate(out, 0)
    log_bf = float(logsumexp(lA) - np.log(lA.size))         # uniform over templates and t0
    return log_bf, dict(t0_map=best[1], peak_mag_map=best[2])


# --------------------------------------------------------------------------- stochastic (DRW) evidence

def _gls_loglike(F, C, X):
    """log N(F | X c, C) with c integrated out under a flat prior (up to a model-independent constant).
    ``X=None``: no offset (c = 0)."""
    cf = cho_factor(C, lower=True, check_finite=False)
    if X is None:
        return -0.5 * (F @ cho_solve(cf, F, check_finite=False) + 2 * np.log(np.diag(cf[0])).sum())
    CiF = cho_solve(cf, F, check_finite=False)
    CiX = cho_solve(cf, X, check_finite=False)
    XtCiX = X.T @ CiX
    cg = cho_factor(XtCiX, lower=True, check_finite=False)
    proj = CiX.T @ F
    quad = F @ CiF - proj @ cho_solve(cg, proj, check_finite=False)
    logdet = 2 * np.log(np.diag(cf[0])).sum() + 2 * np.log(np.diag(cg[0])).sum()
    return -0.5 * (quad + logdet)


def stochastic_log_bf(d: FluxData, sig_mag=np.geomspace(0.01, 1.5, 9),
                      tau=np.geomspace(0.1, 3000, 9), max_n: int = 600, free_offset: bool = True):
    """log Bayes factor of a damped random walk (AGN, sparsely sampled variable star,
    excess jitter) vs. a constant source.  Log-uniform priors on amplitude and timescale."""
    if len(d.t) > max_n:
        sel = np.sort(np.random.default_rng(0).choice(len(d.t), max_n, replace=False))
        d = FluxData(d.t[sel], d.F[sel], d.sig[sel], d.band[sel], d.lam, d.filters, d.Fbar[sel], d.m_ref)
    nb = len(d.lam)
    X = np.zeros((len(d.t), nb)); X[np.arange(len(d.t)), d.band] = 1.0
    if not free_offset:
        X = None
    N0 = np.diag(d.sig ** 2)
    ll0 = _gls_loglike(d.F, N0, X)
    chroma = (d.lam[d.band] / LAM_REF) ** -0.5
    amp = d.Fbar * LN10_04 * chroma
    dt = np.abs(d.t[:, None] - d.t[None, :])
    ll = []
    for tt in tau:
        R = np.exp(-dt / tt) * np.outer(amp, amp)
        for s in sig_mag:
            try:
                ll.append(_gls_loglike(d.F, N0 + s ** 2 * R, X))
            except np.linalg.LinAlgError:
                ll.append(-np.inf)
    return float(logsumexp(ll) - np.log(len(ll)) - ll0)


# --------------------------------------------------------------------------- one source

def score(t, mag, err, filt, lib: TemplateLibrary, lam_of, dist_mpc=None,
          sys_floor_mag: float = 0.02, prior: dict | None = None, free_offset: bool = True,
          z: float | None = None, model_frac: float = 0.0, **kw) -> dict:
    """Class evidences and posterior probabilities for one light curve.

    Returns log Bayes factors vs. constant (``lnB_<cls>``), posterior ``P_<cls>`` under
    ``prior`` (default: equal over constant, stochastic and each flare class), and
    ``lnB_TDE_vs_rest`` = ln Z_TDE - ln(mean Z over the other classes).
    ``z``: host redshift; templates are then redshifted (time dilation, rest-frame colours).
    Without ``dist_mpc`` the distance is not used, so z alone changes only colours and time scales."""
    lib = lib.at_z(z)
    d = to_flux(t, mag, err, filt, lam_of, sys_floor_mag, model_frac, free_offset)
    res = {"n_points": len(d.t), "n_filters": len(d.lam)}
    lnZ = {"Constant": 0.0, "Stochastic": stochastic_log_bf(d, free_offset=free_offset)}
    for cls in lib.classes:
        lnZ[cls], info = flare_log_bf(d, lib, cls, dist_mpc, free_offset=free_offset, **kw)
        if cls == "TDE":
            res.update({f"TDE_{k}": v for k, v in info.items()})
    prior = prior or {k: 1.0 for k in lnZ}
    keys = list(lnZ)
    lp = np.array([lnZ[k] + np.log(prior[k]) for k in keys])
    post = np.exp(lp - logsumexp(lp))
    for k, p in zip(keys, post):
        res[f"lnB_{k}"] = lnZ[k]
        res[f"P_{k}"] = float(p)
    others = [lnZ[k] for k in keys if k != "TDE"]
    res["lnB_TDE_vs_rest"] = float(lnZ["TDE"] - (logsumexp(others) - np.log(len(others))))
    res["lnB_flare_vs_null"] = float(logsumexp([lnZ[k] for k in lib.classes]) - np.log(len(lib.classes))
                                     - logsumexp([0.0, lnZ["Stochastic"]]) + np.log(2))
    return res


def has_excess(t, mag, err, filt, nsig: float = 3.0, min_dmag: float = 0.1) -> bool:
    """Cheap screen: at least one point brighter than its filter's median by > nsig and > min_dmag.
    Any flare model needs one; sources failing it get lnB_TDE_vs_rest <= 0 anyway."""
    mag = np.asarray(mag, float); err = np.asarray(err, float); filt = np.asarray(filt).astype(str)
    for f in np.unique(filt):
        s = filt == f
        dm = np.median(mag[s]) - mag[s]
        if np.any((dm > min_dmag) & (dm > nsig * np.hypot(err[s], 0.02))):
            return True
    return False
