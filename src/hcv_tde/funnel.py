"""Global TDE funnel: every HCV source gets a verdict and the reason for it.

A light curve alone can't say whether a flare is a TDE, so the funnel also uses where the
source is and what is known about it. Cheap light-curve checks run first on every source;
the external evidence is gathered only for what survives them. The first check that
applies sets the verdict:

    1. fewer than ``min_points`` good observations                 -> cannot judge
    2. no real flare (change < ``min_amplitude_mag`` or <= 5 sigma)  -> ruled out
    3. periodic light curve (Lomb-Scargle power > 0.6)              -> ruled out
    4. not a single flare (several peaks, or no fading after it),
       or changes faster than any TDE (> ``max_rate_mag_per_day``)  -> ruled out
    5. not nuclear: point-like in HST (a star) and not within 3" of a
       catalogued galaxy centre                                     -> ruled out
       extended, but inside a catalogued galaxy's disk away from its
       centre (a cluster or star-forming region in that galaxy)    -> ruled out
       (no HST morphology to tell, or extended only in a crowded field
        where a blend of stars also looks extended                  -> cannot judge)
    6. known AGN (Milliquas, GLADE+ quasar, WISE W1 - W2)           -> ruled out
    7. known SN / nova / variable star (TNS, Asiago, VSX)           -> ruled out
    8. flare fainter than ``max_abs_mag`` at the host's distance     -> ruled out
    9. otherwise: not excluded (luminosity unknown when the host has no distance)

Nuclear (check 5) means either within 3" of a HyperLEDA galaxy centre, or *extended* in
Hubble's own images: an HSC concentration index above the stellar locus, calibrated on
catalogued variable stars. The second route needs no galaxy catalogue, so TDEs in faint,
uncatalogued background galaxies aren't thrown out for want of a catalogue entry.

The flare's brightness is the flux change between the faintest and brightest epochs in a
filter, so the galaxy's own light (which HCV's total magnitudes include) cancels. TDEs peak
at M ~ -18 to -21; novae and other stellar eruptions at about -10 or fainter.

Caveats: requiring fading after the peak drops a TDE caught only while rising; the AGN veto
can remove a TDE in an AGN; "not excluded" means the data can't rule a source out, not that
it is a TDE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lightcurve import LightCurve

NOT_EXCLUDED, CANNOT_JUDGE, RULED_OUT = "not excluded", "cannot judge", "ruled out"


@dataclass
class FunnelConfig:
    min_points: int = 5
    min_amplitude_mag: float = 0.3      # tiny but 'significant' wobbles (HST errors are small) aren't flares
    min_flare_sigma: float = 5.0
    max_ls_power: float = 0.6           # same as cuts.TDECuts.ls_power_max
    min_unimodal_r2: float = 0.75       # single-flare shape, as in the pre-filter
    max_reversals: int = 1
    min_decline_frac: float = 0.5
    max_rate_mag_per_day: float = 0.5   # outlier-robust rate; 125/125 real ZTF TDEs stay below 0.5 (max 0.46)
    rate_min_gap_days: float = 1.0      # rates only between epochs >= this far apart (same-night scatter isn't a rate)
    nucleus_radius_arcsec: float = 3.0
    min_ci: float | None = None         # extended above this; None = calibrate on catalogued stars
    crowd_radius_arcsec: float = 30.0   # 'extended' is trusted only where Hubble sees few other variables:
    max_crowd_neighbours: int = 5       # dense resolved stellar fields make blends look extended
    min_abs_gal_lat: float = 10.0       # ... and not in the Milky Way plane or the Magellanic Clouds
    wise_agn_colour: float = 0.8        # W1 - W2 (Vega), Stern et al. 2012
    max_abs_mag: float = -16.0          # flares fainter than this can't be TDEs
    max_mag_err: float = 0.5


def max_change_rate(lc: LightCurve, min_gap_days: float = 1.0, nsigma: float = 3.0,
                    max_mag_err: float = 0.5) -> float:
    """Fastest significant brightness change (mag/day, either direction) that survives
    removing any one observation.

    Rates are taken between two observations in the same filter at least ``min_gap_days``
    apart, counting only changes above ``nsigma`` times the combined error. A single bad
    point makes every pair it belongs to look like a jump (on real ZTF TDEs, 9% exceed
    0.3 mag/day that way), so the result is the fastest rate left after dropping the one
    point that matters most: only the two points of the fastest pair can, so it is the
    smaller of 'fastest pair without point a' and 'fastest pair without point b'.
    0 when nothing qualifies.
    """
    lc = lc.select(lc.err <= max_mag_err)
    idx = np.arange(len(lc))
    rates, pa, pb = [], [], []
    for f in lc.filters:
        sel = lc.filt == f
        t, m, e, ids = lc.t[sel], lc.mag[sel], lc.err[sel], idx[sel]
        if len(t) < 2:
            continue
        i, j = np.triu_indices(len(t), 1)
        dt = np.abs(t[j] - t[i])
        dm = np.abs(m[j] - m[i])
        ok = (dt >= min_gap_days) & (dm > nsigma * np.hypot(e[i], e[j]))
        rates.append(dm[ok] / dt[ok])
        pa.append(ids[i][ok])
        pb.append(ids[j][ok])
    if not rates or not sum(len(r) for r in rates):
        return 0.0
    r, a, b = np.concatenate(rates), np.concatenate(pa), np.concatenate(pb)
    order = np.argsort(-r)
    r, a, b = r[order], a[order], b[order]

    def fastest_without(p):
        keep = (a != p) & (b != p)
        return float(r[keep][0]) if keep.any() else 0.0

    return min(fastest_without(a[0]), fastest_without(b[0])) if len(r) > 1 else 0.0


def flare_like(df: pd.DataFrame, cfg: FunnelConfig) -> pd.Series:
    """Light-curve checks only (1-4 passed): enough points, a real flare, not periodic, one peak
    then fading, no faster than a TDE can change."""
    ok = ((df["n_good"] >= cfg.min_points)
          & (df["amplitude"] >= cfg.min_amplitude_mag) & (df["amplitude_sig"] > cfg.min_flare_sigma)
          & ~(df["ls_power"] > cfg.max_ls_power)
          & (df["unimodal_r2"] >= cfg.min_unimodal_r2) & (df["reversals"] <= cfg.max_reversals)
          & (df["decline_frac"] >= cfg.min_decline_frac))
    if "max_rate" in df:
        ok &= ~(df["max_rate"] > cfg.max_rate_mag_per_day)
    return ok


def calibrate_ci(ci_stars: pd.Series, ci_all: pd.Series, n_min: int = 20) -> tuple[float, str]:
    """Concentration index above which a source counts as extended.

    Preferred: the 99th percentile of catalogued variable stars (VSX), i.e. at most ~1% of
    real stars would pass as extended. Fallback with too few stars: the stellar locus of all
    sources (median + 3 x robust scatter; stars vastly outnumber nuclei in HCV)."""
    s = ci_stars.dropna()
    if len(s) >= n_min:
        return float(np.percentile(s, 99)), f"99th percentile of {len(s)} catalogued variable stars"
    a = ci_all.dropna()
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * 1.4826
    return med + 3 * mad, f"stellar locus of {len(a)} sources (median + 3 sigma)"


def flare_magnitude(lc: LightCurve, max_mag_err: float = 0.5) -> tuple[float, str]:
    """Apparent magnitude of the flare's flux change (brightest minus faintest epoch), in the
    filter where it is largest. Host light cancels in the difference. (nan, '') if no filter
    has two good points."""
    lc = lc.select(lc.err <= max_mag_err)
    best, best_f = np.nan, ""
    for f in lc.filters:
        m = lc.mag[lc.filt == f]
        if len(m) < 2:
            continue
        flux = 10 ** (-0.4 * m)
        dflux = flux.max() - flux.min()
        if dflux > 0:
            mf = -2.5 * np.log10(dflux)
            if not np.isfinite(best) or mf < best:
                best, best_f = mf, f
    return best, best_f


def abs_mag(m_app, dist_mpc):
    """Absolute magnitude from apparent magnitude and luminosity distance (no extinction or
    K-correction: HCV galaxies are nearby)."""
    return np.asarray(m_app, float) - (5 * np.log10(np.asarray(dist_mpc, float)) + 25)


def verdicts(df: pd.DataFrame, cfg: FunnelConfig, ci_threshold: float = np.inf) -> pd.DataFrame:
    """Apply checks 1-9 to a per-source table. Columns used (missing ones = no information):
    n_good, amplitude, amplitude_sig, ls_power, unimodal_r2, reversals, decline_frac,
    nucleus_offset_arcsec, ci, known_agn, agn_evidence, known_class, flare_abs_mag, dist_mpc.
    Adds ``verdict``, ``reason``, ``check`` (1-9) and ``nuclear_evidence``."""
    out = df.copy()
    n = len(out)
    verdict = np.full(n, "", dtype=object)
    reason = np.full(n, "", dtype=object)
    check = np.zeros(n, int)

    def col(name, default=np.nan):
        return out[name] if name in out else pd.Series(default, index=out.index)

    def apply(mask, k, v, why):
        m = np.asarray(mask, bool) & (check == 0)
        verdict[m], check[m] = v, k
        reason[m] = why(m) if callable(why) else why

    apply(col("n_good", 0) < cfg.min_points, 1, CANNOT_JUDGE, f"fewer than {cfg.min_points} good observations")
    apply(~(col("amplitude", 0).fillna(0) >= cfg.min_amplitude_mag), 2, RULED_OUT,
          f"no real flare (light curve changes by less than {cfg.min_amplitude_mag:g} mag)")
    apply(~(col("amplitude_sig", 0).fillna(0) > cfg.min_flare_sigma), 2, RULED_OUT,
          f"no significant flare (change <= {cfg.min_flare_sigma:g} sigma)")
    apply(col("ls_power", 0).fillna(0) > cfg.max_ls_power, 3, RULED_OUT, "periodic light curve")
    single = ((col("unimodal_r2", 0).fillna(0) >= cfg.min_unimodal_r2)
              & (col("reversals", 99).fillna(99) <= cfg.max_reversals)
              & (col("decline_frac", 0).fillna(0) >= cfg.min_decline_frac))
    apply(~single, 4, RULED_OUT, "not a single flare (several peaks, or no fading after the peak)")
    rate = col("max_rate")
    apply(rate > cfg.max_rate_mag_per_day, 4, RULED_OUT,
          lambda m: [f"changes too fast for a TDE ({r:.2f} mag/day; real TDEs stay below 0.5)" for r in rate.to_numpy()[m]])

    near = col("nucleus_offset_arcsec") <= cfg.nucleus_radius_arcsec
    ci = col("ci")
    extended = ci >= ci_threshold
    evidence = np.where(near, "within " + col("nucleus_offset_arcsec").round(1).astype(str) + "\" of a catalogued galaxy centre",
                        np.where(extended, "extended in HST (CI " + ci.round(2).astype(str) + ")", ""))
    out["nuclear_evidence"] = evidence
    apply(~near & ci.isna(), 5, CANNOT_JUDGE, "no HST morphology to tell a star from a galaxy nucleus")
    apply(~near & ~extended, 5, RULED_OUT,
          "point-like in HST (a star) and not at a catalogued galaxy centre")
    in_disk = col("disk_offset_arcsec").notna()
    apply(~near & in_disk, 5, RULED_OUT,
          lambda m: [f"off-nucleus inside {n} ({o:.0f}\" from its centre): a cluster or star-forming region there"
                     for n, o in zip(col("disk_name", "").to_numpy()[m], col("disk_offset_arcsec").to_numpy()[m])])
    crowded = col("crowded", False).fillna(False).astype(bool)
    apply(~near & crowded, 5, CANNOT_JUDGE,
          lambda m: "crowded field (" + col("crowd_reason", "").astype(str).to_numpy()[m]
                    + "): a blend of stars also looks extended")
    apply(col("known_agn", False).fillna(False).astype(bool), 6, RULED_OUT,
          lambda m: "known AGN (" + col("agn_evidence", "").astype(str).to_numpy()[m] + ")")
    known = col("known_class", None)
    apply(known.notna() & (known.astype(str) != ""), 7, RULED_OUT,
          lambda m: "known " + known.astype(str).to_numpy()[m])
    mabs = col("flare_abs_mag")
    apply(mabs > cfg.max_abs_mag, 8, RULED_OUT,
          lambda m: [f"flare too faint for a TDE (M = {v:.1f}, TDEs reach -18 to -21)" for v in mabs.to_numpy()[m]])
    no_dist = ~np.isfinite(col("dist_mpc").to_numpy(float))
    apply(no_dist, 9, NOT_EXCLUDED, "not excluded; luminosity unknown (no host distance)")
    apply(np.ones(n, bool), 9, NOT_EXCLUDED, "not excluded")
    out["verdict"], out["reason"], out["check"] = verdict, reason, check
    return out
