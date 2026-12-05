"""Single-epoch and multi-epoch search for point sources in galaxy cores (professor's goal 3, pilot).

For each target galaxy and each HST instrument/filter ("group") with Hubble Legacy Archive (HLA)
images, the script:

  1. fetches per-visit HLA cutouts (fitscut) centred on the galaxy (~12.5"; reuses cutouts that
     already exist in data/candidate_review/<match_id>/ or the meeting folder),
  2. builds an empirical PSF for the group from isolated, unsaturated stars in larger (60")
     cutouts of up to three visits of the same group (own numpy implementation of an ePSF stack:
     stellar-locus selection, sub-pixel registration, iterative clipped median).
     Fallbacks (declared in the output column psf_type):
        'epsf'          >= 5 stars
        'moffat_fit'    1-4 stars: Moffat (FWHM, beta) fitted to them
        'epsf_pooled'   0 stars: the ePSF of the same instrument/filter from another target
        'moffat_nominal' nothing else: Moffat with a nominal FWHM for the instrument
  3. fits  data = Sersic (x) PSF  +  point source (PSF, free position within 0.3" of the galaxy
     centre)  +  sky   by weighted least squares, and
  4. does so jointly over the visits of a group: the Sersic profile (centre, I_e, r_e, n, q, PA)
     and the point-source offset are SHARED; per visit there is a free registration shift, a free
     sky level and a free point-source flux. Each visit is also fitted on its own (single-epoch).

Outputs (data/nuclear_fit/):
  targets.csv     the target list (validation AGN, nearby nuclear hosts, controls, survivors)
  fits.parquet    one row per target x group x visit (joint fit and single-visit fit values)
  groups.parquet  one row per target x group (joint fit: shared Sersic, point S/N, variability chi2)
  summary.csv     one row per target: point-source significance, variability, verdict
  psf/            PSF stamps (.npz) per target x group;  cutouts/  new HLA cutouts;  cache/

Run inside the persistent kernel (subprocesses cannot spawn worker pipes in this sandbox):
    import sys; sys.argv = ["nuclear_fit.py"]; exec(open("scripts/nuclear_fit.py").read())
or  from nuclear_fit import main; main(["--stage", "all"])
Every stage caches per target/group, so a rerun resumes.

Noise model per pixel: sigma^2 = sigma_bg^2 + max(signal, 0) / t_exp (HLA images are e-/s; t_exp
from the HSC ExposureTime). Drizzled pixels are correlated; the PSF-flux error is multiplied by a
factor kappa measured from PSF-weighted fluxes at blank-sky positions of the large cutouts, and by
sqrt(max(chi2_red, 1)). A systematic per-visit floor (fraction of the central model flux) for the
variability test is calibrated on the control galaxies (see summarise()).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy import optimize, sparse, stats
from scipy.special import gamma as gamma_fn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nuclear_fit")

HLA_CUTOUT = "https://hla.stsci.edu/cgi-bin/fitscut.cgi?red={name}&RA={ra}&Dec={dec}&Size={size}&format=fits"
SIMBAD_TAP = "https://simbad.harvard.edu/simbad/sim-tap"
MEETING_A370 = Path("meeting_2026-10-28/2_HCV_photocentre_check/Abell370_AGN_100412836")

CUT_ARCSEC = 12.5          # per-visit cutout side
PSF_CUT_ARCSEC = 60.0      # larger cutout used to find PSF stars
MAX_VISITS = 30            # per group
CACHE_VERSION = "v5"       # bump instead of deleting cached fits
MAX_GROUPS = 2             # per target (+ the flare filter of a survivor)
PSF_VISITS = 3             # visits per group searched for PSF stars
PT_BOX_ARCSEC = 0.3        # point source must lie within this offset from the galaxy centre
R_CENTRAL = 0.5            # "central light" aperture radius (arcsec)
R_PROTECT = 0.4            # never mask residuals inside this radius (arcsec)
NOMINAL_FWHM = {"acs_wfc": 0.11, "acs_hrc": 0.06, "wfc3_uvis": 0.085, "wfc3_ir": 0.24, "wfpc2": 0.17}  # HLA drizzled
SCALE_GUESS = {"acs_wfc": 0.05, "acs_hrc": 0.025, "wfc3_uvis": 0.04, "wfc3_ir": 0.09, "wfpc2": 0.10}


# ----------------------------------------------------------------------------------------------
# targets
# ----------------------------------------------------------------------------------------------
def _simbad_name(h: str) -> str:
    m = re.match(r"^(NGC|UGCA|UGC|PGC|IC)(\d+)$", h)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    if h.startswith("ESO"):
        return "ESO " + h[3:]
    if h.startswith("MCG"):
        a = [x for x in h[3:].split("-") if x]
        return f"MCG-{int(a[0]):02d}-{int(a[1]):02d}-{int(a[2]):03d}"
    return h


def build_targets(data: Path, out: Path) -> pd.DataFrame:
    f = out / "targets.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"match_ids": str})
    rows = []
    # (1) nearby galaxies hosting the 36 'nuclear' HCV sources: fit the galaxy centre (SIMBAD)
    ns = pd.read_csv(data / "classify/hcv_nuclear_sources.csv")
    import pyvo
    names = {h: _simbad_name(h) for h in ns.host_name.unique()}
    q = ("SELECT i.id, b.main_id, b.ra, b.dec, b.otype FROM ident AS i JOIN basic AS b ON b.oid=i.oidref "
         "WHERE i.id IN (%s)" % ",".join("'%s'" % n for n in names.values()))
    sb = pyvo.dal.TAPService(SIMBAD_TAP).search(q).to_table().to_pandas()
    sb["id"] = sb["id"].str.replace(r"\s+", " ", regex=True).str.replace("LEDA", "PGC")
    sb = sb.set_index("id")
    for h, g in ns.groupby("host_name"):
        s = sb.loc[re.sub(r"\s+", " ", names[h])]
        dist = g.host_dist_mpc.iloc[0]
        otype = str(s.otype).strip()
        if np.isfinite(dist) and dist < 2.0:
            kind, expect = "nearby_dwarf", "resolved Local Group dwarf: no smooth profile expected"
        elif otype in ("AGN", "Sy1", "Sy2", "LIN", "SyG", "QSO", "AG?"):
            kind, expect = "nearby_agn", f"SIMBAD otype {otype}"
        else:
            kind, expect = "nearby_control", f"SIMBAD otype {otype}, no AGN flag"
        rows.append(dict(target=h, kind=kind, label=str(s.main_id).strip(), ra=float(s.ra), dec=float(s.dec),
                         match_ids=" ".join(map(str, g.match_id)), expect=expect, dist_mpc=dist, z=np.nan))
    # (2) deep-field AGN with a resolved host (Abell 370 AGN from the meeting + 4 more Milliquas/SIMBAD AGN)
    cl = pd.read_parquet(data / "classify/hcv_classes.parquet")
    ho = pd.read_parquet(data / "classify/hcv_hosts.parquet")[["match_id", "ned_z"]]
    cl = cl.merge(ho, on="match_id", how="left").set_index("match_id")
    for mid, lab in [(100412836, "Abell 370 AGN (meeting 2026-10-28)"), (50440472, "GOODS-S AGN"),
                     (72278579, "GOODS-N Sy1"), (48661867, "MACS1149 AGN"), (66521697, "GOODS-S AGN")]:
        r = cl.loc[mid]
        rows.append(dict(target=f"HCV{mid}", kind="deep_agn", label=lab, ra=r.ra, dec=r.dec, match_ids=str(mid),
                         expect=f"known AGN ({r.agn_evidence or ''} {r.simbad_type or ''})".strip(),
                         dist_mpc=np.nan, z=r.ned_z))
    # (3) deep-field controls: HCV 'galaxy' class, no flare, no QSO/AGN flag, NED z, lowest amplitude
    for mid in [23288998, 52455928, 57487628, 907438, 36117588, 100797955, 72611033, 84546446]:
        r = cl.loc[mid]
        rows.append(dict(target=f"HCV{mid}", kind="deep_control", label=f"{r.target} galaxy", ra=r.ra, dec=r.dec,
                         match_ids=str(mid), expect=f"no known AGN (SIMBAD {r.simbad_type})", dist_mpc=np.nan,
                         z=r.ned_z))
    # (4) the 14 sparse-funnel survivors
    sv = pd.read_csv(data / "sparse/sparse_funnel_survivors.csv")
    for r in sv.itertuples():
        rows.append(dict(target=f"HCV{r.match_id}", kind="survivor", label=str(r.nucleus_source), ra=r.ra,
                         dec=r.dec, match_ids=str(r.match_id), expect="sparse-flare survivor", dist_mpc=np.nan,
                         z=r.ned_z))
    t = pd.DataFrame(rows)
    t.to_csv(f, index=False)
    return t


# ----------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------
def inst_key(image_name: str) -> str:
    n = image_name.lower()
    for k in ("acs_wfc", "acs_hrc", "wfc3_uvis", "wfc3_ir", "wfpc2"):
        if k in n:
            return k
    return "other"


def hsc_images(mid: int, cache: Path) -> pd.DataFrame:
    f = cache / f"hsc_{mid}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from astroquery.mast import Catalogs
    d = Catalogs.query_hsc_matchid(int(mid), version=3).to_pandas()
    d = d[["ImageName", "Instrument", "Detector", "Filter", "StartMJD", "ExposureTime", "MagAper2"]]
    d.to_parquet(f)
    time.sleep(0.3)
    return d


def flare_filter(data: Path, mid: int) -> str | None:
    lc = pd.read_parquet(data / "hcv_lightcurves.parquet", filters=[("match_id", "==", int(mid))])
    if lc.empty:
        return None
    a = lc.groupby("filter")["mag"].agg(lambda m: np.median(m) - m.min())
    return a.idxmax().split("_")[-1]


def choose_groups(imgs: pd.DataFrame, flare_band: str | None) -> dict:
    imgs = imgs.copy()
    imgs["group"] = imgs.ImageName.map(inst_key) + "_" + imgs.Filter.str.lower()
    imgs = imgs[~imgs.ImageName.map(inst_key).isin(["other"])]
    imgs = imgs.sort_values("StartMJD").drop_duplicates("ImageName")
    cnt = imgs.groupby("group").agg(n=("ImageName", "size"), t=("ExposureTime", "sum"))
    cnt = cnt.sort_values(["n", "t"], ascending=False)
    keep = list(cnt.index[:MAX_GROUPS])
    if flare_band is not None:
        fl = [g for g in cnt.index if g.endswith("_" + flare_band.lower())]
        if fl and fl[0] not in keep:
            keep.append(fl[0])
    out = {}
    for g in keep:
        v = imgs[imgs.group == g]
        if len(v) > MAX_VISITS:                    # evenly spaced in time, always keep extremes in mag
            idx = set(np.linspace(0, len(v) - 1, MAX_VISITS - 2).round().astype(int))
            idx |= {int(np.argmin(v.MagAper2.fillna(99).values)), int(np.argmax(v.MagAper2.fillna(-99).values))}
            v = v.iloc[sorted(idx)]
        out[g] = v.reset_index(drop=True)
    return out


def fetch(name: str, ra: float, dec: float, size: int, path: Path | None):
    if path is not None and path.exists():
        return path
    url = HLA_CUTOUT.format(name=name, ra=ra, dec=dec, size=size)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                if r.status != 200 or "fits" not in r.headers.get("Content-Type", ""):
                    return None
                b = r.read()
            break
        except Exception as e:                    # transient HLA errors: retry, then give up on the image
            log.warning("cutout %s failed (%s), attempt %d", name, e, attempt + 1)
            time.sleep(3)
    else:
        return None
    if path is None:
        return fits.open(io.BytesIO(b))
    path.write_bytes(b)
    time.sleep(0.3)
    return path


def visit_cutout(t, img_name: str, out: Path, data: Path) -> Path | None:
    for mid in str(t.match_ids).split():
        for d in (data / "candidate_review" / mid,):
            f = d / f"{img_name}.fits"
            if f.exists() and t.kind in ("survivor",):
                return f
    if t.target == "HCV100412836":
        f = MEETING_A370 / f"{img_name}.fits"
        if f.exists():
            return f
    size = int(round(CUT_ARCSEC / SCALE_GUESS.get(inst_key(img_name), 0.05)))
    d = out / "cutouts" / t.target
    d.mkdir(parents=True, exist_ok=True)
    return fetch(img_name, t.ra, t.dec, size, d / f"{img_name}.fits")


# ----------------------------------------------------------------------------------------------
# noise helpers
# ----------------------------------------------------------------------------------------------
def robust_sigma(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    m = np.median(v)
    s = 1.4826 * np.median(np.abs(v - m))
    for _ in range(3):
        w = v[np.abs(v - m) < 4 * s]
        m, s = np.median(w), 1.4826 * np.median(np.abs(w - np.median(w)))
    return float(m), float(s)


def highpass(img: np.ndarray, size: int) -> np.ndarray:
    small = img[::4, ::4]
    bg = ndi.median_filter(np.nan_to_num(small), size=max(3, size // 4))
    bg = ndi.zoom(bg, 4, order=1)[: img.shape[0], : img.shape[1]]
    pad = np.zeros_like(img)
    pad[: bg.shape[0], : bg.shape[1]] = bg
    return img - pad


# ----------------------------------------------------------------------------------------------
# empirical PSF
# ----------------------------------------------------------------------------------------------
def psf_half(scale: float) -> int:
    return max(10, int(np.ceil(1.0 / scale)))


def find_stars(img: np.ndarray, scale: float, fwhm_nominal: float):
    """Isolated unsaturated stars: peaks whose concentration (flux r<1.5px / r<4px, and r<4 / r<8)
    sits on the stellar locus (the most concentrated population that is not cosmic rays / hot
    pixels). A physical prior removes compact galaxies: the peak-pixel fraction of the r<8px flux
    must be 0.6-1.6x that of a Moffat (beta 2.5) with the instrument's nominal FWHM.
    Returns list of (x, y) integer peaks, the high-passed image and its sigma."""
    mof = moffat_image(psf_half(scale), fwhm_nominal / scale, 2.5)
    hh = (mof.shape[0] - 1) // 2
    my, mx = np.mgrid[-hh:hh + 1, -hh:hh + 1]
    pk_nom = mof.max() / mof[np.hypot(mx, my) <= 8].sum()
    H = psf_half(scale)
    bad = ~np.isfinite(img) | (img == 0)
    im = np.where(bad, 0.0, img)
    hp = highpass(im, int(round(3.0 / scale)))
    _, s = robust_sigma(hp[~bad])
    sm = ndi.gaussian_filter(hp, 1.0)
    pk = (sm == ndi.maximum_filter(sm, size=7)) & (sm > 5 * s / 2.0) & ~ndi.binary_dilation(bad, iterations=H + 3)
    ys, xs = np.nonzero(pk)
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    r = np.hypot(xx, yy)
    rows = []
    for y, x in zip(ys, xs):
        if y < H + 3 or x < H + 3 or y > img.shape[0] - H - 4 or x > img.shape[1] - H - 4:
            continue
        st = hp[y - H:y + H + 1, x - H:x + H + 1]
        bkg = np.median(st[r > H - 2])
        st = st - bkg
        f1, f4, f8 = st[r <= 1.5].sum(), st[r <= 4].sum(), st[r <= 8].sum()
        if f8 <= 0 or f4 <= 0:
            continue
        snr = f8 / (s * np.sqrt((r <= 8).sum()))
        rows.append((x, y, f1 / f4, f4 / f8, snr, f8, st.max() / f8 / pk_nom))
    if not rows:
        return [], hp, s
    c = pd.DataFrame(rows, columns=["x", "y", "c14", "c48", "snr", "flux", "pkrel"])
    # isolation: no other peak brighter than 5% of the star's peak flux within ~1.2 arcsec
    iso = []
    allp = np.c_[xs, ys]
    allf = sm[ys, xs]
    for rr in c.itertuples():
        d = np.hypot(allp[:, 0] - rr.x, allp[:, 1] - rr.y)
        near = (d > 1.5) & (d < 1.2 / scale + 3) & (allf > 0.05 * sm[rr.y, rr.x])
        iso.append(not near.any())
    c = c[np.array(iso) & (c.snr > 30) & (c.c14 < 0.92) & (c.pkrel > 0.6) & (c.pkrel < 1.6)]
    if len(c) == 0:
        return [], hp, s
    # stellar locus: densest c14 value among the most concentrated half
    top = c[c.c14 >= c.c14.median()] if len(c) > 4 else c
    grid = np.linspace(top.c14.min() - 0.02, top.c14.max() + 0.02, 200)
    dens = np.exp(-0.5 * ((grid[:, None] - top.c14.values[None]) / 0.02) ** 2).sum(1)
    loc = grid[np.argmax(dens)]
    st = c[(np.abs(c.c14 - loc) < 0.05)]
    if len(st):
        l48 = st.c48.median()
        st = st[np.abs(st.c48 - l48) < 0.05]
    return list(zip(st.x.astype(int), st.y.astype(int))), hp, s


def _centroid(st: np.ndarray, H: int) -> tuple[float, float]:
    c = st[H - 2:H + 3, H - 2:H + 3].clip(0)
    yy, xx = np.mgrid[-2:3, -2:3]
    if c.sum() <= 0:
        return 0.0, 0.0
    return float((c * xx).sum() / c.sum()), float((c * yy).sum() / c.sum())


def stack_epsf(stamps: list[np.ndarray], H: int) -> np.ndarray:
    """Register star stamps to a common sub-pixel centre (cubic spline shifts), normalise, and take
    the clipped median; repeat with centres refined by cross-correlation with the current PSF."""
    shifts = [_centroid(s, H + 2) for s in stamps]
    psf = None
    for it in range(3):
        reg = []
        for s, (dx, dy) in zip(stamps, shifts):
            z = ndi.shift(s, (-dy, -dx), order=3, mode="nearest")
            z = z[2:-2, 2:-2]
            reg.append(z / z.sum())
        reg = np.array(reg)
        med = np.median(reg, 0)
        mad = 1.4826 * np.median(np.abs(reg - med), 0) + 1e-12
        reg = np.where(np.abs(reg - med) < 3 * mad, reg, np.nan)
        psf = np.nanmean(reg, 0)
        psf = psf / psf.sum()
        if it < 2:                                 # refine centres
            new = []
            for s, (dx, dy) in zip(stamps, shifts):
                def cost(p):
                    z = ndi.shift(s, (-p[1], -p[0]), order=3, mode="nearest")[2:-2, 2:-2]
                    a = (z * psf).sum() / (psf ** 2).sum()
                    return ((z - a * psf) ** 2).sum()
                new.append(tuple(optimize.minimize(cost, [dx, dy], method="Nelder-Mead",
                                                   options=dict(xatol=1e-3, fatol=1e-12)).x))
            shifts = new
    # recentre the final PSF on its centroid and clean the far wings
    cx, cy = _centroid(psf, (psf.shape[0] - 1) // 2)
    psf = ndi.shift(psf, (-cy, -cx), order=3, mode="constant")
    h = (psf.shape[0] - 1) // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    r = np.hypot(xx, yy)
    psf = psf - np.median(psf[r > h - 1])
    psf[r > h] = 0
    psf = np.clip(psf, -0.002 * psf.max(), None)
    return psf / psf.sum()


def moffat_image(h: int, fwhm_pix: float, beta: float, os: int = 5) -> np.ndarray:
    alpha = fwhm_pix / (2 * np.sqrt(2 ** (1 / beta) - 1))
    n = 2 * h + 1
    g = (np.arange(n * os) + 0.5) / os - 0.5 - h
    xx, yy = np.meshgrid(g, g)
    m = (1 + (xx ** 2 + yy ** 2) / alpha ** 2) ** (-beta)
    m = m.reshape(n, os, n, os).mean((1, 3))
    return m / m.sum()


def fit_moffat(stamps: list[np.ndarray], h: int):
    def resid(p):
        fw, be = p
        out = []
        for s in stamps:
            dx, dy = _centroid(s, h + 2)
            z = ndi.shift(s, (-dy, -dx), order=3, mode="nearest")[2:-2, 2:-2]
            m = moffat_image(h, fw, be, os=3)
            a = (z * m).sum() / (m ** 2).sum()
            out.append(((z - a * m) / (np.abs(z).max() + 1e-12)).ravel())
        return np.concatenate(out)
    r = optimize.least_squares(resid, [2.2, 2.5], bounds=([0.8, 1.2], [8, 8]))
    return moffat_image(h, *r.x), r.x


def kappa_blank(hp: np.ndarray, psf: np.ndarray, s: float, rng) -> float:
    """Correlated-noise factor: std of PSF-weighted fluxes at blank-sky positions / the value
    expected for independent pixels with the same per-pixel sigma."""
    h = (psf.shape[0] - 1) // 2
    srcmask = ndi.binary_dilation(ndi.gaussian_filter(hp, 1.5) > 2 * s / 2.5, iterations=4) | (hp == 0)
    ny, nx = hp.shape
    fl = []
    for _ in range(4000):
        x, y = rng.integers(h, nx - h - 1), rng.integers(h, ny - h - 1)
        if srcmask[y - h:y + h + 1, x - h:x + h + 1].any():
            continue
        st = hp[y - h:y + h + 1, x - h:x + h + 1]
        fl.append((st * psf).sum() / (psf ** 2).sum())
        if len(fl) >= 400:
            break
    if len(fl) < 50:
        return np.nan
    _, sf = robust_sigma(np.array(fl))
    _, sp = robust_sigma(hp[~srcmask & (hp != 0)])
    return float(sf / (sp / np.sqrt((psf ** 2).sum())))


def build_psf(t, group: str, visits: pd.DataFrame, out: Path) -> dict:
    f = out / "psf" / f"{t.target}__{group}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files}
    f.parent.mkdir(parents=True, exist_ok=True)
    ik = inst_key(visits.ImageName.iloc[0])
    scale = SCALE_GUESS[ik]
    H = psf_half(scale)
    stamps, kappas, used = [], [], []
    rng = np.random.default_rng(0)
    for v in visits.sort_values("ExposureTime", ascending=False).head(PSF_VISITS).itertuples():
        hdul = fetch(v.ImageName, t.ra, t.dec, int(round(PSF_CUT_ARCSEC * (1.5 if ik == 'wfc3_ir' else 1) / scale)), None)
        if hdul is None:
            continue
        img = hdul[0].data.astype(float)
        scale = abs(hdul[0].header["CD1_1"]) * 3600
        stars, hp, s = find_stars(img, scale, NOMINAL_FWHM[ik])
        for x, y in stars:
            stamps.append(hp[y - H - 2:y + H + 3, x - H - 2:x + H + 3].copy())
        used.append(v.ImageName)
        if stars:
            tmp = stack_epsf([hp[y - H - 2:y + H + 3, x - H - 2:x + H + 3] for x, y in stars], H)
        else:
            tmp = moffat_image(H, NOMINAL_FWHM[ik] / scale, 2.5)
        kappas.append(kappa_blank(hp, tmp, s, rng))
    n = len(stamps)
    if n >= 5:
        psf, ptype, par = stack_epsf(stamps, H), "epsf", []
    elif n >= 1:
        psf, par = fit_moffat(stamps, H)
        ptype = "moffat_fit"
    else:
        psf, ptype, par = moffat_image(H, NOMINAL_FWHM[ik] / scale, 2.5), "moffat_nominal", []
    k = np.nanmedian(kappas) if np.isfinite(kappas).any() else np.nan
    res = dict(psf=psf, psf_type=ptype, n_stars=n, kappa=k, scale=scale, images=json.dumps(used),
               moffat_par=json.dumps(list(map(float, par))))
    np.savez(f, **res)
    return res


def pooled_fallback(group: str, psfd: dict, out: Path) -> dict:
    """No stars in this target's images: borrow the ePSF with the most stars of the same
    instrument/filter from another target; kappa likewise from the median of that group."""
    others = []
    for f in (out / "psf").glob(f"*__{group}.npz"):
        z = np.load(f, allow_pickle=True)
        others.append((str(z["psf_type"]), int(z["n_stars"]), float(z["kappa"]), f))
    psfd = dict(psfd)
    if not np.isfinite(psfd["kappa"]):
        ks = [k for _, _, k, _ in others if np.isfinite(k)]
        psfd["kappa"] = float(np.median(ks)) if ks else np.nan
    if psfd["psf_type"] == "moffat_nominal":
        ep = sorted([o for o in others if o[0] == "epsf"], key=lambda o: -o[1])
        if ep:
            z = np.load(ep[0][3], allow_pickle=True)
            if abs(float(z["scale"]) - psfd["scale"]) < 1e-3:
                psfd.update(psf=z["psf"], psf_type="epsf_pooled", n_stars=int(z["n_stars"]),
                            images=f"pooled from {ep[0][3].stem}")
    return psfd


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def b_n(n):
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n ** 2)


class Renderer:
    """Sersic profile sampled on an os-times finer grid, convolved with the ePSF interpolated
    onto that grid, then sampled at native pixel centres (the ePSF already contains the pixel
    response, so sampling — not averaging — is the right operation)."""

    def __init__(self, N: int, psf: np.ndarray, os: int):
        self.N, self.os = N, os
        h = (psf.shape[0] - 1) // 2
        k = np.arange((2 * h + 1) * os)
        u = (k - os // 2) / os - h                          # native coords of fine PSF samples
        uu, vv = np.meshgrid(u, u)
        pf = ndi.map_coordinates(psf, [vv + h, uu + h], order=3, mode="constant")
        # make it odd-sized and centred
        pf = pf[: pf.shape[0] - (1 - pf.shape[0] % 2), : pf.shape[1] - (1 - pf.shape[1] % 2)]
        self.pf = pf / pf.sum()
        g = (np.arange(N * os) - os // 2) / os             # native coords of fine image samples
        self.gx, self.gy = np.meshgrid(g, g)
        from scipy.signal import fftconvolve
        self._conv = fftconvolve
        self.psf = psf
        self.h = h

    def sersic(self, xc, yc, lnI, lnre, n, q, pa):
        re = np.exp(lnre)
        dx, dy = self.gx - xc, self.gy - yc
        c, s = np.cos(pa), np.sin(pa)
        xr, yr = dx * c + dy * s, -dx * s + dy * c
        r = np.sqrt(xr ** 2 + (yr / q) ** 2)
        img = np.exp(lnI - b_n(n) * ((r / re) ** (1 / n) - 1))
        conv = self._conv(img, self.pf, mode="same")
        o = self.os // 2
        return conv[o::self.os, o::self.os]

    def point(self, x, y):
        out = np.zeros((self.N, self.N))
        ix, iy = int(round(x)), int(round(y))
        st = ndi.shift(self.psf, (y - iy, x - ix), order=3, mode="constant")
        h = self.h
        y0, y1, x0, x1 = iy - h, iy + h + 1, ix - h, ix + h + 1
        sy0, sx0 = max(0, -y0), max(0, -x0)
        y0c, x0c, y1c, x1c = max(y0, 0), max(x0, 0), min(y1, self.N), min(x1, self.N)
        out[y0c:y1c, x0c:x1c] = st[sy0:sy0 + y1c - y0c, sx0:sx0 + x1c - x0c]
        return out


def fshift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if dx == 0 and dy == 0:
        return img
    return np.fft.irfft2(ndi.fourier_shift(np.fft.rfft2(img), (dy, dx), n=img.shape[1]), s=img.shape)


def sersic_total(lnI, lnre, n, q):
    b = b_n(n)
    return 2 * np.pi * n * q * np.exp(2 * lnre) * np.exp(lnI) * np.exp(b) * b ** (-2 * n) * gamma_fn(2 * n)


class JointFit:
    """Shared theta = [xc, yc, lnI, lnre, n, q, pa, dxp, dyp]; per visit v>0 a shift (dx_v, dy_v);
    per visit linear (point flux F_v, sky s_v) solved exactly inside the residual."""

    def __init__(self, R: Renderer, data, sig, mask, ptbox):
        self.R, self.d, self.w, self.m = R, data, [1 / s for s in sig], mask
        self.V = len(data)
        self.ptbox = ptbox
        self.idx = [np.nonzero(mm.ravel())[0] for mm in mask]

    def split(self, p):
        th = p[:9]
        sh = np.zeros((self.V, 2))
        if self.V > 1:
            sh[1:] = p[9:].reshape(self.V - 1, 2)
        return th, sh

    def components(self, p):
        th, sh = self.split(p)
        G0 = self.R.sersic(*th[:7])
        out = []
        for v in range(self.V):
            G = fshift(G0, sh[v, 0], sh[v, 1])
            P = self.R.point(th[0] + sh[v, 0] + th[7], th[1] + sh[v, 1] + th[8])
            out.append((G, P))
        return out

    def linear(self, G, P, v):
        i = self.idx[v]
        w = self.w[v].ravel()[i]
        y = (self.d[v].ravel()[i] - G.ravel()[i]) * w
        A = np.c_[P.ravel()[i] * w, w]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coef, y - A @ coef

    def resid(self, p):
        out = []
        for v, (G, P) in enumerate(self.components(p)):
            out.append(self.linear(G, P, v)[1])
        return np.concatenate(out)

    def sparsity(self, npar):
        nrow = [len(i) for i in self.idx]
        S = sparse.lil_matrix((sum(nrow), npar), dtype=int)
        S[:, :9] = 1
        o = np.cumsum([0] + nrow)
        for v in range(1, self.V):
            S[o[v]:o[v + 1], 9 + 2 * (v - 1):9 + 2 * v] = 1
        return S

    def fit(self, p0, lo, hi, max_nfev=200):
        kw = dict(bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev, method="trf")
        if self.V > 1:
            kw.update(jac_sparsity=self.sparsity(len(p0)), tr_solver="lsmr")
        return optimize.least_squares(self.resid, p0, **kw)

    def covariance(self, p):
        """Covariance of (nonlinear p, F_v, s_v) from J^T J, assembled visit by visit (J is block
        sparse: shared columns + the visit's own shift and linear columns)."""
        comps = self.components(p)
        lin = [self.linear(G, P, v)[0] for v, (G, P) in enumerate(comps)]
        th, sh = self.split(p)
        npar = len(p)
        ntot = npar + 2 * self.V

        def vm(v, G, P):
            i = self.idx[v]
            return ((G + lin[v][0] * P + lin[v][1]).ravel()[i]) * self.w[v].ravel()[i]
        base = [vm(v, G, P) for v, (G, P) in enumerate(comps)]
        step = 1e-3
        D = []                                     # shared columns, per visit
        for j in range(9):
            pp = p.copy()
            pp[j] += step
            cj = self.components(pp)
            D.append([(vm(v, *cj[v]) - base[v]) / step for v in range(self.V)])
        G0 = self.R.sersic(*th[:7])
        JTJ = np.zeros((ntot, ntot))
        for v in range(self.V):
            i = self.idx[v]
            w = self.w[v].ravel()[i]
            cols = [D[j][v] for j in range(9)]
            idx = list(range(9))
            if v > 0:
                for k in range(2):
                    d = sh[v].copy()
                    d[k] += step
                    G = fshift(G0, d[0], d[1])
                    P = self.R.point(th[0] + d[0] + th[7], th[1] + d[1] + th[8])
                    cols.append((vm(v, G, P) - base[v]) / step)
                    idx.append(9 + 2 * (v - 1) + k)
            G, P = comps[v]
            cols += [P.ravel()[i] * w, w]
            idx += [npar + 2 * v, npar + 2 * v + 1]
            Jv = np.array(cols)
            JTJ[np.ix_(idx, idx)] += Jv @ Jv.T
        try:
            C = np.linalg.inv(JTJ)
        except np.linalg.LinAlgError:
            C = np.linalg.pinv(JTJ)
        return C, lin, comps


# ----------------------------------------------------------------------------------------------
# per target x group
# ----------------------------------------------------------------------------------------------
def load_visits(t, visits: pd.DataFrame, out: Path, data: Path):
    rows = []
    for v in visits.itertuples():
        f = visit_cutout(t, v.ImageName, out, data)
        if f is None:
            continue
        h = fits.open(f)[0]
        img = h.data.astype(float)
        # HLA fitscut centres the cutout on the requested RA/Dec correctly, but the header WCS it
        # writes can be off by up to ~2" (verified on M87's nucleus and the deep-field survivors), so
        # the target is placed at the cutout centre and the header-WCS offset is kept as a diagnostic.
        w = WCS(h.header)
        xw, yw = w.world_to_pixel(SkyCoord(t.ra, t.dec, unit="deg"))
        sc = abs(h.header["CD1_1"]) * 3600
        x0, y0 = img.shape[1] // 2, img.shape[0] // 2
        rows.append(dict(name=v.ImageName, mjd=v.StartMJD, texp=v.ExposureTime, img=img, x0=float(x0), y0=float(y0),
                         scale=sc, hcv_mag=v.MagAper2, wcs_off=float(np.hypot(xw - x0, yw - y0) * sc)))
    return rows


def window_radius(img, x0, y0, scale, sig):
    """Fit-window radius from the size of the galaxy's isophote (2 sigma) in the reference image."""
    sm = ndi.gaussian_filter(np.nan_to_num(img), 1.5)
    _, s = robust_sigma(highpass(np.nan_to_num(img), 61))
    lab, _ = ndi.label(sm - np.median(sm) > 2 * s / 2.0)
    l0 = lab[int(round(y0)), int(round(x0))]
    area = (lab == l0).sum() if l0 > 0 else 50
    r_seg = np.sqrt(area / np.pi) * scale
    return float(np.clip(2.5 * r_seg, 2.0, 3.0)), r_seg


def central_flag(box, bad, x, y, scale, search):
    """'' if usable, else why not: blank pixels at the centre, or a saturated (flat-topped,
    >= 5 connected pixels within 3.5% of the maximum; an unsaturated PSF gives at most 4 equal
    pixels, when centred on a pixel corner) core."""
    yy, xx = np.indices(box.shape)
    rr = np.hypot(xx - x, yy - y)
    if bad[rr <= 0.5 / scale].any():
        return "blank pixels at centre"
    reg = rr <= search / scale
    v = np.where(reg & ~bad, box, -np.inf)
    j = np.unravel_index(np.argmax(v), v.shape)
    lab, _ = ndi.label(v >= 0.965 * v[j])
    if (lab == lab[j]).sum() >= 5:
        return "saturated core"
    return ""


def prepare(rows, H):
    data, sig, mask, offs = [], [], [], []
    for r in rows:
        img = r["img"]
        ix, iy = int(round(r["x0"])), int(round(r["y0"]))
        if iy - H < 0 or ix - H < 0 or iy + H + 1 > img.shape[0] or ix + H + 1 > img.shape[1]:
            data.append(None); sig.append(None); mask.append(None); offs.append(None)
            continue
        box = img[iy - H:iy + H + 1, ix - H:ix + H + 1].copy()
        bad = ~np.isfinite(box) | (box == 0)
        r["flag"] = central_flag(box, bad, H + r["x0"] - ix, H + r["y0"] - iy, r["scale"], r.get("search", 1.0))
        if r["flag"]:
            data.append(None); sig.append(None); mask.append(None); offs.append(None)
            continue
        box[bad] = 0.0
        ibad = ~np.isfinite(img) | (img == 0)
        hp = highpass(np.where(ibad, 0.0, img), 31)
        _, sbg = robust_sigma(hp[~ibad])
        sm = ndi.gaussian_filter(box, 1.0)
        sky0, _ = robust_sigma(img[np.isfinite(img) & (img != 0)])
        var = sbg ** 2 + np.clip(sm - sky0, 0, None) / max(r["texp"], 1.0)
        data.append(box); sig.append(np.sqrt(var)); mask.append(~bad); offs.append((r["x0"] - ix, r["y0"] - iy))
        r["sigma_bg"] = sbg
    return data, sig, mask, offs


def ascent_basins(sm: np.ndarray) -> np.ndarray:
    """Index of the local maximum reached by steepest ascent (3x3) from every pixel."""
    ny, nx = sm.shape
    pad = np.pad(sm, 1, constant_values=-np.inf)
    idx = np.arange(ny * nx).reshape(ny, nx)
    best = sm.copy()
    ptr = idx.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb = pad[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            up = nb > best
            best = np.where(up, nb, best)
            j = np.clip(idx + dy * nx + dx, 0, ny * nx - 1)
            ptr = np.where(up, j, ptr)
    ptr = ptr.ravel()
    for _ in range(40):
        nxt = ptr[ptr]
        if (nxt == ptr).all():
            break
        ptr = nxt
    return ptr.reshape(ny, nx)


def neighbour_mask(img, valid, sig, centre, rprot, scale):
    """Mask the steepest-ascent basins of significant peaks that are not the galaxy centre."""
    sm = ndi.gaussian_filter(np.where(valid, img, 0.0), 2.0)
    sky, _ = robust_sigma(img[valid])
    s_sm = 0.2 * np.median(sig)                     # noise of a sigma=2px smoothed white-noise image ~0.14 sigma
    yy, xx = np.indices(img.shape)
    basin = ascent_basins(sm)
    cb = basin[int(round(centre[1])), int(round(centre[0]))]
    pk = (sm == ndi.maximum_filter(sm, size=5)) & (sm > sky + 10 * s_sm) & valid
    pk &= np.hypot(xx - centre[0], yy - centre[1]) > max(2 * rprot, 0.8 / scale)
    ids = set(np.ravel_multi_index(np.nonzero(pk), sm.shape)) - {cb}
    m = np.isin(basin, list(ids)) & (sm > sky + 2 * s_sm)
    return ndi.binary_dilation(m, iterations=2) & (np.hypot(xx - centre[0], yy - centre[1]) > rprot)


def fit_group(t, group: str, visits: pd.DataFrame, psfd: dict, out: Path, data_dir: Path):
    f = out / "cache" / f"fit_{CACHE_VERSION}__{t.target}__{group}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    rows = load_visits(t, visits, out, data_dir)
    rows = [r for r in rows if np.mean(np.isfinite(r["img"]) & (r["img"] != 0)) > 0.5]
    if not rows:
        res = dict(status="no usable cutouts")
        pd.to_pickle(res, f)
        return res
    scale = rows[0]["scale"]
    if abs(scale - psfd["scale"]) > 1e-3:
        log.warning("%s %s: cutout scale %.3f != PSF scale %.3f", t.target, group, scale, psfd["scale"])
    ref = int(np.argmax([r["texp"] for r in rows]))
    rows.insert(0, rows.pop(ref))
    Rfit, r_seg = window_radius(rows[0]["img"], rows[0]["x0"], rows[0]["y0"], scale, None)
    if t.kind.startswith("nearby"):
        Rfit = 2.5
    H = int(np.ceil(Rfit / scale)) + psfd["psf"].shape[0] // 2
    maxH = min(min(r["img"].shape) // 2 - 2 for r in rows)
    H = min(H, maxH)
    for r in rows:
        r["search"] = 3.0 if t.kind.startswith("nearby") else 1.0
    data, sig, mask, offs = prepare(rows, H)
    skipped = [dict(target=t.target, kind=t.kind, group=group, visit=r["name"], mjd=r["mjd"],
                    excluded=r.get("flag") or "edge") for r, d in zip(rows, data) if d is None]
    keep = [i for i, d in enumerate(data) if d is not None]
    if keep and keep[0] != 0:                  # reference visit unusable: take the deepest usable one
        k0 = max(keep, key=lambda i: rows[i]["texp"])
        keep.remove(k0); keep.insert(0, k0)
    rows = [rows[i] for i in keep]; data = [data[i] for i in keep]; sig = [sig[i] for i in keep]
    mask = [mask[i] for i in keep]; offs = [offs[i] for i in keep]
    if not rows:
        res = dict(status="no usable visit (" + ";".join(sorted({s["excluded"] for s in skipped})) + ")",
                   skipped=skipped)
        pd.to_pickle(res, f)
        return res
    N = 2 * H + 1
    yy, xx = np.mgrid[:N, :N]
    os_ = 3
    R = Renderer(N, psfd["psf"], os_)
    ptb = PT_BOX_ARCSEC / scale
    rprot = max(R_PROTECT, 2.5 * NOMINAL_FWHM.get(group.rsplit("_", 1)[0], 0.1)) / scale

    # initial centre: brightest point (0.15" smoothing) within 1" (deep field) / 3" (nearby) of the target
    ref_img = data[0]
    sm = ndi.gaussian_filter(ref_img, 0.15 / scale)
    srch = (3.0 if t.kind.startswith("nearby") else 1.0) / scale
    c0 = (H + offs[0][0], H + offs[0][1])
    near = np.hypot(xx - c0[0], yy - c0[1]) <= srch
    j = np.argmax(np.where(near & mask[0], sm, -np.inf))
    yc0, xc0 = np.unravel_index(j, sm.shape)
    circ = np.hypot(xx - xc0, yy - yc0) <= Rfit / scale
    # neighbours / bright knots: watershed basins of significant peaks away from the centre. On a
    # smooth bulge a knot's basin stays compact; a separate galaxy's basin reaches the saddle point.
    base_mask = [circ & m & ~neighbour_mask(ref_img, mask[0], sig[0], (xc0, yc0), rprot, scale) for m in mask]

    sky = np.median(ref_img[~circ & mask[0]]) if (~circ & mask[0]).any() else 0.0
    cen = ref_img[int(yc0), int(xc0)] - sky
    lnre0 = np.log(max(r_seg / scale / 2, 2.0))
    th0 = np.array([xc0, yc0, np.log(max(cen, 1e-4) * 0.3), lnre0, 2.0, 0.8, 0.3, 0.0, 0.0])
    lo = np.array([xc0 - 3, yc0 - 3, -25, np.log(0.5), 0.3, 0.1, -np.pi, -ptb, -ptb])
    hi = np.array([xc0 + 3, yc0 + 3, np.log(max(ref_img.max(), 1e-3) * 50), np.log(2 * Rfit / scale), 8.0, 1.0, 2 * np.pi, ptb, ptb])

    def masked_fit(jf_data, jf_sig, jf_mask, p0, lo_, hi_, nfev=300):
        mk = [m.copy() for m in jf_mask]
        res = None
        for it in range(3):
            jf = JointFit(R, jf_data, jf_sig, mk, ptb)
            res = jf.fit(p0, lo_, hi_, max_nfev=nfev)
            p0 = res.x
            if it == 2:
                break
            comps = jf.components(res.x)
            changed = False
            th, sh = jf.split(res.x)
            for v, (G, P) in enumerate(comps):
                coef, _ = jf.linear(G, P, v)
                rr = (jf_data[v] - G - coef[0] * P - coef[1]) / jf_sig[v]
                rs = ndi.gaussian_filter(rr, 1.0) * 3.54          # unit variance after smoothing (white noise)
                far = np.hypot(xx - th[0] - sh[v, 0], yy - th[1] - sh[v, 1]) > rprot
                bad = ndi.binary_dilation(far & (rs > 5.0), iterations=2) & far   # positive outliers only
                new = jf_mask[v] & ~bad
                if new.sum() < 0.6 * jf_mask[v].sum():   # model not good enough to judge: keep mask
                    new = mk[v]
                if (new != mk[v]).any():
                    changed = True
                mk[v] = new
            if not changed:
                break
        return res, mk, jf

    # (1) reference visit alone -> starting point and mask
    r0, mk0, _ = masked_fit([data[0]], [sig[0]], [base_mask[0]], th0, lo, hi, nfev=150)
    th_ref = r0.x
    # (2) joint fit
    V = len(rows)
    sh0 = np.array([(offs[v][0] - offs[0][0], offs[v][1] - offs[0][1]) for v in range(1, V)]).ravel()
    p0 = np.r_[th_ref, sh0]
    lo_j = np.r_[lo, np.full(2 * (V - 1), -4.0)]
    hi_j = np.r_[hi, np.full(2 * (V - 1), 4.0)]
    p0 = np.clip(p0, lo_j + 1e-6, hi_j - 1e-6)
    masks_j = [base_mask[v] & mk0[0] for v in range(V)]
    rj, mkj, jf = masked_fit(data, sig, masks_j, p0, lo_j, hi_j, nfev=60 + 5 * V)
    C, lin, comps = jf.covariance(rj.x)
    th, sh = jf.split(rj.x)
    npar = len(rj.x)
    chi_v = []
    for v in range(V):
        G, P = comps[v]
        i = jf.idx[v]
        rr = ((data[v] - G - lin[v][0] * P - lin[v][1]) / sig[v]).ravel()[i]
        chi_v.append(float((rr ** 2).sum() / max(len(i) - 4, 1)))
    chi_tot = float(np.sum(jf.resid(rj.x) ** 2) / max(sum(len(i) for i in jf.idx) - npar - 2 * V, 1))
    kappa = psfd["kappa"] if np.isfinite(psfd["kappa"]) else 1.5
    infl = kappa ** 2 * max(chi_tot, 1.0)
    Cf = C[npar::2, npar::2][:, :] * infl                       # point fluxes block
    F = np.array([l[0] for l in lin])
    # GLS mean point flux and constancy chi2
    Ci = np.linalg.pinv(Cf)
    one = np.ones(V)
    Fbar = float(one @ Ci @ F / (one @ Ci @ one))
    sFbar = float(np.sqrt(1 / (one @ Ci @ one)))
    chi_var = float((F - Fbar) @ Ci @ (F - Fbar)) if V > 1 else np.nan
    # central light and fractions
    ee = R.point(H, H)
    ee_c = float(ee[np.hypot(xx - H, yy - H) <= R_CENTRAL / scale].sum())
    G0 = comps[0][0]
    cap = np.hypot(xx - th[0], yy - th[1]) <= R_CENTRAL / scale
    G_c = float(G0[cap].sum())
    G_tot = float(sersic_total(*th[2:6]))
    conv_flag = bool(rj.success) and rj.status > 0
    at_bound = []
    if th[4] > 7.9 or th[4] < 0.31:
        at_bound.append("n")
    if np.abs(th[7]) > 0.98 * ptb or np.abs(th[8]) > 0.98 * ptb:
        at_bound.append("pt_offset")
    if th[3] > hi[3] - 0.01:
        at_bound.append("re")

    # (3) single-visit fits, started at the joint solution
    single = []
    for v in range(V):
        p1 = th.copy()
        p1[0] += sh[v, 0]; p1[1] += sh[v, 1]
        lo1 = lo.copy(); hi1 = hi.copy()
        lo1[:2] = p1[:2] - 3; hi1[:2] = p1[:2] + 3
        p1 = np.clip(p1, lo1 + 1e-6, hi1 - 1e-6)
        try:
            j1 = JointFit(R, [data[v]], [sig[v]], [mkj[v]], ptb)
            r1 = j1.fit(p1, lo1, hi1, max_nfev=40)
            C1, lin1, comps1 = j1.covariance(r1.x)
            i = j1.idx[0]
            G1, P1 = comps1[0]
            rr = ((data[v] - G1 - lin1[0][0] * P1 - lin1[0][1]) / sig[v]).ravel()[i]
            c1 = float((rr ** 2).sum() / max(len(i) - 11, 1))
            e1 = float(np.sqrt(C1[9, 9] * kappa ** 2 * max(c1, 1.0)))
            g1c = float(G1[np.hypot(xx - r1.x[0], yy - r1.x[1]) <= R_CENTRAL / scale].sum())
            single.append(dict(F1=float(lin1[0][0]), eF1=e1, chi2_red1=c1, n1=float(r1.x[4]),
                               re1=float(np.exp(r1.x[3]) * scale), conv1=bool(r1.success),
                               frac1=float(lin1[0][0] * ee_c / (lin1[0][0] * ee_c + g1c)) if g1c > 0 else np.nan))
        except Exception as e:                    # keep going: one bad visit should not stop the group
            single.append(dict(F1=np.nan, eF1=np.nan, chi2_red1=np.nan, conv1=False, err1=str(e)[:100]))

    visit_rows = []
    for v in range(V):
        G, P = comps[v]
        eF = float(np.sqrt(Cf[v, v]))
        visit_rows.append(dict(
            target=t.target, kind=t.kind, group=group, visit=rows[v]["name"], mjd=rows[v]["mjd"],
            texp=rows[v]["texp"], hcv_mag=rows[v]["hcv_mag"], hla_header_wcs_offset_arcsec=rows[v]["wcs_off"], psf_type=psfd["psf_type"], psf_nstars=int(psfd["n_stars"]),
            kappa=kappa, scale=scale, fit_radius_arcsec=Rfit, sersic_n=th[4], sersic_re_arcsec=float(np.exp(th[3]) * scale),
            sersic_q=th[5], sersic_pa=float(np.degrees(th[6]) % 180), sersic_mag=-2.5 * np.log10(max(G_tot, 1e-12)),
            gal_central_flux=G_c, pt_dx_arcsec=th[7] * scale, pt_dy_arcsec=th[8] * scale,
            shift_x_pix=sh[v, 0], shift_y_pix=sh[v, 1], sky=float(lin[v][1]),
            point_flux=float(F[v]), point_flux_err=eF, point_snr=float(F[v] / eF) if eF > 0 else np.nan,
            point_frac_central=float(F[v] * ee_c / (F[v] * ee_c + G_c)) if G_c > 0 else np.nan,
            point_frac_total=float(F[v] / (F[v] + G_tot)) if G_tot > 0 else np.nan,
            chi2_red=chi_v[v], n_pix=int(len(jf.idx[v])), converged=conv_flag, at_bound=",".join(at_bound),
            **{("single_" + k): val for k, val in single[v].items()}))
    gsum = dict(target=t.target, kind=t.kind, group=group, n_visits=V, psf_type=psfd["psf_type"],
                psf_nstars=int(psfd["n_stars"]), kappa=kappa, fit_radius_arcsec=Rfit, sersic_n=th[4],
                sersic_re_arcsec=float(np.exp(th[3]) * scale), point_flux_mean=Fbar, point_flux_mean_err=sFbar,
                point_snr_joint=Fbar / sFbar, point_frac_central=float(Fbar * ee_c / (Fbar * ee_c + G_c)) if G_c > 0 else np.nan,
                gal_central_flux=G_c, ee_central=ee_c, chi2_var=chi_var, dof_var=V - 1,
                chi2_red_fit=chi_tot, converged=conv_flag, at_bound=",".join(at_bound),
                median_single_snr=float(np.nanmedian([s["F1"] / s["eF1"] for s in single])),
                max_single_snr=float(np.nanmax([s["F1"] / s["eF1"] for s in single])))
    # images for the diagnostic figure (reference visit)
    G, P = comps[0]
    diag = dict(data=data[0], model=G + lin[0][0] * P + lin[0][1], galaxy=G + lin[0][1], mask=mkj[0], sig=sig[0],
                centre=(th[0], th[1]), scale=scale, name=rows[0]["name"])
    gsum["n_excluded"] = len(skipped)
    gsum["excluded_reasons"] = ";".join(sorted({s["excluded"] for s in skipped}))
    res = dict(status="ok", visits=visit_rows, skipped=skipped, group=gsum, diag=diag, F=F, Cf=Cf, G_c=G_c, ee_c=ee_c)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(res, f)
    return res


# ----------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------
def variability_with_floor(res: dict, eps: float):
    F, Cf = res["F"], res["Cf"].copy()
    V = len(F)
    if V < 2:
        return np.nan, np.nan
    floor = eps * (res["G_c"] + max(np.median(F), 0) * res["ee_c"])
    Cf = Cf + np.eye(V) * floor ** 2
    Ci = np.linalg.pinv(Cf)
    one = np.ones(V)
    Fb = one @ Ci @ F / (one @ Ci @ one)
    chi = float((F - Fb) @ Ci @ (F - Fb))
    return chi, float(stats.chi2.sf(chi, V - 1))


def calibrate_floor(results: dict, targets: pd.DataFrame) -> float:
    """Smallest systematic fraction eps (of the central model flux, per visit) for which the
    median reduced variability chi2 of the CONTROL groups is <= 1."""
    ctl = set(targets.target[targets.kind.isin(["deep_control", "nearby_control"])])
    rs = [r for (tg, g), r in results.items() if tg in ctl and r.get("status") == "ok" and len(r["F"]) > 2]
    if not rs:
        return 0.02
    for eps in np.r_[0, np.geomspace(1e-3, 0.5, 60)]:
        red = [variability_with_floor(r, eps)[0] / (len(r["F"]) - 1) for r in rs]
        if np.median(red) <= 1:
            return float(eps)
    return 0.5


REGIME = {"deep_agn": "deep", "deep_control": "deep", "survivor": "deep",
          "nearby_agn": "nearby", "nearby_control": "nearby", "nearby_dwarf": "nearby"}


def hcv_tracking(r: dict):
    """Does the per-visit nuclear point flux follow the HCV photometry of the same visits?
    Returns (Pearson r between point flux and HCV flux 10^(-0.4 mag), number of visits used,
    deviation of the point flux at the HCV-brightest visit from the median of the others in units
    of its error incl. the systematic floor-free error)."""
    v = pd.DataFrame(r["visits"])
    v = v[np.isfinite(v.hcv_mag) & (v.hcv_mag < 40) & np.isfinite(v.point_flux)]
    if len(v) < 3:
        return np.nan, len(v), np.nan, np.nan
    f = 10 ** (-0.4 * v.hcv_mag.values)
    rr = float(np.corrcoef(f, v.point_flux.values)[0, 1])
    rho = float(stats.spearmanr(f, v.point_flux.values)[0])          # robust to single artefact visits
    i = int(np.argmax(f))
    others = np.delete(v.point_flux.values, i)
    dev = float((v.point_flux.values[i] - np.median(others)) / v.point_flux_err.values[i])
    return rr, len(v), dev, rho


def summarise(results: dict, targets: pd.DataFrame, out: Path, snr_min=5.0, frac_min=0.5, p_var=1e-3):
    """Per-group statistics and per-target verdicts.
    - point source: joint S/N >= snr_min, median single-visit S/N >= 3, and the point source
      dominates the central light (frac_central >= frac_min = 0.5, fixed); groups whose Sersic
      collapsed to a point (r_e < 1.5 PSF FWHM) or hit the n bounds are 'degenerate' and not used.
    - variability: constancy chi2 of the point flux including a systematic per-visit floor eps x
      central flux; eps is calibrated per regime (deep / nearby) so that the median reduced chi2 of
      the CONTROL groups is 1. Variable if p < p_var in >= 1 group; 'confirmed' if in >= 2 filters."""
    kind = dict(zip(targets.target, targets.kind))
    meta = {}
    for reg in ("deep", "nearby"):
        sub = {k: r for k, r in results.items() if REGIME.get(kind.get(k[0]), "") == reg}
        meta[reg] = dict(sys_floor_eps=calibrate_floor(sub, targets))
    gl = []
    for (tg, g), r in results.items():
        if r.get("status") != "ok":
            gl.append(dict(target=tg, kind=kind.get(tg), group=g, status=r.get("status")))
            continue
        d = dict(r["group"])
        d["status"] = "ok"
        d["regime"] = REGIME[kind[tg]]
        d["chi2_var_floor"], d["p_var_floor"] = variability_with_floor(r, meta[d["regime"]]["sys_floor_eps"])
        d["p_var_stat"] = float(stats.chi2.sf(d["chi2_var"], d["dof_var"])) if d["dof_var"] > 0 else np.nan
        fwhm = NOMINAL_FWHM.get(g.rsplit("_", 1)[0], 0.1)
        d["degenerate"] = bool(d["sersic_re_arcsec"] < 1.5 * fwhm or "n" in str(d["at_bound"]).split(","))
        d["hcv_track_r"], d["hcv_track_n"], d["flare_visit_dev_sigma"], d["hcv_track_spearman"] = hcv_tracking(r)
        gl.append(d)
    G = pd.DataFrame(gl)
    ok = G.status == "ok"
    G["degenerate"] = G.degenerate.astype(object).where(G.degenerate.notna(), True).astype(bool)
    G["point_sig"] = ok & (G.point_snr_joint >= snr_min) & (G.median_single_snr >= 3) & \
        (G.point_frac_central >= frac_min) & ~G.degenerate.fillna(True).astype(bool)
    G["variable"] = ok & (G.dof_var >= 2) & (G.p_var_floor < p_var)
    G["unreliable"] = ok & ((~G.converged.fillna(False).astype(bool)) |
                            G.at_bound.fillna("").str.contains("pt_offset"))
    for reg in ("deep", "nearby"):
        ctl = G[ok & (G.regime == reg) & G.kind.isin(["deep_control", "nearby_control"]) & ~G.unreliable]
        meta[reg].update(n_control_groups=int(len(ctl)), control_groups_point_sig=int(ctl.point_sig.sum()),
                         control_groups_variable=int(ctl.variable.sum()),
                         control_groups_degenerate=int(ctl.degenerate.sum()))
    rows = []
    for t in targets.itertuples():
        g = G[(G.target == t.target) & ok]
        if g.empty:
            st = G[G.target == t.target].status
            rows.append(dict(target=t.target, kind=t.kind, label=t.label, expect=t.expect,
                             verdict="no fit: " + (str(st.iloc[0]) if len(st) else "no HST groups")))
            continue
        good = g[~g.unreliable]
        g = g.sort_values("n_visits", ascending=False)
        p = (good if len(good) else g).sort_values("n_visits", ascending=False).iloc[0]
        nsig, nvar = int(good.point_sig.sum()), int(good.variable.sum())
        if t.kind == "nearby_dwarf":
            verdict = "not applicable (resolved dwarf)"
        elif good.empty:
            verdict = "fit unreliable"
        elif nsig and nvar:
            verdict = "variable nuclear point source"
        elif nvar:
            verdict = "variable nucleus (point source not dominant)"
        elif nsig:
            verdict = "constant nuclear point source"
        else:
            verdict = "no dominant nuclear point source, constant"
        if nvar == 1 and len(good) >= 2:
            verdict += " [variable in 1 filter only]"
        elif nvar >= 2:
            verdict += f" [variable in {nvar} filters]"
        if good.degenerate.all() and t.kind != "nearby_dwarf":
            verdict += " [all fits degenerate]"
        trk = good.dropna(subset=["hcv_track_r"]).sort_values("hcv_track_n", ascending=False)
        rows.append(dict(
            target=t.target, kind=t.kind, label=t.label, expect=t.expect, n_groups=len(g),
            groups=";".join(f"{r.group}({int(r.n_visits)})" for r in g.itertuples()), primary_group=p.group,
            psf_types=";".join(sorted(set(g.psf_type))), point_snr_joint=p.point_snr_joint,
            median_single_snr=p.median_single_snr, point_frac_central=p.point_frac_central,
            max_point_frac_central_nondegenerate=good[~good.degenerate].point_frac_central.max() if len(good) else np.nan,
            sersic_n=p.sersic_n, sersic_re_arcsec=p.sersic_re_arcsec, degenerate=bool(p.degenerate),
            chi2_red_fit=p.chi2_red_fit, chi2_var_stat=p.chi2_var, dof_var=p.dof_var, p_var_stat=p.p_var_stat,
            chi2_var_floor=p.chi2_var_floor, p_var_floor=p.p_var_floor,
            min_p_var_floor_any_group=good.p_var_floor.min() if len(good) else np.nan,
            n_point_sig_groups=nsig, n_variable_groups=nvar, n_reliable_groups=len(good),
            hcv_track_r=trk.hcv_track_r.iloc[0] if len(trk) else np.nan,
            hcv_track_spearman=trk.hcv_track_spearman.iloc[0] if len(trk) else np.nan,
            hcv_track_group=trk.group.iloc[0] if len(trk) else "",
            flare_visit_dev_sigma=trk.flare_visit_dev_sigma.iloc[0] if len(trk) else np.nan,
            n_excluded_visits=int(g.n_excluded.sum()), verdict=verdict))
    S = pd.DataFrame(rows)
    meta.update(snr_min=snr_min, frac_min=frac_min, p_var=p_var)
    (out / "summary_thresholds.json").write_text(json.dumps(meta, indent=1))
    return G, S, meta


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", nargs="*", help="only these targets (e.g. NGC4486 HCV100412836)")
    ap.add_argument("--kinds", nargs="*", help="only these kinds")
    ap.add_argument("--stage", choices=["targets", "fit", "summary", "all"], default="all")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--threads-net", type=int, default=4)
    a = ap.parse_args(argv)
    data = Path(a.data)
    out = data / "nuclear_fit"
    (out / "cache").mkdir(parents=True, exist_ok=True)
    T = build_targets(data, out)
    if a.stage == "targets":
        return T
    sel = T
    if a.only:
        sel = sel[sel.target.isin(a.only)]
    if a.kinds:
        sel = sel[sel.kind.isin(a.kinds)]
    results = {}
    if a.stage in ("fit", "all"):
        from concurrent.futures import ThreadPoolExecutor

        def prep(t):                               # pass 1: image lists and PSFs (network bound)
            out_jobs = []
            try:
                imgs = pd.concat([hsc_images(int(m), out / "cache") for m in str(t.match_ids).split()])
                fb = flare_filter(data, int(t.match_ids.split()[0])) if t.kind == "survivor" else None
                groups = choose_groups(imgs, fb)
            except Exception as e:
                log.warning("%s: image list failed: %s", t.target, e)
                return out_jobs
            for g, vis in groups.items():
                try:
                    out_jobs.append((t, g, vis, build_psf(t, g, vis, out)))
                except Exception as e:
                    log.exception("%s %s PSF failed", t.target, g)
                    results[(t.target, g)] = dict(status=f"PSF error: {str(e)[:120]}")
            return out_jobs
        with ThreadPoolExecutor(a.threads_net) as ex:
            jobs = [j for js in ex.map(prep, list(sel.itertuples())) for j in js]
        jobs = [(t, g, vis, pooled_fallback(g, psfd, out)) for t, g, vis, psfd in jobs]

        def run(job):                              # pass 2: fits (CPU bound; numpy/FFT release the GIL)
            t, g, vis, psfd = job
            t0 = time.time()
            try:
                r = fit_group(t, g, vis, psfd, out, data)
            except Exception as e:                # record and continue; a rerun retries uncached groups
                log.exception("%s %s failed", t.target, g)
                r = dict(status=f"error: {str(e)[:120]}")
            log.info("%s %s: %d visits, PSF %s (%d stars): %s in %.0fs", t.target, g, len(vis), psfd["psf_type"],
                     psfd["n_stars"], r.get("status"), time.time() - t0)
            return (t.target, g), r
        jobs.sort(key=lambda j: -len(j[2]))
        with ThreadPoolExecutor(a.threads) as ex:
            for k, r in ex.map(run, jobs):
                results[k] = r
    # summary over everything cached
    for f in (out / "cache").glob(f"fit_{CACHE_VERSION}__*.pkl"):
        _, tg, g = f.stem.split("__")
        if (tg, g) not in results:
            results[(tg, g)] = pd.read_pickle(f)
    vis = [v for r in results.values() if r.get("status") == "ok" for v in r["visits"]]
    vis += [dict(sk) for r in results.values() for sk in r.get("skipped", [])]
    if vis:
        pd.DataFrame(vis).to_parquet(out / "fits.parquet", index=False)
    G, S, meta = summarise(results, T, out)
    G.to_parquet(out / "groups.parquet", index=False)
    S.to_csv(out / "summary.csv", index=False)
    log.info("thresholds: %s", meta)
    return results, G, S


if __name__ == "__main__":
    main()
