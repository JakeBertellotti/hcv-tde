"""Is each candidate's flare at its host galaxy's photocentre? Vets the priority ZTF candidates
the way one would vet a Hubble source: identify the host, measure its centre independently,
and check that all the variability sits on it.

    python -I scripts/vet_nucleus.py ZTF25abwuspu ZTF22aafujzv ZTF20acxcykz ZTF25abwbjxp

Per candidate:
  1. Transient position: median of every ZTF detection (ALeRCE), with its uncertainty.
  2. Host centre from two deeper, sharper surveys: the Pan-STARRS DR2 stack catalogue and the
     Legacy Survey DR10 model fits; "extended" (galaxy, not star) from each.
  3. Offset of the flare from the host centre, in arcsec and (with a redshift) in kpc, and
     the peak absolute magnitude implied by that redshift.
  4. Per epoch, from ZTF's own cutouts: the centroid of the difference image (what changed)
     against the centroid of the reference image (the host), in the same pixel grid.
  5. Pictures: a Legacy Survey colour image with both positions marked, and a GIF movie of
     ZTF science / difference cutouts with the host's contours, plus a ds9 launcher.

Writes data/search/nucleus_vet/<oid>/ and data/search/nucleus_vet/summary.csv.
"""
import gzip
import io
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.cosmology import Planck18
from astropy.io import fits
from astropy.time import Time
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vet")
OUT = Path("data/search/nucleus_vet")
ZTF_PIX = 1.012                       # arcsec per ZTF pixel
LS_PIX = 0.262                        # arcsec per Legacy Survey pixel
DS9 = Path.home() / "AppData/Local/Programs/SAOImageDS9/ds9.exe"


def get(url, **kw):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=90, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            log.warning("%s failed (%s); retrying", url.split("?")[0], e)
            time.sleep(5 * (attempt + 1))
    return None


def sep_arcsec(ra1, dec1, ra2, dec2):
    d = np.deg2rad
    x = np.sin(d(dec2 - dec1) / 2) ** 2 + np.cos(d(dec1)) * np.cos(d(dec2)) * np.sin(d(ra2 - ra1) / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(x))) * 3600


def transient_position(det):
    """Median detection position; uncertainty from the scatter (1.25 sigma/sqrt(n) for a median)."""
    ra, dec = det["ra"].median(), det["dec"].median()
    n = len(det)
    e_ra = 1.2533 * (det["ra"] - ra).std() * np.cos(np.deg2rad(dec)) * 3600 / np.sqrt(n)
    e_dec = 1.2533 * (det["dec"] - dec).std() * 3600 / np.sqrt(n)
    return ra, dec, float(np.hypot(e_ra, e_dec))


def ps1_host(ra, dec, radius_arcsec=3.0):
    """Nearest Pan-STARRS stack object; extended when PSF minus Kron magnitude > 0.05 in r or i."""
    cols = "[objID,raStack,decStack,raStackErr,decStackErr,rPSFMag,rKronMag,iPSFMag,iKronMag]"
    r = get("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/stack.csv",
            params=dict(ra=ra, dec=dec, radius=radius_arcsec / 3600, primaryDetection=1, columns=cols))
    if r is None or not r.text.strip():
        return None
    t = pd.read_csv(io.StringIO(r.text)).replace(-999.0, np.nan)
    if t.empty:
        return None
    t["sep"] = sep_arcsec(ra, dec, t["raStack"], t["decStack"])
    h = t.sort_values("sep").iloc[0]
    ext = np.nanmax([h.rPSFMag - h.rKronMag, h.iPSFMag - h.iKronMag])
    return dict(ra=h.raStack, dec=h.decStack, err=float(np.hypot(h.raStackErr, h.decStackErr)),
                psf_minus_kron=float(ext), extended=bool(ext > 0.05), r_kron=h.rKronMag)


def legacy_host(ra, dec, radius_arcsec=3.0):
    """Nearest Legacy Survey DR10 source and its morphological model (PSF = point source)."""
    w = radius_arcsec / 3600
    r = get("https://www.legacysurvey.org/viewer/ls-dr10/cat.json",
            params=dict(ralo=ra - w / np.cos(np.deg2rad(dec)), rahi=ra + w / np.cos(np.deg2rad(dec)),
                        declo=dec - w, dechi=dec + w))
    if r is None:
        return None
    try:
        t = pd.read_html(io.StringIO(r.text), index_col=0)[0].T          # one column per source
    except ValueError:
        return None
    t = t.apply(pd.to_numeric, errors="ignore")
    if t.empty or "ra" not in t:
        return None
    t["sep"] = sep_arcsec(ra, dec, t["ra"].astype(float), t["dec"].astype(float))
    h = t.sort_values("sep").iloc[0]
    return dict(ra=float(h.ra), dec=float(h.dec), type=str(h.get("type", "?")).strip())


def redshift(ra, dec):
    """Spectroscopic redshift if SDSS has one within 2", else the SDSS photometric redshift."""
    q = (f"SELECT TOP 1 s.z AS zspec, p.z AS zphot, p.zErr AS zphot_err FROM dbo.fGetNearestObjEq({ra},{dec},0.034) n "
         f"LEFT JOIN SpecObj s ON s.bestObjID = n.objID LEFT JOIN Photoz p ON p.objID = n.objID")
    r = get("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", params=dict(cmd=q, format="csv"))
    if r is None:
        return None, None
    lines = [x for x in r.text.splitlines() if x and not x.startswith("#")]
    if len(lines) < 2:
        return None, None
    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    if pd.notna(row.get("zspec")) and row["zspec"] > 0:
        return float(row["zspec"]), "SDSS spectrum"
    if pd.notna(row.get("zphot")) and row["zphot"] > 0:
        return float(row["zphot"]), f"SDSS photometric (+/- {row['zphot_err']:.2f})"
    return None, None


def stamp(oid, candid, kind):
    r = get("https://avro.alerce.online/get_stamp", params=dict(oid=oid, candid=candid, type=kind, format="fits"))
    if r is None:
        return None
    raw = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
    with fits.open(io.BytesIO(raw)) as h:
        return h[0].data.astype(float)


def centroid(img, r_pix=3.0):
    """Light-weighted centroid within r_pix of the cutout centre, after removing the background."""
    img = np.nan_to_num(img)
    yy, xx = np.indices(img.shape)
    c = (img.shape[0] - 1) / 2
    ap = np.hypot(xx - c, yy - c) <= r_pix
    w = np.clip(img[ap] - np.median(img), 0, None)
    if w.sum() <= 0:
        return np.nan, np.nan
    return (xx[ap] * w).sum() / w.sum(), (yy[ap] * w).sum() / w.sum()


def vet(oid, peak_mag):
    out = OUT / oid
    out.mkdir(parents=True, exist_ok=True)
    det = pd.DataFrame(get(f"https://api.alerce.online/ztf/v1/objects/{oid}/detections").json())
    det = det[(det["isdiffpos"] > 0) & det["magpsf"].notna()]
    ra, dec, err = transient_position(det)
    res = dict(oid=oid, ra=ra, dec=dec, transient_pos_err_arcsec=err, n_det=len(det),
               ztf_distnr_median_arcsec=float(det["distnr"].median()))
    ps1, ls = ps1_host(ra, dec), legacy_host(ra, dec)
    if ps1:
        res.update(ps1_offset_arcsec=float(sep_arcsec(ra, dec, ps1["ra"], ps1["dec"])),
                   ps1_extended=ps1["extended"], ps1_psf_minus_kron=ps1["psf_minus_kron"], host_r_mag=ps1["r_kron"])
    if ls:
        res.update(legacy_offset_arcsec=float(sep_arcsec(ra, dec, ls["ra"], ls["dec"])), legacy_type=ls["type"])
    z, zsrc = redshift(ra, dec)
    res.update(z=z, z_source=zsrc)
    if z:
        kpc_per_arcsec = Planck18.kpc_proper_per_arcmin(z).value / 60
        off = res.get("ps1_offset_arcsec", res.get("legacy_offset_arcsec", np.nan))
        res.update(offset_kpc=off * kpc_per_arcsec,
                   peak_abs_mag=peak_mag - Planck18.distmod(z).value + 2.5 * np.log10(1 + z))

    # Per-epoch: difference-image centroid against the reference (host) centroid, same pixel grid.
    st = det[det["has_stamp"]].sort_values("mjd")
    pick = st.iloc[np.unique(np.linspace(0, len(st) - 1, min(12, len(st))).astype(int))]
    ref = stamp(oid, pick.iloc[0]["candid"], "template")
    rcx, rcy = centroid(ref)
    frames, offs = [], []
    for p in pick.itertuples():
        sci, dif = stamp(oid, p.candid, "science"), stamp(oid, p.candid, "difference")
        if sci is None or dif is None:
            continue
        dx, dy = centroid(dif)
        offs.append(np.hypot(dx - rcx, dy - rcy) * ZTF_PIX)
        frames.append((sci, dif, f"{Time(p.mjd, format='mjd').iso[:10]}  {'gri'[int(p.fid) - 1]} = {p.magpsf:.2f}"))
        fits.PrimaryHDU(sci).writeto(out / f"science_{p.mjd:.3f}.fits", overwrite=True)
        fits.PrimaryHDU(dif).writeto(out / f"difference_{p.mjd:.3f}.fits", overwrite=True)
    if ref is not None:
        fits.PrimaryHDU(ref).writeto(out / "reference.fits", overwrite=True)
    res.update(diff_to_host_centroid_median_arcsec=float(np.median(offs)) if offs else np.nan,
               diff_to_host_centroid_max_arcsec=float(np.max(offs)) if offs else np.nan, n_stamp_epochs=len(offs))
    if frames:
        movie(oid, frames, ref, out / "ztf_movie.gif")
        names = " ".join(f'"science_{m:.3f}.fits"' for m in pick["mjd"])
        (out / "open_in_ds9.bat").write_text(
            f'@echo off\r\ncd /d "%~dp0"\r\nset DS9={DS9}\r\n"%DS9%" "reference.fits" {names} '
            "-scale zscale -lock frame image -lock scale yes -zoom 6 -blink interval 0.5 -blink\r\n")
    legacy_picture(oid, ra, dec, ps1, ls, res, out / "host.png")
    return res


def movie(oid, frames, ref, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 4))
    lo, hi = np.nanpercentile(np.array([f[0] for f in frames]), [5, 99.5])
    dl = np.nanpercentile(np.abs(np.array([f[1] for f in frames])), 99.5)
    im1 = a1.imshow(frames[0][0], origin="lower", cmap="gray", vmin=lo, vmax=hi)
    im2 = a2.imshow(frames[0][1], origin="lower", cmap="RdBu_r", vmin=-dl, vmax=dl)
    if ref is not None:
        a2.contour(ref, levels=np.nanpercentile(ref, [90, 97, 99.5]), colors="k", linewidths=0.6)
    for a, lab in ((a1, "ZTF science image"), (a2, "difference (what changed), host contours")):
        a.set_xticks([]); a.set_yticks([]); a.set_xlabel(lab, fontsize=8)
        a.set_xlim(16, 46); a.set_ylim(16, 46)                      # central 30"
    sup = fig.suptitle("")

    def draw(i):
        im1.set_data(frames[i][0]); im2.set_data(frames[i][1])
        sup.set_text(f"{oid}\n{frames[i][2]}  ({i + 1}/{len(frames)})")
        return im1, im2, sup

    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer=PillowWriter(fps=2))
    plt.close(fig)


def legacy_picture(oid, ra, dec, ps1, ls, res, path, size=120):
    r = get("https://www.legacysurvey.org/viewer/jpeg-cutout",
            params=dict(ra=ra, dec=dec, layer="ls-dr10", pixscale=LS_PIX, size=size))
    if r is None:
        return
    img = Image.open(io.BytesIO(r.content))
    c = (size - 1) / 2
    fig, ax = plt.subplots(figsize=(4.6, 4.9))
    ax.imshow(img, origin="upper")

    def pix(r2, d2):                              # north up, east left
        return (c - (r2 - ra) * np.cos(np.deg2rad(dec)) * 3600 / LS_PIX, c - (d2 - dec) * 3600 / LS_PIX)

    ax.plot(*pix(ra, dec), "o", ms=12, mfc="none", mec="cyan", label="ZTF flare position")
    if ps1:
        ax.plot(*pix(ps1["ra"], ps1["dec"]), "+", ms=14, color="red", label="host centre (Pan-STARRS)")
    if ls:
        ax.plot(*pix(ls["ra"], ls["dec"]), "x", ms=9, color="yellow", label=f"host centre (Legacy, {ls['type']})")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=6, framealpha=0.6)
    z = f"z = {res['z']:.3f} ({res['z_source']})" if res.get("z") else "no redshift found"
    ax.set_title(f"{oid}   {size * LS_PIX:.0f}\" across, north up\noffset {res.get('ps1_offset_arcsec', np.nan):.2f}\" "
                 f"from the host centre; {z}", fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    oids = sys.argv[1:] or ["ZTF25abwuspu", "ZTF22aafujzv", "ZTF20acxcykz", "ZTF25abwbjxp"]
    # Peak magnitudes: the original shortlist, else the latest ranked candidate list.
    short = pd.concat([pd.read_csv("data/search/shortlist.csv"), pd.read_csv("data/search/candidates.csv")])
    short = short.drop_duplicates("oid").set_index("oid")
    rows = []
    for oid in oids:
        log.info("Vetting %s", oid)
        peak = np.nanmin([short.loc[oid, "g_peak_mag"], short.loc[oid, "r_peak_mag"]])
        rows.append(vet(oid, peak))
    res = pd.DataFrame(rows)
    if (OUT / "summary.csv").exists():                      # keep earlier objects, replace re-vetted ones
        old = pd.read_csv(OUT / "summary.csv")
        res_all = pd.concat([old[~old["oid"].isin(res["oid"])], res], ignore_index=True)
    else:
        res_all = res
    res_all.to_csv(OUT / "summary.csv", index=False)
    print(res.round(3).T.to_string())


if __name__ == "__main__":
    main()
