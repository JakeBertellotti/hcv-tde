"""Per-visit Hubble image cutouts and "movies" for HCV sources near a galaxy centre, to check
by eye whether the variability sits at the galaxy's photocentre.

    python -I scripts/photocenter_movies.py --n 10          (tdeclf venv: needs astroquery)

For each source: the Hubble Source Catalog lists every image the source was measured in; the
Hubble Legacy Archive cutout service returns a small FITS cutout of each one (~250 KB). Then,
per filter with at least 3 visits:
  - a GIF movie (image | image minus the median of all visits), with the HCV source, the
    measured photocentre and the catalogued (HyperLEDA) centre marked
  - a variability map: how much each pixel changes between visits
and, per source, a ds9 script that opens the frames locked on sky coordinates, ready to blink.

Writes data/cutouts/<match_id>/ (FITS, GIFs, summary PNG, ds9 .bat and region file) and
data/cutouts/photocenter_summary.csv.
"""
import argparse
import glob
import logging
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import AsinhStretch, ImageNormalize
from astropy.wcs import WCS
from astroquery.mast import Catalogs
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import gaussian_filter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("movies")
HLA_CUTOUT = "https://hla.stsci.edu/cgi-bin/fitscut.cgi?red={name}&RA={ra}&Dec={dec}&Size={size}&format=fits"


def host_centres(data: Path) -> pd.DataFrame:
    """Catalogued galaxy centres (PGC -> RA/Dec) from the cached HyperLEDA cross-match."""
    parts = [pd.read_parquet(f) for f in glob.glob(str(data / "cache/crossmatch/HyperLEDA_*_3.0.parquet"))]
    h = pd.concat(parts)[["PGC", "ra_cat", "dec_cat"]].drop_duplicates("PGC")
    return h.rename(columns={"PGC": "host_pgc"}).astype({"host_pgc": float})


def download(name: str, ra: float, dec: float, size: int, out: Path) -> Path | None:
    f = out / f"{name}.fits"
    if f.exists():
        return f
    try:
        with urllib.request.urlopen(HLA_CUTOUT.format(name=name, ra=ra, dec=dec, size=size), timeout=120) as r:
            if r.status != 200 or "fits" not in r.headers.get("Content-Type", ""):
                return None
            f.write_bytes(r.read())
    except Exception as e:                       # one missing image shouldn't stop the run
        log.warning("cutout %s failed: %s", name, e)
        return None
    time.sleep(0.5)
    return f


def background_sigma(img: np.ndarray) -> float:
    v = img[np.isfinite(img)]
    med = np.median(v)
    return 1.4826 * np.median(np.abs(v - med))


def photocentre(stack_median: np.ndarray, guess_xy, scale: float, search_arcsec: float = 2.5):
    """Brightest point of the median image, smoothed on a galaxy scale (0.4") so that single
    stars don't win, within ``search_arcsec`` of the catalogued centre; refined with a
    light-weighted centroid in a 0.5" radius."""
    sm = gaussian_filter(np.nan_to_num(stack_median), 0.4 / scale)
    yy, xx = np.indices(sm.shape)
    near = np.hypot(xx - guess_xy[0], yy - guess_xy[1]) <= search_arcsec / scale
    j = np.argmax(np.where(near, sm, -np.inf))
    py, px = np.unravel_index(j, sm.shape)
    ap = np.hypot(xx - px, yy - py) <= 0.5 / scale
    w = np.clip(sm[ap] - np.median(sm), 0, None)
    if w.sum() > 0:
        px, py = (xx[ap] * w).sum() / w.sum(), (yy[ap] * w).sum() / w.sum()
    return float(px), float(py)


def movie(frames, meta, med, marks, title, path: Path):
    sig = np.median([background_sigma(f - med) for f in frames])
    norm = ImageNormalize(med, vmin=np.nanpercentile(med, 1), vmax=np.nanpercentile(med, 99.8),
                          stretch=AsinhStretch(0.05))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.3))
    im1 = a1.imshow(frames[0], origin="lower", cmap="gray", norm=norm)
    im2 = a2.imshow(frames[0] - med, origin="lower", cmap="RdBu_r", vmin=-5 * sig, vmax=5 * sig)
    for a, lab in ((a1, "image"), (a2, "minus median of all visits")):
        a.set_xticks([]); a.set_yticks([]); a.set_xlabel(lab, fontsize=8)
        for (x, y), style in marks:
            a.plot(x, y, **style)
    a1.legend(loc="lower left", fontsize=6, framealpha=0.6)
    sup = fig.suptitle("")

    def draw(i):
        im1.set_data(frames[i]); im2.set_data(frames[i] - med)
        sup.set_text(f"{title}\n{meta[i]}  ({i + 1}/{len(frames)})")
        return im1, im2, sup

    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer=PillowWriter(fps=2))
    plt.close(fig)


DS9_LAUNCHER = r"""@echo off
rem Opens every visit in this filter, in date order, locked on sky coordinates;
rem -blink plays them as a movie. Set DS9 to your ds9.exe if it isn't found.
cd /d "%~dp0"
if "%DS9%"=="" if exist "%LOCALAPPDATA%\Programs\SAOImageDS9\ds9.exe" set "DS9=%LOCALAPPDATA%\Programs\SAOImageDS9\ds9.exe"
if "%DS9%"=="" if exist "%ProgramFiles%\SAOImageDS9\ds9.exe" set "DS9=%ProgramFiles%\SAOImageDS9\ds9.exe"
if "%DS9%"=="" if exist "%ProgramFiles(x86)%\SAOImageDS9\ds9.exe" set "DS9=%ProgramFiles(x86)%\SAOImageDS9\ds9.exe"
if "%DS9%"=="" for /f "delims=" %%P in ('where ds9 2^>nul') do if "%DS9%"=="" set "DS9=%%P"
if "%DS9%"=="" for /f "delims=" %%P in ('dir /s /b "%LOCALAPPDATA%\Programs\ds9.exe" "%ProgramFiles%\ds9.exe" 2^>nul') do if "%DS9%"=="" set "DS9=%%P"
if "%DS9%"=="" (
  echo Could not find ds9.exe on this computer.
  echo Install SAOImage DS9 and run this again, or play the .gif movie in this folder instead.
  pause
  exit /b
)
"%DS9%" {names} -scale zscale -lock frame wcs -lock scale yes -lock colorbar yes -regions load all "{reg}" -blink interval 0.5 -blink
"""


def ds9_script(folder: Path, band: str, files, reg: Path):
    names = " ".join(f'"{f.name}"' for f in files)
    with open(folder / f"open_in_ds9_{band}.bat", "w", newline="\r\n") as f:
        f.write(DS9_LAUNCHER.replace("{names}", names).replace("{reg}", reg.name))


def run_source(r, centre, out_root: Path, size: int, max_empty: float = 0.3):
    out = out_root / str(r.match_id)
    out.mkdir(parents=True, exist_ok=True)
    det = Catalogs.query_hsc_matchid(int(r.match_id), version=3).to_pandas()
    det = det.drop_duplicates("ImageName").sort_values("StartMJD")
    rows = []
    for d in det.itertuples():
        f = download(d.ImageName, r.ra, r.dec, size, out)
        if f is not None:
            rows.append((f, d.ImageName, d.StartMJD, f"{d.Instrument}_{d.Filter}", d.MagAper2))
    if not rows:
        return None
    reg = out / "marks.reg"
    lines = ["fk5", f'circle({r.ra},{r.dec},0.3") # color=cyan text={{HCV {r.match_id}}}']
    if centre is not None:
        lines.append(f'point({centre[0]},{centre[1]}) # point=x color=yellow text={{HyperLEDA centre}}')
    reg.write_text("\n".join(lines) + "\n")
    for f in out.glob("open_in_ds9*.bat"):
        f.unlink()

    host = f"host PGC {int(r.host_pgc)}" if pd.notna(r.host_pgc) else "no catalogued host"
    summary = dict(match_id=r.match_id, host_pgc=r.host_pgc, catalog_offset_arcsec=r.nucleus_offset_arcsec,
                   ci=r.ci, disk=r.disk_name, funnel_reason=r.reason, n_images=len(rows))
    groups = pd.DataFrame(rows, columns=["file", "name", "mjd", "band", "mag"]).groupby("band")
    best = None
    for band, g in groups:
        if len(g) < 3:
            continue
        ds9_script(out, band, g["file"].tolist(), reg)
        frames, metas, w = [], [], None
        for x in g.itertuples():
            h = fits.open(x.file)[0]
            if w is None:
                w, shape = WCS(h.header), h.data.shape
            if h.data.shape != shape or np.mean(~np.isfinite(h.data) | (h.data == 0)) > max_empty:
                continue                         # off the detector edge, or a different grid
            frames.append(h.data.astype(float))
            metas.append(f"{band}  {Time(x.mjd, format='mjd').iso[:10]}  HCV mag {x.mag:.2f}")
        if len(frames) < 3:
            continue
        stack = np.array(frames)
        med = np.nanmedian(stack, axis=0)
        scale = abs(w.pixel_scale_matrix[1, 1]) * 3600
        sx, sy = w.world_to_pixel(SkyCoord(r.ra, r.dec, unit="deg"))
        cx, cy = w.world_to_pixel(SkyCoord(*centre, unit="deg")) if centre is not None else (sx, sy)
        px, py = photocentre(med, (cx, cy), scale, 2.5 if centre is not None else 1.5)
        # Variability map: per-pixel scatter between visits, in units of the background noise.
        resid = gaussian_filter(np.nan_to_num(stack - med), (0, 1, 1))
        var = np.nanstd(resid, axis=0) / np.median([background_sigma(f) for f in resid])
        vy, vx = np.unravel_index(np.argmax(gaussian_filter(var, 1)), var.shape)
        marks = [((sx, sy), dict(marker="o", ms=14, mfc="none", mec="cyan", label="HCV source")),
                 ((px, py), dict(marker="+", ms=14, color="red", label="photocentre (measured)"))]
        if centre is not None:
            marks.append(((cx, cy), dict(marker="x", ms=8, color="yellow", label="HyperLEDA centre")))
        movie(frames, metas, med, marks, f"HCV {r.match_id}  {host}",
              out / f"movie_{band}.gif")
        res = dict(band=band, n_frames=len(frames), scale=scale,
                   source_to_photocentre_arcsec=float(np.hypot(sx - px, sy - py) * scale),
                   variability_peak_to_photocentre_arcsec=float(np.hypot(vx - px, vy - py) * scale),
                   med=med, var=var, marks=marks)
        if best is None or res["n_frames"] > best["n_frames"]:
            best = res
    if best is None:
        return summary
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.3))
    a1.imshow(best["med"], origin="lower", cmap="gray", norm=ImageNormalize(
        best["med"], vmin=np.nanpercentile(best["med"], 1), vmax=np.nanpercentile(best["med"], 99.8),
        stretch=AsinhStretch(0.05)))
    a2.imshow(best["var"], origin="lower", cmap="magma", vmin=0, vmax=np.nanpercentile(best["var"], 99.9))
    for a, lab in ((a1, "median of all visits"), (a2, "variability between visits")):
        a.set_xticks([]); a.set_yticks([]); a.set_xlabel(lab, fontsize=8)
        for (x, y), style in best["marks"]:
            a.plot(x, y, **style)
    a1.legend(loc="lower left", fontsize=6, framealpha=0.6)
    fig.suptitle(f"HCV {r.match_id}  {host}  {best['band']}, {best['n_frames']} visits, "
                 f"{best['scale']:.2f}\"/pixel\nsource is {best['source_to_photocentre_arcsec']:.2f}\" from the "
                 f"photocentre; strongest variability {best['variability_peak_to_photocentre_arcsec']:.2f}\" from it",
                 fontsize=9)
    fig.savefig(out / "summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    summary.update({k: best[k] for k in ("band", "n_frames", "source_to_photocentre_arcsec",
                                         "variability_peak_to_photocentre_arcsec")})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--select", choices=["nearest", "extended", "unjudged"], default="nearest",
                    help="nearest: closest to a catalogued galaxy centre; extended: every source Hubble's "
                         "images show as extended (a possible nucleus), outside crowded fields; unjudged: "
                         "the funnel's 'cannot judge' sources and the last survivors (check 8)")
    ap.add_argument("--n", type=int, default=10, help="with --select nearest")
    ap.add_argument("--max-offset", type=float, default=3.0, help="arcsec from the catalogued centre")
    ap.add_argument("--out", default=None, help="output folder (default <data>/cutouts)")
    ap.add_argument("--only", type=int, nargs="*", help="only these MatchIDs")
    ap.add_argument("--size", type=int, default=250, help="cutout size in pixels (0.04-0.05\" each)")
    ap.add_argument("--max-empty", type=float, default=0.3, help="skip a frame with more than this fraction of blank pixels")
    a = ap.parse_args()
    data = Path(a.data)
    v = pd.read_parquet(data / "funnel_verdicts.parquet")
    uncrowded = ~v["crowded"].fillna(False).astype(bool)
    if a.select == "nearest":
        sel = v[(v["nucleus_offset_arcsec"] <= a.max_offset) & uncrowded]
        sel = sel.sort_values("nucleus_offset_arcsec").head(a.n)
    elif a.select == "unjudged":
        sel = v[(v["verdict"] == "cannot judge") | (v["check"] == 8)].sort_values(["check", "crowd_neighbours"], ascending=[False, True])
    else:
        sel = v[v["nuclear_evidence"].fillna("").str.startswith("extended") & uncrowded].sort_values("ci", ascending=False)
    if a.only:
        sel = sel[sel["match_id"].isin(a.only)]
    centres = host_centres(data).set_index("host_pgc")
    out_root = Path(a.out) if a.out else data / "cutouts"
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sel.itertuples():
        c = tuple(centres.loc[r.host_pgc]) if r.host_pgc in centres.index else None
        log.info("HCV %s (%d of %d)", r.match_id, len(rows) + 1, len(sel))
        try:
            s = run_source(r, c, out_root, a.size, a.max_empty)
        except Exception as e:                   # rerun to resume: downloaded cutouts are kept
            log.warning("HCV %s failed: %s", r.match_id, e)
            s = dict(match_id=r.match_id, error=str(e)[:200])
        if s:
            rows.append(s)
        pd.DataFrame(rows).to_csv(out_root / f"photocenter_summary_{a.select}.csv", index=False)
    res = pd.DataFrame(rows)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
