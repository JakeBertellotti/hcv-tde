r"""Per-visit movies for the classified galaxy-hosted flares: image + cut across the object + MagAper2.

    .\.venv\Scripts\python.exe -W ignore scripts\profile_movies.py [match_id ...]

For each object (default: all of data/rescreen/tde_classification.csv; or any HCV MatchIDs given) and each
instrument+filter, every HST image that has an HSC v3 measurement of the object becomes one frame (photometry
from data/rescreen/images.parquet, or fetched from the HSC with rescreen_flares.image_table for other objects):
  left    the HLA cutout (DS9-style zscale, grey), reprojected onto the first frame's pixel grid and then
          registered to the median of all frames (HLA header WCS can be off by up to ~3"); cut line and a
          0.3" circle at the object
  middle  counts (e-/s) vs position along a horizontal cut through the object (mean of 3 pixel rows),
          this frame in colour, the median of all frames dashed; fixed axes so frames can be compared
  right   HSC MagAper2 of the object in every image of this filter vs date, this frame highlighted, with its
          MagAper2, the zero-point-corrected deviation from the median and its significance
Outputs, data/profile_movies/<match_id>/:
  <band>.gif                         the movie (one frame per image, date order)
  open_in_ds9_<band>.bat             all images in DS9 (locked on WCS, zscale, blinking); every frame carries its
                                     own region file: the cut line, the 0.3" circle and its MagAper2 as text
  cut_projection_<band>.reg          optional: load in any DS9 frame (Region > Open) to get DS9's live
                                     counts-vs-position plot along the same cut
  frames_<band>.csv                  per-frame values (date, MagAper2, deviation, registration shift)
and data/profile_movies/index.html shows every movie on one page.
Cutouts are cached in data/candidate_review/<match_id>/ (downloaded from hla.stsci.edu fitscut when missing).
"""
import html
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import ZScaleInterval
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import map_coordinates

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import photocenter_movies as pm                                   # noqa: E402  (download, DS9 launcher)

CACHE = REPO / "data" / "candidate_review"
OUT = REPO / "data" / "profile_movies"
SIZE = 250                     # cutout size (pixels)
HALF_CUT = 2.0                 # cut half-length (arcsec)
MAX_SHIFT = 3.5                # largest registration shift accepted (arcsec)
PHOTOCENTRE = "--photocentre" in sys.argv   # cut through the light centroid of the median frame, not the HCV position
HCV_CONSENSUS = "--hcvpos" in sys.argv      # cut at the HCV RA/Dec as placed by the median of all frames' header WCS
PEAK = "--peak" in sys.argv                 # cut through the brightest compact source near the HCV position
PEAK_R = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--peak-r=")), 0.6)  # --peak search radius (")
PEAK_SNR = 5.0                              # --peak only moves the cut to a peak at least this significant
RADEC = next((tuple(map(float, a.split("=", 1)[1].split(","))) for a in sys.argv if a.startswith("--radec=")), None)
                                            # --radec=RA,DEC: put the cut at this position instead of the HCV one


def reproject(data, w_src, w_ref, shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    sky = w_ref.pixel_to_world(xx.ravel(), yy.ravel())
    sx, sy = w_src.world_to_pixel(sky)
    out = map_coordinates(np.nan_to_num(data, nan=0.0), [sy, sx], order=1, cval=np.nan)
    bad = (sx < 0) | (sy < 0) | (sx > data.shape[1] - 1) | (sy > data.shape[0] - 1)
    out[bad] = np.nan
    return out.reshape(shape)


def shift_to(img, ref, max_pix):
    """(dx, dy) such that img(x + dx, y + dy) ~ ref(x, y): FFT cross-correlation, parabolic sub-pixel peak."""
    a = np.nan_to_num(img - np.nanmedian(img)); b = np.nan_to_num(ref - np.nanmedian(ref))
    a = np.clip(a, -5 * np.nanstd(a), 50 * np.nanstd(a)); b = np.clip(b, -5 * np.nanstd(b), 50 * np.nanstd(b))
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))))
    cy, cx = np.array(cc.shape) // 2
    r = int(np.ceil(max_pix))
    win = cc[cy - r:cy + r + 1, cx - r:cx + r + 1]
    j, i = np.unravel_index(np.argmax(win), win.shape)
    def para(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    dy = j - r + (para(win[j - 1, i], win[j, i], win[j + 1, i]) if 0 < j < win.shape[0] - 1 else 0)
    dx = i - r + (para(win[j, i - 1], win[j, i], win[j, i + 1]) if 0 < i < win.shape[1] - 1 else 0)
    return float(dx), float(dy)


def cut(img, x0, y0, half_pix, width=1):
    xs = np.arange(np.floor(x0 - half_pix), np.ceil(x0 + half_pix) + 1)
    rows = [map_coordinates(np.nan_to_num(img, nan=np.nan), [np.full(xs.shape, y0 + k), xs], order=1, cval=np.nan)
            for k in range(-width, width + 1)]
    return xs - x0, np.nanmean(rows, axis=0)


def ensure_cutouts(obj, ims, ra, dec):
    folder = CACHE / str(obj); folder.mkdir(parents=True, exist_ok=True)
    names = ims.ImageName.unique()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda n: pm.download(n, ra, dec, SIZE, folder), names))
    return folder


def band_movie(obj, band, g, ra, dec, folder, label, out):
    frames, keep = [], []
    w_ref = shape = None
    for r in g.itertuples():
        f = folder / f"{r.ImageName}.fits"
        if not f.exists():
            continue
        h = fits.open(f)[0]
        if h.data is None:
            continue
        w = WCS(h.header)
        # keep the frame if the 3"-radius area around the object is covered (cutouts at detector edges are
        # partly empty, which is fine)
        fx, fy = (float(v) for v in w.world_to_pixel(SkyCoord(ra, dec, unit="deg")))
        rr = int(3.0 / (abs(w.proj_plane_pixel_scales()[0].to_value("deg")) * 3600))
        box = h.data[max(0, int(fy) - rr):int(fy) + rr + 1, max(0, int(fx) - rr):int(fx) + rr + 1]
        r5 = max(2, int(0.5 / (abs(w.proj_plane_pixel_scales()[0].to_value("deg")) * 3600)))
        core = h.data[max(0, int(fy) - r5):int(fy) + r5 + 1, max(0, int(fx) - r5):int(fx) + r5 + 1]
        if core.size == 0 or np.any(~np.isfinite(core) | (core == 0)):
            continue                              # the object itself is off the image or on empty pixels
        cover = float(np.mean(np.isfinite(box) & (box != 0)))
        if w_ref is None:
            w_ref, shape = w, h.data.shape
        frames.append((r, f, w, reproject(h.data.astype(float), w, w_ref, shape), cover))
    if not frames:
        return None
    bname = band.replace("/", "_")
    scale = abs(w_ref.proj_plane_pixel_scales()[0].to_value("deg")) * 3600
    x0, y0 = (float(v) for v in w_ref.world_to_pixel(SkyCoord(ra, dec, unit="deg")))
    stack = np.array([fr[3] for fr in frames])
    covers = [fr[4] for fr in frames]
    med = np.nanmedian(stack, axis=0)
    # register to the median twice (the median sharpens after the first pass)
    shifts = [(0.0, 0.0)] * len(frames)
    lim = MAX_SHIFT / scale
    box = int(8.0 / scale)                       # register on the 16" around the object, where all frames have data
    ys, xs = slice(max(0, int(y0) - box), int(y0) + box + 1), slice(max(0, int(x0) - box), int(x0) + box + 1)
    failed = [False] * len(frames)
    for _ in range(2):
        shifts = []
        for i, fr in enumerate(frames):
            if len(frames) == 1:
                shifts.append((0.0, 0.0)); continue
            reg_cover = float(np.mean(np.isfinite(fr[3][ys, xs])))
            dx, dy = shift_to(fr[3][ys, xs], med[ys, xs], lim) if reg_cover >= 0.6 else (lim, lim)
            failed[i] = max(abs(dx), abs(dy)) >= 0.95 * lim        # peak at the search edge / too little data
            shifts.append((0.0, 0.0) if failed[i] else (dx, dy))
        aligned = np.array([np.roll(np.roll(fr[3], -int(round(dy)), 0), -int(round(dx)), 1) for fr, (dx, dy) in zip(frames, shifts)])
        med = np.nanmedian(aligned, axis=0)
    pc_note = ""
    if HCV_CONSENSUS and len(frames) > 1:
        # frame k's own header WCS puts the HCV position at (x0 - dx_k, y0 - dy_k) on the registered grid;
        # take the median over the registered frames instead of trusting the first frame's WCS alone
        ok = [k for k in range(len(frames)) if not failed[k]] or list(range(len(frames)))
        hx, hy = x0, y0
        x0 = float(np.median([hx - shifts[k][0] for k in ok]))
        y0 = float(np.median([hy - shifts[k][1] for k in ok]))
        pc_note = (f"\ncut at the HCV coordinates (median of {len(ok)} frames' own WCS; "
                   f"{np.hypot(x0 - hx, y0 - hy) * scale:.2f}\" from the first frame's WCS)")
        print(obj, band, pc_note.strip(), flush=True)
    if PEAK:                                     # centre on the brightest compact source within PEAK_R of the HCV position
        from scipy.ndimage import gaussian_filter
        hx, hy = x0, y0
        sm = gaussian_filter(np.nan_to_num(med, nan=np.nanmedian(med)), 1.0)
        yy, xx = np.mgrid[0:med.shape[0], 0:med.shape[1]]
        near = np.hypot(xx - hx, yy - hy) <= PEAK_R / scale
        j = np.argmax(np.where(near, sm, -np.inf))
        py, px = np.unravel_index(j, sm.shape)
        bgv = sm[(np.hypot(xx - hx, yy - hy) > 2.0 / scale) & (np.hypot(xx - hx, yy - hy) < 4.0 / scale)]
        snr_pk = (sm[py, px] - np.median(bgv)) / (1.4826 * np.median(np.abs(bgv - np.median(bgv))))
        rc = max(1.5, 0.1 / scale)
        ap = np.hypot(xx - px, yy - py) <= rc
        wgt = np.clip(sm[ap] - np.nanmedian(sm), 0, None)
        if snr_pk < PEAK_SNR:                    # nothing real there (noise): keep the position
            pc_note = f"\nno source above {PEAK_SNR:.0f} sigma within {PEAK_R}\" (peak {snr_pk:.1f} sigma): cut at the given position"
        else:
            if wgt.sum() > 0:
                x0, y0 = float(np.sum(xx[ap] * wgt) / wgt.sum()), float(np.sum(yy[ap] * wgt) / wgt.sum())
            else:
                x0, y0 = float(px), float(py)
            dxa, dya = (x0 - hx) * scale, (y0 - hy) * scale
            pc_note = (f"\ncut through the brightest source within {PEAK_R}\" of the {'given' if RADEC else 'HCV'} position "
                       f"({dxa:+.2f}\", {dya:+.2f}\" from it; {snr_pk:.0f} sigma)")
        sk = w_ref.pixel_to_world(x0, y0)
        print(obj, band, pc_note.strip(), f"RA,Dec {sk.ra.deg:.7f},{sk.dec.deg:+.7f}", flush=True)
    if PHOTOCENTRE:                              # move the cut to the light centroid of the registered median
        hx, hy = x0, y0
        rc = max(2.0, 0.5 / scale)
        yy, xx = np.mgrid[0:med.shape[0], 0:med.shape[1]]
        bg = np.nanmedian(med[(np.hypot(xx - x0, yy - y0) > 3 * rc) & (np.hypot(xx - x0, yy - y0) < 5 * rc)])
        for _ in range(10):
            ap = (np.hypot(xx - x0, yy - y0) <= rc) & np.isfinite(med)
            wgt = np.clip(med[ap] - bg, 0, None)
            if wgt.sum() <= 0:
                break
            nx, ny = float(np.sum(xx[ap] * wgt) / wgt.sum()), float(np.sum(yy[ap] * wgt) / wgt.sum())
            done = np.hypot(nx - x0, ny - y0) < 0.01
            x0, y0 = nx, ny
            if done:
                break
        pc_note = f"\ncut through the photocentre of all frames: {np.hypot(x0 - hx, y0 - hy) * scale:.2f}\" from the HCV position"
        print(obj, band, pc_note.strip(), flush=True)
    half = HALF_CUT / scale
    prof = [cut(fr[3], x0 + dx, y0 + dy, half) for fr, (dx, dy) in zip(frames, shifts)]
    pmed = cut(med, x0, y0, half)
    ylo = np.nanmin([np.nanpercentile(p[1], 1) for p in prof]); yhi = np.nanmax([np.nanmax(p[1]) for p in prof])
    pad = 0.08 * (yhi - ylo); ylo, yhi = ylo - pad, yhi + pad
    zl = ZScaleInterval().get_limits(med[np.isfinite(med)])
    allm = g.dropna(subset=["MagAper2"])
    imgs, rows = [], []
    hw = int(max(3.0 / scale, 25))                                       # zoom: about 6" across
    cen = med[int(y0) - hw:int(y0) + hw + 1, int(x0) - hw:int(x0) + hw + 1]
    cen = cen[np.isfinite(cen) & (cen != 0)]
    zl = np.percentile(cen, [1, 99.5]) if cen.size > 20 else zl
    for k, ((r, f, w, img, cov), (dx, dy), (px, py)) in enumerate(zip(frames, shifts, prof)):
        fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15], wspace=0.32))
        xc, yc = x0 + dx, y0 + dy
        sub = img[int(yc) - hw:int(yc) + hw + 1, int(xc) - hw:int(xc) + hw + 1]
        cm = plt.get_cmap("gray").copy(); cm.set_bad("#7a3b2e")          # empty pixels in brown
        sub = np.where(sub == 0, np.nan, sub)
        # display only: match this frame's sky level to the median frame's (some older images keep their sky)
        msub = med[int(y0) - hw:int(y0) + hw + 1, int(x0) - hw:int(x0) + hw + 1]
        if sub.shape == msub.shape and np.isfinite(sub).sum() > 20:
            sub = sub - (np.nanpercentile(sub, 20) - np.nanpercentile(np.where(msub == 0, np.nan, msub), 20))
        ax[0].imshow(sub, cmap=cm, origin="lower", vmin=zl[0], vmax=zl[1],
                     extent=[(int(xc) - hw - xc - 0.5) * scale, (int(xc) + hw - xc + 0.5) * scale,
                             (int(yc) - hw - yc - 0.5) * scale, (int(yc) + hw - yc + 0.5) * scale])
        ax[0].plot([-HALF_CUT, HALF_CUT], [0, 0], color="#2ca02c", lw=1)
        ax[0].add_patch(plt.Circle((0, 0), 0.3, fill=False, color="cyan", lw=1))
        ax[0].set_xlabel("arcsec"); ax[0].set_title(f"{band}  {Time(r.StartMJD, format='mjd').iso[:10]}", loc="left", fontsize=9)
        ax[1].plot(pmed[0] * scale, pmed[1], "--", color="0.55", lw=1, label="median of all visits")
        ax[1].plot(px * scale, py, "-", color="#1f4e9c", lw=1.6, label="this visit")
        ax[1].axvspan(-0.3, 0.3, color="cyan", alpha=0.12, lw=0)
        ax[1].set_ylim(ylo, yhi); ax[1].set_xlim(-HALF_CUT, HALF_CUT)
        ax[1].set_xlabel("position along cut (arcsec)"); ax[1].set_ylabel("counts (e$^-$/s per pixel)")
        ax[1].legend(frameon=False, fontsize=7, loc="upper right"); ax[1].set_title("cut across the object", loc="left", fontsize=9)
        ax[2].plot(allm.StartMJD, allm.MagAper2, "o", color="0.65", ms=4)
        ax[2].plot([r.StartMJD], [r.MagAper2], "o", color="#c8553d", ms=8)
        ax[2].invert_yaxis(); ax[2].set_xlabel("MJD"); ax[2].set_ylabel("HSC MagAper2")
        sig = f"{r.dev:+.2f} mag ({r.z:+.1f}σ)" if np.isfinite(r.z) else f"{r.dev:+.2f} mag"
        ax[2].set_title(f"MagAper2 = {r.MagAper2:.2f}   Δ {sig}", loc="left", fontsize=9)
        fig.suptitle(f"HCV {obj}  [{label}]   frame {k + 1}/{len(frames)}   {r.ImageName}   registration shift "
                     f"{np.hypot(dx, dy) * scale:.2f}\"" + ("  (not registered: header WCS only)" if failed[k] else "")
                     + f"   image coverage within 3\": {cov:.0%}" + pc_note, fontsize=9, x=0.01, ha="left")
        if pc_note:
            fig.subplots_adjust(top=0.80)                                # room for the second title line
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
        # DS9 region for this frame, in the frame's own pixels (so the WCS offset is already corrected)
        p_ref = [(x0 + dx - half, y0 + dy), (x0 + dx + half, y0 + dy), (x0 + dx, y0 + dy)]
        sky = w_ref.pixel_to_world([p[0] for p in p_ref], [p[1] for p in p_ref])
        fx, fy = w.world_to_pixel(sky)
        hdr_w = WCS(fits.getheader(f))
        reg = f.parent.parent.parent / "profile_movies" / str(obj) / "regions" / f"{r.ImageName}.reg"
        reg.parent.mkdir(parents=True, exist_ok=True)
        rad = 0.3 / (abs(hdr_w.proj_plane_pixel_scales()[0].to_value("deg")) * 3600)
        reg.write_text("image\n"
                       f"line({fx[0] + 1:.2f},{fy[0] + 1:.2f},{fx[1] + 1:.2f},{fy[1] + 1:.2f}) # line=0 0 color=green\n"
                       f"circle({fx[2] + 1:.2f},{fy[2] + 1:.2f},{rad:.2f}) # color=cyan\n"
                       f"# text({fx[2] + 1:.2f},{fy[2] + 1 + 3.2 * rad:.2f}) text={{MagAper2 {r.MagAper2:.2f}  ({r.dev:+.2f})}} color=yellow\n")
        if k == 0:
            (out / f"cut_projection_{bname}.reg").write_text(
                "image\n" f"# projection({fx[0] + 1:.2f},{fy[0] + 1:.2f},{fx[1] + 1:.2f},{fy[1] + 1:.2f},3) color=green\n")
        rows.append(dict(frame=k + 1, image=r.ImageName, mjd=r.StartMJD, date=Time(r.StartMJD, format="mjd").iso[:10],
                         MagAper2=r.MagAper2, dev_mag=r.dev, z=r.z, shift_arcsec=float(np.hypot(dx, dy) * scale), registration_failed=failed[k], coverage_3arcsec=cov,
                         file=str(f), region=str(reg)))
    imgs[0].save(out / f"{bname}.gif", save_all=True, append_images=imgs[1:], duration=900, loop=0)
    fr = pd.DataFrame(rows); fr.to_csv(out / f"frames_{bname}.csv", index=False)
    # DS9: each image followed by its own regions
    args = " ".join(f'"{Path(x.file).name}" -regions load "regions\\{Path(x.region).name}"' for x in fr.itertuples())
    with open(out / f"open_in_ds9_{bname}.bat", "w", newline="\r\n") as fh:
        fh.write(pm.DS9_LAUNCHER.split('"%DS9%"')[0].replace('cd /d "%~dp0"', f'cd /d "{folder}"')
                 .replace("rem Opens every visit", "rem Per-frame cut line, circle and MagAper2. Opens every visit")
                 + f'"%DS9%" {args.replace("regions" + chr(92), str(out / "regions") + chr(92))} -zscale -lock frame wcs -lock scale yes -lock colorbar yes -blink interval 0.9 -blink\n')
    return dict(match_id=obj, band=band, n_frames=len(fr), gif=str(out / f"{bname}.gif"),
                max_shift=float(fr.shift_arcsec.max()), n_reg_failed=int(fr.registration_failed.sum()))


def hsc_images(obj, ra, dec):
    """Per-image HSC photometry of any HCV source (same zero-point / noise method as rescreen_flares)."""
    import types
    import rescreen_flares as rf
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet", filters=[("match_id", "==", obj)])
    lc = lc[lc.mag_err <= 0.5]
    me, _ = rf.image_table(types.SimpleNamespace(match_id=obj, ra=ra, dec=dec), lc)
    return me


def one(obj, cl, ims, hosts):
    ra, dec = float(hosts.loc[obj, "ra"]), float(hosts.loc[obj, "dec"])
    g = ims[ims.match_id == obj]
    if RADEC:
        ra, dec = RADEC
    if g.empty:                                    # not one of the re-screened objects: fetch HSC photometry
        g = hsc_images(obj, ra, dec)
        if g.empty:
            return [dict(match_id=obj, error="no HSC v3 detections of this MatchID within 40\"")]
    g = g.drop_duplicates("ImageName").sort_values("StartMJD")
    folder = ensure_cutouts(obj, g, ra, dec)
    out = OUT / str(obj); out.mkdir(parents=True, exist_ok=True)
    label = cl.loc[obj, "label"] if obj in cl.index else "not classified"
    res = []
    for band, gb in g.groupby("band"):
        try:
            r = band_movie(obj, band, gb, ra, dec, folder, label, out)
            if r:
                res.append(r)
        except Exception as e:
            res.append(dict(match_id=obj, band=band, error=str(e)[:200]))
    return res


def index(res, cl):
    rows = []
    order = ["TDE candidate", "weak TDE candidate", "weak TDE candidate (no redshift)"]
    lab = lambda m: cl.loc[m, "label"] if m in cl.index else "not classified"
    objs = sorted(res.match_id.unique(), key=lambda m: (order.index(lab(m)) if lab(m) in order else 9, m))
    for m in objs:
        z = cl.loc[m, "z_host"] if m in cl.index else "?"
        rows.append(f"<h2>HCV {m} — {html.escape(lab(m))} (z {z})</h2>")
        for r in res[(res.match_id == m) & res.gif.notna()].itertuples():
            rows.append(f'<p>{r.band}: {r.n_frames} frames — <code>{m}\\open_in_ds9_{r.band.replace("/", "_")}.bat</code></p>'
                        f'<img src="{m}/{Path(r.gif).name}" width="1100">')
    (OUT / "index.html").write_text("<html><body style='font-family:sans-serif'><h1>Galaxy-hosted HCV flares: "
                                    "per-visit image, cut and MagAper2</h1>" + "\n".join(rows) + "</body></html>",
                                    encoding="utf-8")


def main(ids=None):
    cl = pd.read_csv(REPO / "data" / "rescreen" / "tde_classification.csv").set_index("match_id")
    ims = pd.read_parquet(REPO / "data" / "rescreen" / "images.parquet")
    hosts = pd.read_parquet(REPO / "data" / "classify" / "hcv_hosts.parquet").set_index("match_id")
    ids = ids or list(cl.index)
    res = []
    for m in ids:
        res += one(int(m), cl, ims, hosts)
    res = pd.DataFrame(res)
    OUT.mkdir(parents=True, exist_ok=True)
    allres = res
    if (OUT / "movies.csv").exists():                # keep earlier objects in the index
        prev = pd.read_csv(OUT / "movies.csv")
        allres = pd.concat([prev[~prev.match_id.isin(res.match_id)], res], ignore_index=True)
    allres.to_csv(OUT / "movies.csv", index=False)
    if "gif" in allres:
        index(allres[allres.gif.notna()], cl)
    return res


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:] if not x.startswith("--")] or None)
