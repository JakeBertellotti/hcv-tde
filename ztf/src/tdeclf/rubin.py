"""Transfer the TDE classifier to the Rubin Observatory (LSST).

Same idea as the Hubble transfer (``hcv_tde.transfer``), with real Rubin cadences:

1. ``fetch_objects`` / ``fetch_sources``: real Rubin light curves from the Fink broker's public
   API (no account; batched, cached, paced; Fink asks users not to bulk-download).
2. ``resample``: a labelled ZTF light curve, turned into a template (``hcv_tde.transfer``),
   is placed on a real Rubin object's observation times and bands, given that object's
   flux errors, and kept only where it would have triggered a 5-sigma alert.
3. The resampled light curves go through the same features as the ZTF classifier (which
   uses the g and r bands), so models trained on them can score real Rubin objects.

Fluxes: Rubin psfFlux is difference-image flux in nJy (AB zero point 31.4); the ZTF code
works in microjansky (zero point 23.9), so fluxes are divided by 1000.
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FINK_API = "https://api.lsst.fink-portal.org/api/v1"
RUBIN_LAMBDA_NM = {"u": 367.0, "g": 482.0, "r": 622.0, "i": 755.0, "z": 869.0, "y": 971.0}
ZP_NJY = 31.4
SOURCE_COLUMNS = "r:diaObjectId,r:midpointMjdTai,r:band,r:psfFlux,r:psfFluxErr,r:ra,r:dec,r:reliability"


def _post(endpoint: str, payload: dict, retries: int = 5, pause: float = 1.0) -> pd.DataFrame:
    import requests

    for attempt in range(1, retries + 1):
        try:
            r = requests.post(f"{FINK_API}/{endpoint}", json=payload | {"output-format": "json"}, timeout=300)
            if r.status_code == 200:
                time.sleep(pause)                       # stay polite to a public, free service
                return pd.read_json(io.BytesIO(r.content)) if r.content.strip() not in (b"", b"[]") else pd.DataFrame()
            log.warning("Fink %s HTTP %d (attempt %d)", endpoint, r.status_code, attempt)
        except Exception as e:                         # network trouble: back off and retry
            log.warning("Fink %s failed (%s), attempt %d", endpoint, e, attempt)
        time.sleep(10 * attempt)
    raise RuntimeError(f"Fink {endpoint} failed after {retries} attempts")


def fetch_objects(tags, startdate: str, stopdate: str, n_per_tag: int, cache: Path) -> pd.DataFrame:
    """diaObjectIds (and position) of alerts with any of ``tags`` between the dates."""
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for tag in tags:
        f = cache / f"tag_{tag}_{startdate}_{stopdate}_{n_per_tag}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
        else:
            df = _post("tags", {"tag": tag, "n": str(n_per_tag), "startdate": startdate, "stopdate": stopdate,
                                "columns": "r:diaObjectId,r:ra,r:dec"})
            df.to_parquet(f, index=False)
            log.info("Fink tag %s: %d alerts", tag, len(df))
        frames.append(df.assign(tag=tag))
    out = pd.concat(frames, ignore_index=True)
    out.columns = [c.replace("r:", "") for c in out.columns]
    out["diaObjectId"] = out["diaObjectId"].astype("int64")
    return (out.groupby("diaObjectId").agg(ra=("ra", "median"), dec=("dec", "median"),
                                           tags=("tag", lambda s: ",".join(sorted(set(s)))))
            .reset_index())


def fetch_sources(ids, cache: Path, batch: int = 50) -> pd.DataFrame:
    """All diaSources (alert detections) of the given diaObjects, ``batch`` objects per request."""
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(i) for i in ids})
    frames = []
    for k in range(0, len(ids), batch):
        part = ids[k:k + batch]
        f = cache / f"sources_{part[0]}_{part[-1]}_{len(part)}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
        else:
            df = _post("sources", {"diaObjectId": ",".join(map(str, part)), "columns": SOURCE_COLUMNS})
            df.to_parquet(f, index=False)
            log.info("Fink sources: batch %d/%d (%d detections)", k // batch + 1, -(-len(ids) // batch), len(df))
        frames.append(df)
    src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    src.columns = [c.replace("r:", "") for c in src.columns]
    src = src.rename(columns={"midpointMjdTai": "mjd", "psfFlux": "flux_njy", "psfFluxErr": "flux_err_njy"})
    src["diaObjectId"] = src["diaObjectId"].astype("int64")
    return src.dropna(subset=["mjd", "band", "flux_njy", "flux_err_njy"]).sort_values(["diaObjectId", "mjd"])


def to_ztf_format(oid, mjd, band, flux_njy, flux_err_njy, distnr=np.nan) -> pd.DataFrame:
    """Rubin detections -> the light-curve table the ZTF feature code expects."""
    flux = np.asarray(flux_njy, float) / 1000.0            # nJy -> microjansky
    err = np.asarray(flux_err_njy, float) / 1000.0
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(flux > 0, 23.9 - 2.5 * np.log10(np.abs(flux)), np.nan)
        mag_err = 1.0857 * err / np.abs(flux)
    return pd.DataFrame({"oid": oid, "mjd": np.asarray(mjd, float), "band": np.asarray(band, str), "mag": mag,
                         "mag_err": mag_err, "isdiffpos": np.sign(flux), "distnr": distnr, "flux": flux,
                         "flux_err": err}).sort_values("mjd").reset_index(drop=True)


def cadences(sources: pd.DataFrame, min_points: int = 5) -> list[pd.DataFrame]:
    """One (mjd, band, flux_err_njy) table per real Rubin object with enough detections."""
    out = []
    for _, g in sources.groupby("diaObjectId"):
        g = g[g["band"].isin(list(RUBIN_LAMBDA_NM)) & (g["flux_err_njy"] > 0)]
        if len(g) >= min_points:
            out.append(g[["mjd", "band", "flux_err_njy"]].reset_index(drop=True))
    return out


def resample(tpl, cadence: pd.DataFrame, rng: np.random.Generator, peak_mag_range=(19.0, 23.5),
             nsigma: float = 5.0, min_points: int = 5, distnr: float = np.nan):
    """``tpl`` (an ``hcv_tde.transfer.ZTFTemplate``) observed with a real Rubin cadence.

    Random peak epoch over the cadence (as in the Hubble transfer); random peak brightness in
    ``peak_mag_range``; Gaussian noise with that epoch's real flux error; only detections at
    >= ``nsigma`` survive, as in Rubin's alert stream. Returns (light curve | None, peak mag)."""
    t = cadence["mjd"].to_numpy()
    span = max(np.ptp(t), 1.0)
    t0 = rng.uniform(t.min() - 0.5 * span - 30, t.max() - 0.1 * span)
    m_peak = rng.uniform(*peak_mag_range)
    lam = cadence["band"].map(RUBIN_LAMBDA_NM).to_numpy()
    m = tpl.evaluate(t - t0, lam) + (m_peak - tpl.peak_mag)
    err = cadence["flux_err_njy"].to_numpy()
    true = np.where(np.isfinite(m), 10 ** (-0.4 * (np.nan_to_num(m, nan=99.0) - ZP_NJY)), 0.0)
    obs = true + rng.normal(0, err)
    keep = np.isfinite(m) & (np.abs(obs) >= nsigma * err)
    if keep.sum() < min_points:
        return None, m_peak
    return to_ztf_format(None, t[keep], cadence["band"].to_numpy()[keep], obs[keep], err[keep], distnr), m_peak
