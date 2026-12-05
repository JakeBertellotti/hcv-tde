"""Download ZTF g/r detections from ALeRCE with an on-disk parquet cache."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BANDS = {1: "g", 2: "r"}
LC_COLUMNS = ["oid", "mjd", "band", "mag", "mag_err", "isdiffpos", "distnr", "flux", "flux_err"]
ZP_UJY = 23.9  # AB zero point for flux in microjansky


def mag_to_flux(mag, mag_err, sign=1.0):
    flux = sign * 10 ** (-0.4 * (np.asarray(mag) - ZP_UJY))
    return flux, np.abs(flux) * 0.4 * np.log(10) * np.asarray(mag_err)


def normalize_detections(oid: str, det: pd.DataFrame) -> pd.DataFrame:
    """ALeRCE detection table -> tidy g/r light curve in mag and flux space."""
    if det is None or len(det) == 0:
        return pd.DataFrame(columns=LC_COLUMNS)
    det = det[det["fid"].isin(BANDS)].copy()
    sign = det["isdiffpos"].map(lambda v: -1.0 if v in (-1, "f", "0", 0, False) else 1.0) \
        if "isdiffpos" in det else 1.0
    flux, flux_err = mag_to_flux(det["magpsf"], det["sigmapsf"], sign)
    distnr = det["distnr"] if "distnr" in det else np.nan
    out = pd.DataFrame({
        "oid": oid,
        "mjd": det["mjd"].astype(float),
        "band": det["fid"].map(BANDS),
        "mag": det["magpsf"].astype(float),
        "mag_err": det["sigmapsf"].astype(float),
        "isdiffpos": sign,
        "distnr": pd.to_numeric(distnr, errors="coerce"),
        "flux": flux,
        "flux_err": flux_err,
    })
    out.loc[out["distnr"] < 0, "distnr"] = np.nan  # ALeRCE uses -999 for missing
    return out.sort_values("mjd").reset_index(drop=True)


class LightCurveStore:
    """Cache-first access to light curves; one parquet per object."""

    def __init__(self, cache_dir: str | Path, client=None, retries: int = 3):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = client
        self.retries = retries

    @property
    def client(self):
        if self._client is None:
            from alerce.core import Alerce
            self._client = Alerce()
        return self._client

    def path(self, oid: str) -> Path:
        return self.cache_dir / f"{oid}.parquet"

    def has(self, oid: str) -> bool:
        return self.path(oid).exists()

    def get(self, oid: str) -> pd.DataFrame:
        if self.has(oid):
            return pd.read_parquet(self.path(oid))
        return self.fetch(oid)

    def fetch(self, oid: str) -> pd.DataFrame:
        """Download and cache. Empty results and 404s (object unknown to ALeRCE) are
        cached as empty so we don't refetch; other failures are not, so a rerun
        retries them. Rate-limit responses (429) get a much longer backoff."""
        for attempt in range(1, self.retries + 1):
            try:
                det = self.client.query_detections(oid, format="pandas")
                break
            except Exception as e:
                msg = str(e)
                if "'Error code': 404" in msg:
                    log.info("ALeRCE has no detections for %s (404); caching as empty", oid)
                    det = None
                    break
                if attempt == self.retries:
                    raise
                wait = 15 * attempt if "'Error code': 429" in msg else 2 ** attempt
                log.debug("ALeRCE %s attempt %d failed (%s); retrying in %ds", oid, attempt, e, wait)
                time.sleep(wait)
        lc = normalize_detections(oid, det)
        tmp = self.path(oid).with_suffix(".tmp")
        lc.to_parquet(tmp, index=False)
        tmp.replace(self.path(oid))  # atomic: never leave half-written cache files
        return lc

    def download_all(self, oids, max_workers: int = 4) -> list[str]:
        """Fetch every uncached oid; returns the oids that failed."""
        todo = [o for o in dict.fromkeys(oids) if not self.has(o)]
        log.info("%d light curves cached, %d to download", len(set(oids)) - len(todo), len(todo))
        failed = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.fetch, o): o for o in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                oid = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    failed.append(oid)
                    log.warning("Failed to download %s: %s", oid, e)
                if i % 100 == 0:
                    log.info("Downloaded %d/%d", i, len(todo))
        return failed

    def load_many(self, oids) -> dict[str, pd.DataFrame]:
        return {o: pd.read_parquet(self.path(o)) for o in oids if self.has(o)}
