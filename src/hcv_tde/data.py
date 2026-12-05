"""Download and cache the HCV catalog, its light curves, and host-galaxy positions.

The catalog and light curves come from the MAST catalogs API (the same tables that back
the HLSP "hcv" release). The VizieR copy of the catalog (J/A+A/630/A92) is a fallback for
the source list only; VizieR does not carry the light curves.

Everything is cached page by page under ``<data>/cache`` so interrupted downloads resume.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import MAST_API, VIZIER_HCV, VIZIER_HYPERLEDA, Paths, PrefilterConfig

log = logging.getLogger(__name__)

LC_COLUMNS = ["match_id", "filter", "mjd", "mag", "mag_err"]


# --------------------------------------------------------------------------- MAST paging

class _Throttle:
    """Shared request pacing across threads (additive increase, multiplicative decrease).

    Every 429 "Too Many Requests" doubles the gap between requests; every success shrinks it
    slightly, so the downloader settles just under whatever rate MAST will accept.
    """

    def __init__(self, gap=0.1, min_gap=0.05, max_gap=10.0):
        import threading
        self.gap, self.min_gap, self.max_gap = gap, min_gap, max_gap
        self.next_time = 0.0
        self.lock = threading.Lock()
        self.n_429 = 0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.gap
        time.sleep(max(0.0, start - now))

    def ok(self):
        with self.lock:
            self.gap = max(self.min_gap, self.gap * 0.98)

    def too_many(self, retry_after: float | None):
        with self.lock:
            self.n_429 += 1
            self.gap = min(self.max_gap, self.gap * 2)
            if retry_after:
                self.next_time = max(self.next_time, time.monotonic() + retry_after)


THROTTLE = _Throttle()


def _get_csv(url: str, params: dict, retries: int = 12, timeout: float = 300) -> pd.DataFrame:
    for attempt in range(retries):
        THROTTLE.wait()
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                THROTTLE.too_many(float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
                log.debug("MAST rate limit hit; request gap now %.2fs", THROTTLE.gap)
                continue                       # throttle already delays the retry
            r.raise_for_status()
            THROTTLE.ok()
            text = r.text.strip()
            if not text:
                return pd.DataFrame()
            return pd.read_csv(io.StringIO(text))
        except (requests.RequestException, pd.errors.ParserError) as exc:
            wait = min(60, 2 ** attempt)
            log.warning("MAST request failed (%s); retrying in %ds", exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"MAST request failed after {retries} attempts: {url} {params}")


def download_mast_table(table: str, cache_dir: Path, pagesize: int = 50_000,
                        max_pages: int | None = None, filters: dict | None = None) -> pd.DataFrame:
    """Download a MAST HSC v3 table in MatchID windows, caching each window as CSV.

    MAST's ``page`` parameter is not stable (consecutive pages overlap and skip rows), so we
    walk MatchID ranges instead: each window [lo, hi] is fetched whole, and halved whenever it
    comes back full. ``max_pages`` caps the number of windows (for trial runs).

    ``filters`` uses MAST column syntax, e.g. {"AutoClass.gte": 1}. MAST silently ignores
    unsupported operators such as ``.in``, so only use ones verified to work.
    """
    filters = filters or {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{MAST_API}/{table}.csv"
    frames, lo, width, n = [], 0, 2_000_000, 0
    while max_pages is None or n < max_pages:
        hi = lo + width - 1
        f = cache_dir / f"win_{lo:010d}_{hi:010d}.csv"
        if f.exists():
            df = pd.read_csv(f)
        else:
            df = _get_csv(url, {"pagesize": pagesize, "MatchID.gte": lo, "MatchID.lte": hi, **filters})
            if len(df) >= pagesize:          # window overflowed: halve it and retry
                width //= 2
                continue
            df.to_csv(f, index=False)
        log.info("%s: MatchID %d-%d -> %d rows", table, lo, hi, len(df))
        if not df.empty:
            frames.append(df)
        n += 1
        lo = hi + 1
        if len(df) < pagesize // 4:          # sparse region: widen again
            width *= 2
        if _get_csv(url, {"pagesize": 1, "MatchID.gte": lo, **filters}).empty:
            break                            # nothing left beyond this window
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates()


# --------------------------------------------------------------------------- catalog

def _collapse_catalog(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per MatchID from the per-filter hcvsummary rows."""
    raw = raw.rename(columns=str.lower)
    g = raw.groupby("matchid")
    out = pd.DataFrame({
        "ra": g["ra"].first(),
        "dec": g["dec"].first(),
        "group_id": g["groupid"].first() if "groupid" in raw else -1,
        "filters": g["filter"].apply(lambda s: ",".join(sorted(set(s)))),
        "n_filters": g["filter"].nunique(),
        "auto_class": g["autoclass"].max() if "autoclass" in raw else 0,
        "expert_class": g["expertclass"].max() if "expertclass" in raw else 0,
        "num_lc": g["numlc"].max() if "numlc" in raw else np.nan,
    })
    out.index.name = "match_id"
    return out.reset_index()


def download_catalog(paths: Paths, source: str = "mast", max_pages: int | None = None) -> pd.DataFrame:
    if paths.catalog.exists():
        return pd.read_parquet(paths.catalog)
    if source == "mast":
        # hcvsummary holds variability statistics for every HSC light curve; the HCV variable
        # candidates are the AutoClass 1 (single-filter) and 2 (multi-filter) rows.
        raw = download_mast_table("hcvsummary", paths.cache / "hcvsummary_var", max_pages=max_pages,
                                  filters={"AutoClass.gte": 1})
        artifacts = set(raw.loc[raw["ExpertClass"] == 4, "MatchID"])
        if artifacts:
            log.info("Dropping %d sources an expert flagged as artifacts", len(artifacts))
        cat = _collapse_catalog(raw[~raw["MatchID"].isin(artifacts)])
    elif source == "vizier":
        cat = _download_catalog_vizier()
    else:
        raise ValueError(f"unknown catalog source {source!r}")
    cat.to_parquet(paths.catalog, index=False)
    log.info("Catalog: %d sources", len(cat))
    return cat


def _download_catalog_vizier() -> pd.DataFrame:
    from astroquery.vizier import Vizier

    tables = Vizier(row_limit=-1, columns=["**"]).get_catalogs(VIZIER_HCV)
    df = max(tables, key=len).to_pandas()  # the main source table is by far the largest
    cols = {c.lower(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n.lower() in cols:
                return df[cols[n.lower()]]
        raise KeyError(f"none of {names} in VizieR columns {list(df.columns)}")

    raw = pd.DataFrame({
        "matchid": pick("MatchID", "HCV", "ID"),
        "ra": pick("RAJ2000", "RA_ICRS", "RAdeg", "RA"),
        "dec": pick("DEJ2000", "DE_ICRS", "DEdeg", "Dec"),
        "filter": pick("Filter", "Filt"),
    })
    return _collapse_catalog(raw)


# --------------------------------------------------------------------------- light curves

def normalize_lightcurves(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.rename(columns=str.lower)
    mag = raw["corrmag"] if "corrmag" in raw else raw["mag"]
    lc = pd.DataFrame({
        "match_id": raw["matchid"].astype(np.int64),
        "filter": raw["filter"].astype(str),
        "mjd": raw["mjd"].astype(float),
        "mag": mag.astype(float),
        "mag_err": raw["magerr"].astype(float),
    })
    good = np.isfinite(lc["mag"]) & np.isfinite(lc["mag_err"]) & (lc["mag"] < 40) & (lc["mag_err"] > 0)
    return lc[good].sort_values(["match_id", "mjd"]).reset_index(drop=True)


def download_lightcurves(paths: Paths, match_ids, workers: int = 4, chunk: int = 1000,
                         max_sources: int | None = None) -> pd.DataFrame:
    """Fetch light curves one MatchID at a time (MAST has no working multi-ID filter).

    Requests run on ``workers`` threads; each chunk of ``chunk`` sources is saved as one
    parquet file, so an interrupted download resumes at the last finished chunk.
    """
    from concurrent.futures import ThreadPoolExecutor

    if paths.lightcurves.exists():
        return pd.read_parquet(paths.lightcurves)
    ids = sorted(int(i) for i in match_ids)[:max_sources]
    cache = paths.cache / "hcv_lc_by_id"
    cache.mkdir(parents=True, exist_ok=True)
    url = f"{MAST_API}/hcv.csv"
    n_chunks = (len(ids) + chunk - 1) // chunk
    t0, fetched = time.time(), 0
    parts = [ids[k * chunk:(k + 1) * chunk] for k in range(n_chunks)]
    # Named by their ID span so a changed source list never reuses a stale chunk.
    files = [cache / f"chunk_{p[0]}_{p[-1]}_{len(p)}.parquet" for p in parts]
    with ThreadPoolExecutor(workers) as pool:
        for k, (part, f) in enumerate(zip(parts, files)):
            if f.exists():
                continue
            for attempt in range(5):
                try:
                    frames = list(pool.map(lambda m: _get_csv(url, {"MatchID": m, "pagesize": 50_000}), part))
                    break
                except RuntimeError as exc:   # MAST stayed unhappy: back off, then redo this chunk
                    log.warning("Chunk %d failed (%s); pausing 2 min before retrying", k + 1, exc)
                    time.sleep(120)
            else:
                raise RuntimeError(f"chunk {k + 1} failed 5 times; re-run the download to resume")
            frames = [d for d in frames if not d.empty]
            out = normalize_lightcurves(pd.concat(frames, ignore_index=True)) if frames \
                else pd.DataFrame(columns=LC_COLUMNS)
            tmp = f.with_suffix(".tmp")       # write-then-rename: an interrupted write never
            out.to_parquet(tmp, index=False)  # leaves a half-written chunk that looks finished
            tmp.replace(f)
            done, fetched = k + 1, fetched + 1
            remaining = sum(1 for g in files[k + 1:] if not g.exists())
            rate = (time.time() - t0) / fetched
            log.info("Light curves: chunk %d/%d done (%d sources), ~%.0f min left "
                     "[rate limited %d times so far, request gap %.2fs]",
                     done, n_chunks, min(done * chunk, len(ids)), rate * remaining / 60,
                     THROTTLE.n_429, THROTTLE.gap)
    lc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    lc.to_parquet(paths.lightcurves, index=False)
    log.info("Light curves: %d points for %d sources", len(lc), lc["match_id"].nunique())
    return lc


MORPH_COLUMNS = ["match_id", "ci", "ci_sigma", "kron_radius", "num_images"]


def download_morphology(paths: Paths, match_ids, workers: int = 4, chunk: int = 500) -> pd.DataFrame:
    """Concentration index (CI) and Kron radius per source from the HSC summary table
    (``summary/magaper2``). A star is point-like (low CI); a galaxy nucleus is extended, so a
    variable source with a high CI is a variable galaxy nucleus, catalogued host or not.
    One MatchID per request like the light curves, cached in resumable chunks."""
    from concurrent.futures import ThreadPoolExecutor

    ids = sorted({int(i) for i in match_ids})
    cache = paths.cache / "hsc_morphology"
    cache.mkdir(parents=True, exist_ok=True)
    url = f"{MAST_API}/summary/magaper2.csv"
    params = {"columns": "[MatchID,CI,CI_Sigma,KronRadius,NumImages]"}
    parts = [ids[k:k + chunk] for k in range(0, len(ids), chunk)]
    files = [cache / f"morph_{p[0]}_{p[-1]}_{len(p)}.parquet" for p in parts]
    t0, fetched = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for k, (part, f) in enumerate(zip(parts, files)):
            if f.exists():
                continue
            frames = list(pool.map(lambda m: _get_csv(url, params | {"MatchID": m}), part))
            frames = [d for d in frames if not d.empty]
            raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            out = pd.DataFrame({
                "match_id": raw.get("MatchID", pd.Series(dtype=int)),
                "ci": pd.to_numeric(raw.get("CI"), errors="coerce"),
                "ci_sigma": pd.to_numeric(raw.get("CI_Sigma"), errors="coerce"),
                "kron_radius": pd.to_numeric(raw.get("KronRadius"), errors="coerce"),
                "num_images": pd.to_numeric(raw.get("NumImages"), errors="coerce"),
            }) if len(raw) else pd.DataFrame(columns=MORPH_COLUMNS)
            tmp = f.with_suffix(".tmp")
            out.to_parquet(tmp, index=False)
            tmp.replace(f)
            fetched += 1
            remaining = sum(1 for g in files[k + 1:] if not g.exists())
            log.info("Morphology: chunk %d/%d done, ~%.0f min left [rate limited %d times]",
                     k + 1, len(parts), (time.time() - t0) / fetched * remaining / 60, THROTTLE.n_429)
    morph = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files \
        else pd.DataFrame(columns=MORPH_COLUMNS)
    log.info("Morphology for %d / %d sources", morph["match_id"].nunique(), len(ids))
    return morph


def fetch_lightcurve(match_id: int, cache_dir: Path) -> pd.DataFrame:
    """Single-source fetch, for spot checks or filling gaps."""
    f = cache_dir / f"{match_id}.csv"
    if not f.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        _get_csv(f"{MAST_API}/hcv.csv", {"MatchID": match_id}).to_csv(f, index=False)
    return normalize_lightcurves(pd.read_csv(f))


def iter_sources(lc: pd.DataFrame):
    for mid, g in lc.groupby("match_id", sort=False):
        yield mid, g


# --------------------------------------------------------------------------- galaxy nuclei

def _angsep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 3600


def _query_galaxies(ra: float, dec: float, radius_arcmin: float, cache_dir: Path) -> pd.DataFrame:
    f = cache_dir / f"leda_{ra:.3f}_{dec:+.3f}_{radius_arcmin:.1f}.csv"
    if f.exists():
        return pd.read_csv(f)
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    v = Vizier(columns=["PGC", "RAJ2000", "DEJ2000", "logD25"], row_limit=-1)
    res = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius_arcmin * u.arcmin,
                         catalog=VIZIER_HYPERLEDA)
    if len(res) == 0:
        df = pd.DataFrame(columns=["pgc", "ra", "dec", "d25_arcsec"])
    else:
        t = res[0]
        c = SkyCoord(t["RAJ2000"], t["DEJ2000"], unit=(u.hourangle, u.deg))
        logd = np.asarray(t["logD25"].filled(np.nan), dtype=float)
        df = pd.DataFrame({
            "pgc": np.asarray(t["PGC"]),
            "ra": c.ra.deg, "dec": c.dec.deg,
            "d25_arcsec": 6.0 * 10 ** logd,  # logD25 is in units of 0.1 arcmin
        })
    df.to_csv(f, index=False)
    return df


def flag_nuclei(sources: pd.DataFrame, paths: Paths, cfg: PrefilterConfig) -> pd.DataFrame:
    """Add nearest-galaxy offset columns and a ``near_nucleus`` flag.

    Sources are grouped into ~0.05 deg tiles so dense fields (M31, M33, ...) cost one query.
    """
    cache_dir = paths.cache / "galaxies"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = sources.copy()
    out["host_pgc"] = -1
    out["host_offset_arcsec"] = np.nan
    out["host_offset_r25"] = np.nan
    tile = 0.05
    keys = list(zip(np.round(out["ra"] / tile).astype(int), np.round(out["dec"] / tile).astype(int)))
    out["_tile"] = keys
    radius = cfg.galaxy_search_arcmin + tile * 60 * 0.75
    for key, idx in out.groupby("_tile").groups.items():
        try:
            gal = _query_galaxies(key[0] * tile, key[1] * tile, radius, cache_dir)
        except Exception as exc:  # network trouble shouldn't kill the run; the flag stays False
            log.warning("Galaxy query failed for tile %s: %s", key, exc)
            continue
        if gal.empty:
            continue
        for i in idx:
            sep = _angsep_arcsec(out.at[i, "ra"], out.at[i, "dec"], gal["ra"].values, gal["dec"].values)
            j = int(np.argmin(sep))
            out.at[i, "host_pgc"] = gal["pgc"].iloc[j]
            out.at[i, "host_offset_arcsec"] = sep[j]
            r25 = gal["d25_arcsec"].iloc[j] / 2
            out.at[i, "host_offset_r25"] = sep[j] / r25 if np.isfinite(r25) and r25 > 0 else np.nan
    out["near_nucleus"] = out["host_offset_arcsec"] < cfg.nucleus_radius_arcsec
    return out.drop(columns="_tile")
