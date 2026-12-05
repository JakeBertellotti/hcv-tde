"""Search ZTF's unclassified transients for TDE candidates.

The classifier was trained on spectroscopically classified transients (BTS + TNS). Most ZTF
transients never get a spectrum, especially below BTS's ~18.5 mag limit. This module:

1. ``fetch_pool``: lists ALeRCE objects whose top-level class (BHRF forced-photometry
   classifier) is "Transient", with enough detections, plus which of them ALeRCE itself
   ranks as most likely a TDE (an independent second opinion).
2. ``tns_labels``: matches the pool to the local TNS file by ZTF internal name, so pool
   objects classified on TNS but absent from our training set form an honest test set.
3. ``final_model`` / ``score_pool``: one LightGBM trained on the full labelled set (median of
   the per-fold Optuna settings) scores every pool object.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

POOL_CLASSIFIER = "lc_classifier_BHRF_forced_phot_top"
TDE_CLASSIFIER = "lc_classifier_BHRF_forced_phot"
ZTF_ID_RE = re.compile(r"ZTF\d{2}[a-z]{7}")


def _paged(client, page_size: int = 1000, **query) -> pd.DataFrame:
    """All pages of an ALeRCE object query."""
    frames, page = [], 1
    while True:
        r = client.query_objects(page=page, page_size=page_size, format="pandas", **query)
        if r is None or len(r) == 0:
            break
        frames.append(r)
        log.info("ALeRCE %s %s: page %d (%d objects so far)", query.get("classifier"), query.get("class_name"),
                 page, sum(len(f) for f in frames))
        if len(r) < page_size:
            break
        page += 1
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_pool(out: Path, min_ndet: int = 10, client=None) -> pd.DataFrame:
    """ALeRCE 'Transient' objects with >= ``min_ndet`` detections; ``alerce_top_tde`` marks the
    ones whose most likely class in the full BHRF classifier is TDE."""
    if out.exists():
        return pd.read_parquet(out)
    if client is None:
        from alerce.core import Alerce
        client = Alerce()
    pool = _paged(client, classifier=POOL_CLASSIFIER, class_name="Transient", ndet=[min_ndet, 10 ** 6])
    tde = _paged(client, classifier=TDE_CLASSIFIER, class_name="TDE", ndet=[min_ndet, 10 ** 6])
    pool = pool.drop_duplicates("oid")
    pool = pool.assign(transient_prob=pool["probability"],
                       alerce_top_tde=pool["oid"].isin(set(tde["oid"])),
                       alerce_tde_prob=pool["oid"].map(tde.set_index("oid")["probability"]) if len(tde) else np.nan)
    keep = ["oid", "meanra", "meandec", "ndet", "firstmjd", "lastmjd", "transient_prob",
            "alerce_top_tde", "alerce_tde_prob"]
    pool = pool[keep].rename(columns={"meanra": "ra", "meandec": "dec"})
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(out, index=False)
    log.info("Pool: %d transients, %d topped as TDE by ALeRCE", len(pool), int(pool["alerce_top_tde"].sum()))
    return pool


def tns_labels(pool: pd.DataFrame, tns_csv: Path) -> pd.DataFrame:
    """TNS classification (if any) for each pool object, matched by ZTF internal name."""
    with open(tns_csv, encoding="utf-8") as f:
        first = f.readline()
    tns = pd.read_csv(tns_csv, skiprows=0 if "objid" in first else 1, low_memory=False,
                      usecols=["name_prefix", "name", "type", "internal_names"])
    tns = tns[tns["type"].notna() & (tns["type"].astype(str).str.strip() != "")]
    rows = []
    for r in tns.itertuples(index=False):
        for z in ZTF_ID_RE.findall(str(r.internal_names)):
            rows.append((z, f"{r.name_prefix} {r.name}", str(r.type).strip()))
    m = pd.DataFrame(rows, columns=["oid", "tns_name", "tns_type"]).drop_duplicates("oid")
    return pool[["oid"]].merge(m, on="oid", how="left")


def _vizier_nearest(df: pd.DataFrame, catalog: str, cols: list[str], radius_arcsec: float,
                    cache: Path, chunk: int = 2000) -> pd.DataFrame:
    """Nearest ``catalog`` row within ``radius_arcsec`` of each (oid, ra, dec), batched, cached."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    cache.mkdir(parents=True, exist_ok=True)
    src = df[["oid", "ra", "dec"]].dropna().drop_duplicates("oid").reset_index(drop=True)
    hits = []
    for start in range(0, len(src), chunk):
        part = src.iloc[start:start + chunk]
        f = cache / f"{catalog.replace('/', '_')}_{len(src)}_{start:06d}_{radius_arcsec:g}.parquet"
        if f.exists():
            t = pd.read_parquet(f)
        else:
            log.info("VizieR %s: positions %d-%d of %d", catalog, start, start + len(part), len(src))
            res = Vizier(columns=cols + ["_q"], row_limit=-1, timeout=600).query_region(
                SkyCoord(part["ra"].to_numpy(), part["dec"].to_numpy(), unit="deg"),
                radius=radius_arcsec * u.arcsec, catalog=catalog)
            t = res[0].to_pandas() if len(res) else pd.DataFrame(columns=cols + ["_q"])
            t.to_parquet(f, index=False)
        if len(t):
            t = t.assign(oid=part["oid"].to_numpy()[t["_q"].to_numpy(int) - 1])
            hits.append(t)
    return pd.concat(hits).drop_duplicates("oid") if hits else pd.DataFrame(columns=["oid"] + cols)


def agn_flags(df: pd.DataFrame, cache: Path, wise_agn_colour: float = 0.8) -> pd.DataFrame:
    """Known-AGN evidence per object: a Milliquas quasar/AGN within 2" (VII/294), or AllWISE
    W1 - W2 >= 0.8 with S/N >= 5 in both bands within 3" (Stern et al. 2012). AGN flares are
    nuclear, blue and slow like TDEs, and BTS (our training set) contains almost none."""
    mq = _vizier_nearest(df, "VII/294/catalog", ["Name", "Type"], 2.0, cache)
    mq = mq[mq["Type"].astype(str).str.strip().str[:1].isin(list("QABKN"))] if len(mq) else mq
    w = _vizier_nearest(df, "II/328/allwise", ["W1mag", "W2mag", "snr1", "snr2"], 3.0, cache)
    out = df[["oid"]].copy()
    out["milliquas"] = out["oid"].isin(set(mq["oid"]))
    if len(w):
        w = w.assign(w1_w2=pd.to_numeric(w["W1mag"], errors="coerce") - pd.to_numeric(w["W2mag"], errors="coerce"),
                     snr_ok=(pd.to_numeric(w["snr1"], errors="coerce") >= 5) & (pd.to_numeric(w["snr2"], errors="coerce") >= 5))
        out = out.merge(w[["oid", "w1_w2", "snr_ok"]], on="oid", how="left")
    else:
        out["w1_w2"], out["snr_ok"] = np.nan, False
    out["wise_agn"] = (out["w1_w2"] >= wise_agn_colour) & out["snr_ok"].fillna(False).astype(bool)
    out["known_agn"] = out["milliquas"] | out["wise_agn"]
    return out.drop(columns="snr_ok")


def median_params(best_params_json: Path) -> dict:
    """Median of the per-fold Optuna picks (the learning curve showed tuning adds little)."""
    picks = json.loads(Path(best_params_json).read_text())["params"]
    return {k: (int(np.median([p[k] for p in picks])) if isinstance(picks[0][k], int)
                else float(np.median([p[k] for p in picks]))) for k in picks[0]}


def featurize(oids, lightcurves: dict, feature_kwargs: dict, min_detections: int = 6) -> pd.DataFrame:
    """Same features and quality gates as training (at least ``min_detections`` points in the
    flare, at least one band fitted). No magnitude cut: candidates are fainter than BTS, and
    peak brightness carried no weight in the trained model."""
    from .features import FEATURE_COLUMNS, extract_features

    rows = []
    for oid in oids:
        lc = lightcurves.get(oid)
        if lc is None or lc.empty:
            continue
        f, _ = extract_features(lc, **feature_kwargs)
        rows.append({"oid": oid, **f})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["oid", "n_det", *FEATURE_COLUMNS])
    ok = (df["n_det"] >= min_detections) & df[["g_peak_mag", "r_peak_mag"]].notna().any(axis=1)
    return df[ok].reset_index(drop=True)


def final_model(data, params: dict, seed: int = 42):
    """LightGBM on the full labelled set, class-weighted like the CV models."""
    import lightgbm as lgb

    from .models import pos_weight
    m = lgb.LGBMClassifier(**params, subsample_freq=1, scale_pos_weight=pos_weight(data.y),
                           random_state=seed, verbose=-1)
    return m.fit(data.X, data.y)
