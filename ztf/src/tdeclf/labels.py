"""Build the label table: ZTF Bright Transient Survey types + TNS-confirmed TDEs, plus
TNS-classified repeat variables as extra non-TDEs.

Output columns: oid, iau_name, ra, dec, bts_type, tns_type, source, is_tde.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ZTF_ID_RE = re.compile(r"ZTF\d{2}[a-z]{7}")
UNCLASSIFIED = {"", "-", "nan", "none", "unclassified", "unknown"}
REPEATER_TYPES = ("AGN", "QSO", "CV", "Varstar", "M dwarf")


def is_tde_type(t) -> bool:
    """BTS/TNS spell TDEs as TDE, TDE-H, TDE-He, TDE-H-He, TDE-featureless."""
    return isinstance(t, str) and t.strip().upper().startswith("TDE")


def parse_coord(value, is_ra: bool) -> float:
    """Degrees from either decimal degrees or sexagesimal (RA in hours)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    if ":" not in s and " " not in s:
        return float(s)
    parts = [float(p) for p in re.split(r"[:\s]+", s) if p]
    sign = -1.0 if s.startswith("-") else 1.0
    d, m, sec = (abs(parts[0]), *(parts[1:] + [0.0, 0.0])[:2])
    deg = sign * (d + m / 60 + sec / 3600)
    return deg * 15.0 if is_ra else deg


def angular_sep_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Haversine separation; inputs in degrees, broadcastable."""
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600


def _norm_iau(name) -> str | None:
    """'SN 2020abc' / 'AT2020abc' / '2020abc' -> '2020abc'."""
    if not isinstance(name, str):
        return None
    m = re.search(r"(\d{4}[a-z]+)", name.strip())
    return m.group(1) if m else None


def load_bts(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"ztfid", "ra", "dec", "type"}
    if missing := required - set(df.columns):
        raise ValueError(f"BTS CSV missing columns {missing}; got {list(df.columns)}")
    return pd.DataFrame({
        "oid": df["ztfid"].astype(str).str.strip(),
        "iau_name": df["iauid"].map(_norm_iau) if "iauid" in df else None,
        "ra": df["ra"].map(lambda v: parse_coord(v, is_ra=True)),
        "dec": df["dec"].map(lambda v: parse_coord(v, is_ra=False)),
        "bts_type": df["type"].astype(str).str.strip(),
    })


def load_tns(path: str | Path, tde_only: bool = True) -> pd.DataFrame:
    """TNS public objects CSV. The official dump has a timestamp line above the header."""
    with open(path, encoding="utf-8") as f:
        first = f.readline()
    df = pd.read_csv(path, skiprows=0 if "objid" in first or "name" in first else 1)
    df.columns = [c.strip().lower() for c in df.columns]
    if tde_only:
        df = df[df["type"].map(is_tde_type)]
    internal = df.get("internal_names", pd.Series("", index=df.index)).fillna("")
    return pd.DataFrame({
        "tns_name": df["name"].map(_norm_iau),
        "ra": df["ra"].map(lambda v: parse_coord(v, is_ra=True)),
        "dec": df["declination"].map(lambda v: parse_coord(v, is_ra=False)),
        "tns_type": df["type"].astype(str).str.strip(),
        "ztf_ids": internal.map(ZTF_ID_RE.findall),
    }).reset_index(drop=True)


def _match_tns_row(row, bts: pd.DataFrame, radius: float) -> int | None:
    """Index into bts for this TNS row: by ZTF ID, then IAU name, then position."""
    hits = bts.index[bts["oid"].isin(row.ztf_ids)]
    if len(hits):
        return int(hits[0])
    if row.tns_name:
        hits = bts.index[bts["iau_name"] == row.tns_name]
        if len(hits):
            return int(hits[0])
    sep = angular_sep_arcsec(row.ra, row.dec, bts["ra"].to_numpy(), bts["dec"].to_numpy())
    if len(sep) and np.nanmin(sep) <= radius:
        return int(bts.index[np.nanargmin(sep)])
    return None


def cone_search_oid(client, ra: float, dec: float, radius_arcsec: float) -> str | None:
    """Nearest ALeRCE object within radius, or None."""
    try:
        res = client.query_objects(ra=ra, dec=dec, radius=radius_arcsec, format="pandas")
    except Exception as e:  # network / API errors shouldn't kill label building
        log.warning("ALeRCE cone search failed at (%.5f, %.5f): %s", ra, dec, e)
        return None
    if res is None or len(res) == 0:
        return None
    sep = angular_sep_arcsec(ra, dec, res["meanra"].to_numpy(), res["meandec"].to_numpy())
    return str(res["oid"].iloc[int(np.argmin(sep))])


def build_labels(
    bts: pd.DataFrame,
    tns: pd.DataFrame,
    match_radius_arcsec: float = 2.0,
    conflict_policy: str = "tns",
    drop_unclassified: bool = True,
    alerce_client=None,
) -> pd.DataFrame:
    labels = bts.copy()
    labels["tns_type"] = None
    labels["source"] = "bts"
    labels["is_tde"] = labels["bts_type"].map(is_tde_type)

    new_rows, n_conflicts = [], 0
    for row in tns.itertuples(index=False):
        idx = _match_tns_row(row, labels, match_radius_arcsec)
        if idx is not None:
            labels.at[idx, "tns_type"] = row.tns_type
            labels.at[idx, "source"] = "bts+tns"
            bts_type = labels.at[idx, "bts_type"]
            bts_classified = str(bts_type).lower() not in UNCLASSIFIED
            if bts_classified and not is_tde_type(bts_type):
                n_conflicts += 1
                log.warning("Label conflict %s: BTS=%s TNS=%s (policy=%s)",
                            labels.at[idx, "oid"], bts_type, row.tns_type, conflict_policy)
                if conflict_policy == "bts":
                    continue
            labels.at[idx, "is_tde"] = True
            continue

        oid = row.ztf_ids[0] if row.ztf_ids else None
        if oid is None and alerce_client is not None:
            oid = cone_search_oid(alerce_client, row.ra, row.dec, match_radius_arcsec)
        if oid is None:
            log.warning("TNS TDE %s has no ZTF counterpart; skipping", row.tns_name)
            continue
        new_rows.append({"oid": oid, "iau_name": row.tns_name, "ra": row.ra, "dec": row.dec,
                         "bts_type": None, "tns_type": row.tns_type, "source": "tns",
                         "is_tde": True})

    if new_rows:
        labels = pd.concat([labels, pd.DataFrame(new_rows)], ignore_index=True)

    if drop_unclassified:
        unclassified = labels["bts_type"].astype(str).str.lower().isin(UNCLASSIFIED)
        labels = labels[~unclassified | labels["is_tde"]]

    labels = labels.drop_duplicates("oid", keep="first").reset_index(drop=True)
    labels["is_tde"] = labels["is_tde"].astype(bool)
    log.info("Labels: %d objects, %d TDEs (%d from TNS only), %d BTS/TNS conflicts",
             len(labels), labels["is_tde"].sum(), (labels["source"] == "tns").sum(), n_conflicts)
    return labels


def add_repeat_negatives(labels: pd.DataFrame, tns_all: pd.DataFrame,
                         types=REPEATER_TYPES) -> pd.DataFrame:
    """Append TNS-classified repeat variables (AGN, CVs, variable stars) as non-TDEs.

    BTS contains almost none, so without them the model never sees a light curve that
    flares more than once. Source 'tns_neg' is exempt from the dataset's magnitude cut
    (it applies to source 'tns' only). tns_all is load_tns(..., tde_only=False)."""
    rep = tns_all[tns_all["tns_type"].isin(types) & tns_all["ztf_ids"].map(len).gt(0)]
    new = pd.DataFrame({"oid": rep["ztf_ids"].str[0], "iau_name": rep["tns_name"], "ra": rep["ra"],
                        "dec": rep["dec"], "bts_type": None, "tns_type": rep["tns_type"],
                        "source": "tns_neg", "is_tde": False})
    new = new[~new["oid"].isin(labels["oid"])].drop_duplicates("oid")
    log.info("Repeat-variable negatives: %d added (%s)", len(new),
             new["tns_type"].value_counts().to_dict())
    return pd.concat([labels, new], ignore_index=True)
