"""Validate hcv_tde.sparse on REAL data only (no simulated photometry).

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\sparse_real_eval.py [n_jobs]

1. Real sparse ZTF transients.  For every spectroscopically classified ZTF TDE and a random set of
   SNe Ia / II / other SNe, keep k = 2, 3, 5 or 8 of the object's own real ZTF detections (g and r,
   real magnitudes and errors, random epochs within -50..+400 d of peak) and score them.  Objects are
   split in two halves; each half is scored with a template library built only from the other half,
   so no object is ever compared with its own template.
   Metric: ROC AUC of lnB_TDE_vs_rest for TDE vs SN, and the share of TDEs with lnB_TDE_vs_rest > 0.
   Each subsample is scored three ways:
     free     free per-filter baseline (what the HCV run uses: host level unknown)
     known    baseline fixed at zero (correct for ZTF difference photometry)
     known_d  known baseline + host distance from the object's TNS redshift (luminosity prior)
   (There is no pre-flare baseline in ZTF detections, so flare-vs-null evidence is not reported.)
2. Real HCV negatives.  Catalogued HCV sources (data/real_labels.csv: VSX variables, Milliquas AGN,
   Asiago SNe) are looked up in data/sparse/hcv_sparse_scores.parquet: the share flagged as a
   TDE-preferred flare is the real false-alarm rate.  Run scripts/run_sparse_hcv.py first.

Writes data/sparse/real_eval_ztf.parquet, data/sparse/real_eval_summary.json.
"""
import json
import sys
import zlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "sparse"
sys.path.insert(0, str(REPO / "src"))
from hcv_tde import config, transfer
from hcv_tde import sparse as sb
from hcv_tde.lightcurve import filter_wavelength_nm

ZTF_LAM = {"ZTF_g": 477.0, "ZTF_r": 623.0}
KW = dict(t0_step=3.0, n_amp=32)                   # same grids as run_sparse_hcv.py
CAP = {"TDE": 10**6, "SNIa": 100, "SNII": 100, "OtherSN": 60}
N_SN = {"SNIa": 150, "SNII": 100, "OtherSN": 50}    # real SNe drawn as test objects
KS = (2, 3, 5, 8)
DRAWS = 2                                          # random subsamples per object and k
FLARE_THR = 3.29                                   # lnB_flare_vs_null at 1% false alarms (sparse_eval.py)


def lam_of(name):
    return ZTF_LAM.get(name) or filter_wavelength_nm(name)


def labelled_objects():
    tc = config.TransferConfig(ztf_root=REPO / "ztf" / "data")
    table = pd.read_parquet(Path(tc.ztf_root) / "work" / "features.parquet")
    zt = table["bts_type"].where(table["bts_type"].notna(), table["tns_type"])
    table = table.assign(cls=[transfer.hcv_class(t, bool(d)) for t, d in zip(zt, table["is_tde"])])
    return table[table.cls.isin(tc.classes)][["oid", "cls"]], tc


def load_template(root, oid, cls, tc):
    try:
        return transfer._load_one(root, oid, cls, tc)
    except Exception:
        return None


def sparse_draws(lc, rng):
    """k random real detections from the flare window, for each k in KS (DRAWS times)."""
    lc = lc[(lc.isdiffpos > 0) & lc.mag.notna() & lc.mag_err.notna() & lc.band.isin(["g", "r"])
            & (lc.mag_err > 0) & (lc.mag_err <= 0.5)]
    if len(lc) < max(KS):
        return []
    t_pk = lc.loc[lc.flux.idxmax(), "mjd"]
    lc = lc[(lc.mjd >= t_pk - 50) & (lc.mjd <= t_pk + 400)]
    out = []
    for k in KS:
        if len(lc) < k:
            continue
        for j in range(DRAWS):
            s = lc.iloc[np.sort(rng.choice(len(lc), k, replace=False))]
            out.append((k, j, s.mjd.to_numpy(), s.mag.to_numpy(), s.mag_err.to_numpy(),
                        ("ZTF_" + s.band).to_numpy()))
    return out


MODES = ("free", "known", "known_d")


def tns_distance_mpc():
    """Luminosity distance (Mpc, Planck18) per ZTF object from TNS redshifts."""
    from astropy.cosmology import Planck18
    tns = pd.read_csv(REPO / "ztf" / "data" / "tns_public_objects.csv", skiprows=1,
                      usecols=["redshift", "internal_names"], low_memory=False).dropna()
    ex = tns.internal_names.str.extractall(r"(ZTF\d{2}[a-z]{7})")[0].reset_index(level=1, drop=True)
    z = pd.Series(tns.redshift.loc[ex.index].values, index=ex.values)
    z = z[~z.index.duplicated() & (z > 0.002) & (z < 1)]
    return dict(zip(z.index, Planck18.luminosity_distance(z.values).value))


def score_object(oid, cls, draws, lib, dist=None):
    rows = []
    for k, j, t, m, e, f in draws:
        row = dict(oid=oid, cls=cls, k=k, draw=j, span=float(np.ptp(t)), dist_mpc=dist)
        for mode in MODES:
            if mode == "known_d" and not dist:
                continue
            r = sb.score(t, m, e, f, lib, lam_of, free_offset=(mode == "free"),
                         dist_mpc=dist if mode == "known_d" else None, **KW)
            row.update({f"{q}_{mode}": v for q, v in r.items() if q.startswith(("lnB", "P_"))})
        rows.append(row)
    return rows


def main(n_jobs=14, seed=11):
    from sklearn.metrics import roc_auc_score
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    table, tc = labelled_objects()
    root = Path(tc.ztf_root)
    rng = np.random.default_rng(seed)

    # objects: all TDEs, random SNe; halves by object
    pick = [table[table.cls == "TDE"]]
    for c, n in N_SN.items():
        g = table[table.cls == c]
        pick.append(g.sample(min(n, len(g)), random_state=seed))
    test = pd.concat(pick, ignore_index=True)
    test["half"] = rng.integers(0, 2, len(test))

    # template libraries: half h scored by templates from objects NOT in half h (and not test objects of h)
    tpl_all = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(load_template)(root, o, c, tc) for o, c in zip(table.oid, table.cls))
    tpl_all = {t.oid: t for t in tpl_all if t is not None}
    half_of = dict(zip(test.oid, test.half))
    libs = []
    for h in (0, 1):
        r = np.random.default_rng(seed + h)
        lib = {}
        for c in CAP:
            # exclude every test object of half h; non-test objects are split at random between libraries
            pool = [t for o, t in tpl_all.items() if t.label == c and half_of.get(o, -1) != h
                    and (o in half_of or (zlib.crc32(o.encode()) % 2) != h)]
            lib[c] = pool if len(pool) <= CAP[c] else list(r.choice(np.array(pool, dtype=object), CAP[c], replace=False))
        libs.append(sb.TemplateLibrary(lib))
        print(f"library for half {h}: { {c: len(v) for c, v in lib.items()} }", flush=True)

    jobs = []
    for o, c, h in zip(test.oid, test.cls, test.half):
        p = root / "cache" / "lightcurves" / f"{o}.parquet"
        if p.exists():
            d = sparse_draws(pd.read_parquet(p), np.random.default_rng(zlib.crc32(o.encode())))
            if d:
                jobs.append((o, c, d, h))
    dist = tns_distance_mpc()
    out = Parallel(n_jobs=n_jobs, batch_size=1)(
        delayed(score_object)(o, c, d, libs[h], dist.get(o)) for o, c, d, h in jobs)
    ev = pd.DataFrame([r for o in out for r in o])
    ev.to_parquet(OUT / "real_eval_ztf.parquet", index=False)

    summary = {"n_objects": ev.groupby("cls").oid.nunique().to_dict(), "by_mode": {}}
    for mode in MODES:
        col = f"lnB_TDE_vs_rest_{mode}"
        res = {}
        for k, g in ev.dropna(subset=[col]).groupby("k"):
            y = g.cls == "TDE"
            res[int(k)] = dict(auc_tde_vs_sn=float(roc_auc_score(y, g[col])),
                               tde_preferred_rate_tde=float((g[y][col] > 0).mean()),
                               tde_preferred_rate_sn=float((g[~y][col] > 0).mean()),
                               n_tde=int(y.sum()), n_sn=int((~y).sum()))
        summary["by_mode"][mode] = res

    # real HCV negatives
    scores = OUT / "hcv_sparse_scores.parquet"
    lab = REPO / "data" / "real_labels.csv"
    if scores.exists() and lab.exists():
        s = pd.read_parquet(scores)
        labels = pd.read_csv(lab).drop_duplicates("match_id")
        m = labels.merge(s[["match_id", "lnB_flare_vs_null", "lnB_TDE_vs_rest"]], on="match_id", how="left")
        m["flagged"] = (m.lnB_flare_vs_null > FLARE_THR) & (m.lnB_TDE_vs_rest > 0)
        m["flare"] = m.lnB_flare_vs_null > FLARE_THR
        summary["hcv_labelled"] = {str(k): dict(n=int(len(g)), flare=int(g.flare.sum()), tde_flagged=int(g.flagged.sum()))
                                   for k, g in m.groupby("label")}
    (OUT / "real_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"{len(ev)} real sparse light curves scored in {time.time() - T0:.0f} s")
    return ev, summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
