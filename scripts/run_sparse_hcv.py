"""Score every HCV source with the sparse Bayesian flare model (hcv_tde.sparse).

    .\.venv\Scripts\python.exe -W ignore scripts\run_sparse_hcv.py [n_jobs]

Stage 1 (all sources with >= 2 good points, span >= 30 d and one point > 3 sigma and 0.1 mag above its
filter's median): TDE templates + damped random walk only.  Stage 2 (lnB_TDE_vs_null > 0): full class
comparison (TDE, SNIa, SNII, OtherSN, stochastic, constant), with and without the host distance.
Results are cached per chunk in data/sparse/chunks_*; re-running resumes.  Output:
data/sparse/hcv_sparse_scores.parquet (one row per stage-1 source; stage-2 columns NaN otherwise).
"""
import sys, os, time, logging
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
WS = REPO / "data" / "sparse"
WS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src"))
from hcv_tde import config, transfer
from hcv_tde.lightcurve import filter_wavelength_nm as lamf
from hcv_tde import sparse as sb

KW = dict(t0_step=3.0, n_amp=32)
MIN_SPAN_DAYS = 30.0   # shorter windows cannot reveal a TDE (see evaluation)


def library(seed=7, uv=False, slsn=False):
    """ZTF template library. ``uv=True`` attaches the measured rest-frame UV departures of real Swift objects
    (hcv_tde.uvcolour; data/uvot/uv_departures.parquet from scripts/uv_colours.py), which only matter below
    433 nm rest; use it together with score(..., z=host z).  ``slsn=True`` moves superluminous SNe (ZTF/TNS
    type SLSN-*) out of OtherSN into their own class 'SLSN' (needs sparse.LUMINOSITY_PRIOR['SLSN'])."""
    tc = config.TransferConfig(ztf_root=REPO / "ztf" / "data")
    root = Path(tc.ztf_root)
    table = pd.read_parquet(root / "work" / "features.parquet")
    zt = table["bts_type"].where(table["bts_type"].notna(), table["tns_type"])
    table = table.assign(cls=[transfer.hcv_class(t, bool(d)) for t, d in zip(zt, table["is_tde"])])
    classes = list(tc.classes)
    if slsn:
        table.loc[zt.astype(str).str.upper().str.startswith("SLSN") & table.cls.notna(), "cls"] = "SLSN"
        classes.append("SLSN")
    table = table[table.cls.isin(classes)]
    rng = np.random.default_rng(seed)
    cap = {"TDE": 10**6, "SNIa": 100, "SNII": 100, "OtherSN": 60, "SLSN": 80}
    lib = {}
    for c, g in table.groupby("cls"):
        oids = g.oid.to_numpy()
        oids = oids if len(oids) <= 3 * cap[c] else rng.choice(oids, 3 * cap[c], replace=False)
        tp = []
        for o in oids:
            try:
                t = transfer._load_one(root, o, c, tc)
            except Exception:
                t = None
            if t is not None:
                tp.append(t)
        lib[c] = tp if len(tp) <= cap[c] else list(rng.choice(np.array(tp, dtype=object), cap[c], replace=False))
    if uv:
        from hcv_tde import uvcolour
        curves = uvcolour.build_curves(pd.read_parquet(REPO / "data" / "uvot" / "uv_departures.parquet"))
        lib = uvcolour.attach(lib, curves, seed=0)
    return sb.TemplateLibrary(lib, lum_prior=sb.LUMINOSITY_PRIOR_SLSN if slsn else None)


def stage1_batch(batch, lib):
    """Cheap pass: TDE templates + DRW only. lnB_TDE_vs_null > 0 sends a source to stage 2."""
    out = []
    for mid, t, m, e, f, dist in batch:
        r = {"match_id": mid, "n_points": len(t), "span": float(np.ptp(t))}
        try:
            d = sb.to_flux(t, m, e, f, lamf)
            st = sb.stochastic_log_bf(d)
            tde, info = sb.flare_log_bf(d, lib, "TDE", None, **KW)
            r.update(lnB_Stochastic=st, lnB_TDE=tde,
                     lnB_TDE_vs_null=float(tde - np.logaddexp(0.0, st) + np.log(2)))
        except Exception as ex:
            r["error"] = repr(ex)[:200]
        out.append(r)
    return out


def full_batch(batch, lib):
    out = []
    for mid, t, m, e, f, dist in batch:
        r = {"match_id": mid}
        try:
            r.update(sb.score(t, m, e, f, lib, lamf, **KW))
            if dist is not None and np.isfinite(dist) and dist > 0:
                s1 = sb.score(t, m, e, f, lib, lamf, dist_mpc=dist, **KW)
                r.update({k + "_d": v for k, v in s1.items() if k.startswith(("lnB", "P_"))})
        except Exception as ex:
            r["error"] = repr(ex)[:200]
        out.append(r)
    return out


def run_chunked(fn, items, lib, tag, n_jobs, chunk=2000):
    outdir = WS / f"chunks_{tag}"
    outdir.mkdir(exist_ok=True)
    parts = []
    for c0 in range(0, len(items), chunk):
        p = outdir / f"{c0:06d}.parquet"
        if not p.exists():
            sub = items[c0:c0 + chunk]
            B = [sub[i:i + 4] for i in range(0, len(sub), 4)]
            out = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(fn)(b, lib) for b in B)
            pd.DataFrame([r for o in out for r in o]).to_parquet(p, index=False)
            print(f"{tag}: {min(c0 + chunk, len(items))}/{len(items)} at {time.time() - T0:.0f} s", flush=True)
        parts.append(pd.read_parquet(p))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    T0 = time.time()
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.mag_err <= 0.5]
    fv = pd.read_parquet(REPO / "data" / "funnel_verdicts.parquet")
    dist = fv.set_index("match_id")["dist_mpc"]
    lib = library()
    print({c: len(v) for c, v in lib.templates.items()}, flush=True)
    items, n_short, n_screen = [], 0, 0
    for mid, d in lc.groupby("match_id", sort=True):
        t, m, e, f = d.mjd.to_numpy(), d.mag.to_numpy(), d.mag_err.to_numpy(), d["filter"].to_numpy().astype(str)
        if len(t) < 2 or np.ptp(t) < MIN_SPAN_DAYS:
            n_short += 1
            continue
        if not sb.has_excess(t, m, e, f):
            n_screen += 1
            continue
        items.append((mid, t, m, e, f, dist.get(mid, np.nan)))
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.permutation(len(items))]          # load balance across chunks
    print(f"span < {MIN_SPAN_DAYS:g} d or < 2 pts: {n_short}; no excess: {n_screen}; stage 1: {len(items)}", flush=True)
    s1 = run_chunked(stage1_batch, items, lib, "stage1", n_jobs)
    s1.to_parquet(WS / "hcv_sparse_stage1.parquet", index=False)
    keep = set(s1.loc[s1.lnB_TDE_vs_null > 0, "match_id"])
    items2 = [it for it in items if it[0] in keep]
    print(f"stage 2: {len(items2)} sources with lnB_TDE_vs_null > 0", flush=True)
    s2 = run_chunked(full_batch, items2, lib, "stage2", n_jobs, chunk=1000)
    res = s1.merge(s2.drop(columns=[c for c in ("lnB_Stochastic", "lnB_TDE", "n_points") if c in s2]),
                   on="match_id", how="left")
    res.to_parquet(WS / "hcv_sparse_scores.parquet", index=False)
    print(f"done: {len(res)} scored in {time.time() - T0:.0f} s", flush=True)
