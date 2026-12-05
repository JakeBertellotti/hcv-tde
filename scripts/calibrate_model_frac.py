r"""Choose the template-mismatch fraction (hcv_tde.sparse model_frac) on real held-out data.

    .\.venv\Scripts\python.exe -W ignore scripts\calibrate_model_frac.py

Two real test sets, scored with the UV-aware library at each model_frac in GRID:
  swift  held-out Swift TDEs / SNe as 1-2 two-filter visits (scripts/uv_eval.py draws; UV curves from the other half)
  ztf    real ZTF sparse draws (k = 2, 5) of the sparse_real_eval.py objects, own template excluded (half split)
Metrics for p = sigmoid(lnB_TDE_vs_rest): AUC; balanced log-loss (TDE and SN weighted equally; lower = better
calibrated); share of draws with |lnB| > 5 and how many of those are wrong.  Writes data/sparse/model_frac.csv.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from hcv_tde import sparse as sb, uvcolour as uvc   # noqa: E402
import run_sparse_hcv as rsh                        # noqa: E402
import sparse_real_eval as sre                      # noqa: E402
import uv_eval as ue                                # noqa: E402

GRID = (0.0, 0.1, 0.2, 0.3, 0.5)


def metrics(y, lnb):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); lnb = np.asarray(lnb, float)
    p = np.clip(1 / (1 + np.exp(-lnb)), 1e-12, 1 - 1e-12)
    ll = -np.where(y == 1, np.log(p), np.log(1 - p))
    big = np.abs(lnb) > 5
    wrong = big & ((lnb > 0) != (y == 1))
    return dict(auc=roc_auc_score(y, lnb), logloss_bal=0.5 * (ll[y == 1].mean() + ll[y == 0].mean()),
                frac_abs_gt5=big.mean(), wrong_among_gt5=wrong.sum() / max(big.sum(), 1), n=len(y))


def swift_jobs(lib_base):
    from astropy.cosmology import Planck18
    dep = pd.read_parquet(REPO / "data" / "uvot" / "uv_departures.parquet")
    sw = pd.read_parquet(REPO / "data" / "uvot" / "swift_photometry.parquet")
    libs = {h: sb.TemplateLibrary(uvc.attach(lib_base, uvc.build_curves(dep[dep.name.map(ue.half) != h]), seed=h)) for h in (0, 1)}
    rng = np.random.default_rng(3)
    test = list(sw[sw.cls == "TDE"].name.unique())
    for c, n in {"SNIa": 120, "SNII": 90, "OtherSN": 90}.items():
        nm = sw[sw.cls == c].name.unique()
        test += list(rng.choice(nm, min(n, len(nm)), replace=False))
    jobs = []
    for nm in test:
        for pr, k, j, t, m, e, f, z in ue.draws(sw[sw.name == nm]):
            if k <= 2 and j == 0:
                jobs.append(dict(set="swift", name=nm, cls=sw[sw.name == nm].cls.iloc[0], k=k, pair=pr, t=t, m=m, e=e, f=f,
                                 z=z, dist=Planck18.luminosity_distance(z).value, lib=libs[ue.half(nm)], lam=ue.PIVNM.get))
    return jobs


def ztf_jobs(lib_base):
    from astropy.cosmology import Planck18
    ev = pd.read_parquet(REPO / "data" / "sparse" / "real_eval_ztf.parquet")
    dist = sre.tns_distance_mpc()
    zg = np.linspace(0.001, 1.2, 3000); dlg = Planck18.luminosity_distance(zg).value
    hh = lambda o: zlib.crc32(o.encode()) % 2
    curves = uvc.build_curves(pd.read_parquet(REPO / "data" / "uvot" / "uv_departures.parquet"))
    libs = {h: sb.TemplateLibrary(uvc.attach({c: [tp for tp in v if hh(tp.base.oid if hasattr(tp, "base") else tp.oid) != h]
                                              for c, v in lib_base.items()}, curves, seed=h)) for h in (0, 1)}
    o = ev.drop_duplicates("oid")[["oid", "cls"]]
    o = o[o.oid.map(dist).notna()]
    pick = pd.concat([o[o.cls == "TDE"]] + [o[o.cls == c].sample(min(100, (o.cls == c).sum()), random_state=1)
                                           for c in ("SNIa", "SNII", "OtherSN")])
    root = REPO / "ztf" / "data" / "cache" / "lightcurves"
    jobs = []
    for oid, c in zip(pick.oid, pick.cls):
        p = root / f"{oid}.parquet"
        if not p.exists():
            continue
        for k, j, t, m, e, f in sre.sparse_draws(pd.read_parquet(p), np.random.default_rng(zlib.crc32(oid.encode()))):
            if j == 0 and k in (2, 5):
                d = dist[oid]
                jobs.append(dict(set="ztf", name=oid, cls=c, k=k, pair="g/r", t=t, m=m, e=e, f=f,
                                 z=float(np.interp(d, dlg, zg)), dist=d, lib=libs[hh(oid)], lam=sre.lam_of))
    return jobs


def main(n_jobs=16):
    base = rsh.library().templates
    jobs = swift_jobs(base) + ztf_jobs(base)

    def run(jb):
        row = {k: jb[k] for k in ("set", "name", "cls", "k", "pair")}
        for fr in GRID:
            r = sb.score(jb["t"], jb["m"], jb["e"], jb["f"], jb["lib"], jb["lam"], free_offset=False, z=jb["z"],
                         dist_mpc=jb["dist"], model_frac=fr, **rsh.KW)
            row[f"lnB_{fr}"] = r["lnB_TDE_vs_rest"]
        return row
    ev = pd.DataFrame(Parallel(n_jobs=n_jobs, backend="threading")(delayed(run)(j) for j in jobs))
    ev.to_parquet(REPO / "data" / "sparse" / "model_frac_draws.parquet", index=False)
    ev["y"] = (ev.cls == "TDE").astype(int)
    out = []
    for (s, k), g in ev.groupby(["set", "k"]):
        for fr in GRID:
            out.append(dict(set=s, k=k, model_frac=fr, **metrics(g.y, g[f"lnB_{fr}"])))
    out = pd.DataFrame(out)
    out.to_csv(REPO / "data" / "sparse" / "model_frac.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out, ev


if __name__ == "__main__":
    main()
