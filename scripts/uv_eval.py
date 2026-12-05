r"""Real-data test of the UV temperature term: held-out Swift TDEs and SNe sampled like sparse HST visits.

    .\.venv\Scripts\python.exe -W ignore scripts\uv_eval.py          (run scripts\uv_colours.py first)

Test objects: all manyTDE TDEs with UVOT data plus random SOUSA SNe (120 Ia, 90 II, 90 other); each draw takes
k = 1, 2, 3 random visits within -20..+100 rest days of peak, each visit giving two same-visit UVOT filters
(UVW1+U or U+B: roughly what HST optical filters see at z ~ 1).  Scored with hcv_tde.sparse (difference
photometry, host z, with / without TNS-like distance) using the ZTF template library
  bb  blackbody colours only (previous behaviour)
  uv  + measured UV departures (hcv_tde.uvcolour), curves taken ONLY from Swift objects in the other half.
ZTF templates of the test objects themselves (matched by IAU name) are removed from both libraries.
Writes data/uvot/uv_eval_draws.parquet, data/uvot/uv_eval_auc.csv.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "uvot"
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from hcv_tde import sparse as sb, uvcolour as uvc   # noqa: E402
import run_sparse_hcv as rsh                        # noqa: E402

PIVNM = {"UVW2": 203.0, "UVM2": 223.1, "UVW1": 263.4, "U": 346.5, "B": 432.9, "V": 540.2}
PAIRS = [("UVW1", "U"), ("U", "B")]


def half(name):
    return zlib.crc32(name.encode()) % 2


def draws(g):
    out = []
    z = float(g.z.iloc[0]) if pd.notna(g.z.iloc[0]) else 0.01
    g = g[((g.mjd - g.tpk) / (1 + z) > -20) & ((g.mjd - g.tpk) / (1 + z) < 100)].assign(v=lambda x: np.round(x.mjd / 0.5))
    rng = np.random.default_rng(zlib.crc32(g.name.iloc[0].encode()) if len(g) else 0)
    for pr in PAIRS:
        vis = [e for _, e in g.groupby("v") if set(pr) <= set(e.filt)]
        for k in (1, 2, 3):
            if len(vis) < k:
                continue
            for j in range(2):
                sel = [vis[i] for i in np.sort(rng.choice(len(vis), k, replace=False))]
                pts = pd.concat([e[e.filt.isin(pr)].drop_duplicates("filt") for e in sel])
                out.append((pr[0] + "+" + pr[1], k, j, pts.mjd.values, pts.mag.values, pts.err.values, pts.filt.values, z))
    return out


def main(n_jobs=16):
    from astropy.cosmology import Planck18
    from sklearn.metrics import roc_auc_score
    dep = pd.read_parquet(OUT / "uv_departures.parquet")
    sw = pd.read_parquet(OUT / "swift_photometry.parquet")
    lib = rsh.library()
    ft = pd.read_parquet(REPO / "ztf" / "data" / "work" / "features.parquet")[["oid", "iau_name"]]
    norm = lambda s: str(s).replace(" ", "").replace("SN", "").replace("AT", "").upper()
    names = {norm(n) for n in sw.name.unique()}
    clash = {o for o, n in zip(ft.oid, ft.iau_name) if pd.notna(n) and norm(n) in names}
    base = {c: [tp for tp in v if tp.oid not in clash] for c, v in lib.templates.items()}
    lib_bb = sb.TemplateLibrary(base)
    lib_uv = {h: sb.TemplateLibrary(uvc.attach(base, uvc.build_curves(dep[dep.name.map(half) != h]), seed=h)) for h in (0, 1)}
    rng = np.random.default_rng(3)
    test = list(sw[sw.cls == "TDE"].name.unique())
    for c, n in {"SNIa": 120, "SNII": 90, "OtherSN": 90}.items():
        nm = sw[sw.cls == c].name.unique()
        test += list(rng.choice(nm, min(n, len(nm)), replace=False))
    jobs = [(nm, sw[sw.name == nm].cls.iloc[0]) + d for nm in test for d in draws(sw[sw.name == nm])]

    def run(job):
        nm, c, pr, k, j, t, m, e, f, z = job
        dist = Planck18.luminosity_distance(z).value
        row = dict(name=nm, cls=c, pair=pr, k=k, draw=j, z=z)
        for ln, lb in (("bb", lib_bb), ("uv", lib_uv[half(nm)])):
            for mode, dd in (("known", None), ("known_d", dist)):
                r = sb.score(t, m, e, f, lb, PIVNM.get, free_offset=False, z=z, dist_mpc=dd, **rsh.KW)
                row[f"lnB_{ln}_{mode}"] = r["lnB_TDE_vs_rest"]
        return row
    ev = pd.DataFrame(Parallel(n_jobs=n_jobs, backend="threading")(delayed(run)(j) for j in jobs))
    ev.to_parquet(OUT / "uv_eval_draws.parquet", index=False)
    ev["y"] = (ev.cls == "TDE").astype(int)
    res = []
    for (pr, k), g in ev.groupby(["pair", "k"]):
        for col in [c for c in ev.columns if c.startswith("lnB_")]:
            res.append(dict(pair=pr, k=k, score=col[4:], auc=roc_auc_score(g.y, g[col]),
                            tde_pref_TDE=(g[g.y == 1][col] > 0).mean(), tde_pref_SNIa=(g[g.cls == "SNIa"][col] > 0).mean(),
                            tde_pref_SN=(g[g.y == 0][col] > 0).mean(), n_tde=int(g.y.sum()), n_sn=int((1 - g.y).sum())))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "uv_eval_auc.csv", index=False)
    print(res.pivot_table(index=["pair", "score"], columns="k", values="auc").round(3).to_string())
    return ev, res


if __name__ == "__main__":
    main()
