r"""Does a separate superluminous-SN class help?  Real held-out ZTF and Swift objects, model_frac 0.2.

    .\.venv\Scripts\python.exe -W ignore scripts\eval_slsn.py

Libraries: run_sparse_hcv.library(slsn=False) (SLSNe inside OtherSN) vs library(slsn=True) (own class + luminosity
prior LUMINOSITY_PRIOR_SLSN), both UV-aware (Swift UV curves of the other half) and with own templates excluded.
Test objects: all TDEs, random SNe Ia / II / other, and all SLSNe (ZTF: TNS/BTS type SLSN-*, Swift: SOUSA SLSN).
Reports AUC (TDE vs all SNe), balanced log-loss, and the share of SLSNe / other SNe called TDE at the 2% threshold
of each library.  Writes data/sparse/slsn_eval.csv.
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
from calibrate_model_frac import metrics            # noqa: E402

FRAC = 0.2


def libs_for(base, prior, dep, half_of):
    out = {}
    for h in (0, 1):
        tp = {c: [t for t in v if half_of(t.oid) != h] for c, v in base.items()}
        out[h] = sb.TemplateLibrary(uvc.attach(tp, uvc.build_curves(dep[dep.name.map(ue.half) != h]), seed=h), lum_prior=prior)
    return out


def main(n_jobs=16):
    from astropy.cosmology import Planck18
    dep = pd.read_parquet(REPO / "data" / "uvot" / "uv_departures.parquet")
    sw = pd.read_parquet(REPO / "data" / "uvot" / "swift_photometry.parquet")
    ft = pd.read_parquet(REPO / "ztf" / "data" / "work" / "features.parquet")
    zt = ft.bts_type.where(ft.bts_type.notna(), ft.tns_type).astype(str)
    slsn_oids = set(ft.oid[zt.str.upper().str.startswith("SLSN")])
    hh = lambda o: zlib.crc32(o.encode()) % 2
    norm = lambda s: str(s).replace(" ", "").replace("SN", "").replace("AT", "").upper()
    names = {norm(n) for n in sw.name.unique()}
    clash = {o for o, n in zip(ft.oid, ft.iau_name) if pd.notna(n) and norm(n) in names}
    libs = {}
    for flag in (False, True):
        base = {c: [t for t in v if t.oid not in clash] for c, v in rsh.library(slsn=flag).templates.items()}
        libs[flag] = libs_for(base, sb.LUMINOSITY_PRIOR_SLSN if flag else None, dep, hh)
    # test objects
    jobs = []
    rng = np.random.default_rng(5)
    test = list(sw[sw.cls == "TDE"].name.unique()) + list(sw[sw.cls == "SLSN"].name.unique())
    for c, n in {"SNIa": 100, "SNII": 70, "OtherSN": 70}.items():
        nm = sw[sw.cls == c].name.unique()
        test += list(rng.choice(nm, min(n, len(nm)), replace=False))
    for nm in test:
        g = sw[sw.name == nm]
        for pr, k, j, t, m, e, f, z in ue.draws(g):
            if k <= 2 and j == 0:
                jobs.append(dict(set="swift", name=nm, cls=g.cls.iloc[0], k=k, t=t, m=m, e=e, f=f, z=z,
                                 dist=Planck18.luminosity_distance(z).value, half=ue.half(nm), lam=ue.PIVNM.get))
    ev = pd.read_parquet(REPO / "data" / "sparse" / "real_eval_ztf.parquet")
    dist = sre.tns_distance_mpc()
    zg = np.linspace(0.001, 1.2, 3000); dlg = Planck18.luminosity_distance(zg).value
    o = ev.drop_duplicates("oid")[["oid", "cls"]]
    o = o[o.oid.map(dist).notna()]
    o["cls"] = np.where(o.oid.isin(slsn_oids), "SLSN", o.cls)
    extra = pd.DataFrame({"oid": sorted(slsn_oids - set(o.oid)), "cls": "SLSN"})
    extra = extra[extra.oid.map(dist).notna()]
    o = pd.concat([o, extra])
    pick = pd.concat([o[o.cls.isin(["TDE", "SLSN"])]] + [o[o.cls == c].sample(min(100, (o.cls == c).sum()), random_state=1)
                                                        for c in ("SNIa", "SNII", "OtherSN")])
    root = REPO / "ztf" / "data" / "cache" / "lightcurves"
    for oid, c in zip(pick.oid, pick.cls):
        p = root / f"{oid}.parquet"
        if not p.exists():
            continue
        for k, j, t, m, e, f in sre.sparse_draws(pd.read_parquet(p), np.random.default_rng(zlib.crc32(oid.encode()))):
            if j == 0 and k in (2, 5):
                d = dist[oid]
                jobs.append(dict(set="ztf", name=oid, cls=c, k=k, t=t, m=m, e=e, f=f, z=float(np.interp(d, dlg, zg)),
                                 dist=d, half=hh(oid), lam=sre.lam_of))

    def run(jb):
        row = {k: jb[k] for k in ("set", "name", "cls", "k")}
        for flag in (False, True):
            r = sb.score(jb["t"], jb["m"], jb["e"], jb["f"], libs[flag][jb["half"]], jb["lam"], free_offset=False,
                         z=jb["z"], dist_mpc=jb["dist"], model_frac=FRAC, **rsh.KW)
            row["lnB_slsn" if flag else "lnB_base"] = r["lnB_TDE_vs_rest"]
        return row
    res = pd.DataFrame(Parallel(n_jobs=n_jobs, backend="threading")(delayed(run)(j) for j in jobs))
    res.to_parquet(REPO / "data" / "sparse" / "slsn_eval_draws.parquet", index=False)
    res["y"] = (res.cls == "TDE").astype(int)
    out = []
    for (s, k), g in res.groupby(["set", "k"]):
        for col in ("lnB_base", "lnB_slsn"):
            thr = np.quantile(g[g.y == 0][col], 0.98)
            out.append(dict(set=s, k=k, library=col[4:], **metrics(g.y, g[col]),
                            slsn_called_tde=(g[g.cls == "SLSN"][col] > thr).mean(),
                            other_sn_called_tde=(g[(g.y == 0) & (g.cls != "SLSN")][col] > thr).mean(),
                            tde_recovered=(g[g.y == 1][col] > thr).mean(), n_slsn=int((g.cls == "SLSN").sum())))
    out = pd.DataFrame(out)
    out.to_csv(REPO / "data" / "sparse" / "slsn_eval.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out, res


if __name__ == "__main__":
    main()
