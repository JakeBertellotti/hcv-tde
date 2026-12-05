"""Does non-shape evidence help tell TDEs from SNe with sparse data?  REAL ZTF data only.

    .\\.venv\\Scripts\\python.exe -W ignore scripts\\tde_evidence_eval.py

Uses the same objects and the same seeded sparse draws as scripts/sparse_real_eval.py (run that first:
it writes data/sparse/real_eval_ztf.parquet with the light-curve-shape score lnB_TDE_vs_rest_known).

A. Random-epoch draws (k = 2, 3, 5, 8 detections, as in sparse_real_eval.py), LightGBM, 5-fold CV grouped by
   object, feature sets: shape only; + host offset; + colour & fade; + luminosity; all.
B. HST-like draws: k = 1, 2, 3 "visits", each a g and an r point within 1 d (HST visits usually have 2 filters).
   Redshift-independent features, so the model can be transferred to HCV hosts at z~1:
     logT        blackbody temperature of the flare from its g-r colour at the TNS redshift
     fade_rest   r-band fade rate, mag / 100 rest-frame days (needs >= 2 visits)
     Mpk         peak absolute magnitude (TNS luminosity distance)
     offset_kpc  ZTF host offset (alert distnr, arcsec) converted to kpc
Writes data/sparse/tde_evidence_auc.csv.
"""
import sys
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.model_selection import GroupKFold
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import sparse_real_eval as sre                      # noqa: E402
import settle_candidates as sc                      # noqa: E402

ROOT = REPO / "ztf" / "data"

def feats(oid):
    p=ROOT/'cache'/'lightcurves'/f'{oid}.parquet'
    d=sre.sparse_draws(pd.read_parquet(p), np.random.default_rng(zlib.crc32(oid.encode())))
    rows=[]
    for k,j,t,m,e,f in d:
        g=f=='ZTF_g'; r=~g
        ri=np.flatnonzero(r); pr=[]
        for i in np.flatnonzero(g):
            if len(ri):
                jj=ri[np.argmin(np.abs(t[ri]-t[i]))]
                if abs(t[jj]-t[i])<=1.0: pr.append((t[i],m[i]-m[jj]))
        gr=np.array([q[1] for q in pr]); tp=np.array([q[0] for q in pr])
        sl=[np.polyfit(t[b],m[b],1)[0]*100 for b in (g,r) if b.sum()>=2 and np.ptp(t[b])>3]
        rows.append(dict(oid=oid,k=k,draw=j,n_pair=len(gr),gr_mean=gr.mean() if len(gr) else np.nan,
            gr_slope=np.polyfit(tp,gr,1)[0]*100 if len(gr)>=2 and np.ptp(tp)>5 else np.nan,
            both_bands=int(g.any() and r.any()),slope=np.mean(sl) if sl else np.nan,mmin=m.min()))
    return rows


def vfeats(oid):
    lc=pd.read_parquet(ROOT/'cache'/'lightcurves'/f'{oid}.parquet')
    lc=lc[(lc.isdiffpos>0)&lc.mag.notna()&lc.band.isin(['g','r'])&(lc.mag_err>0)&(lc.mag_err<=0.5)]
    if len(lc)<4: return []
    tpk=lc.loc[lc.flux.idxmax(),'mjd']; lc=lc[(lc.mjd>=tpk-50)&(lc.mjd<=tpk+400)]
    g=lc[lc.band=='g']; r=lc[lc.band=='r']; vis=[]
    for gi in g.itertuples():
        dt=np.abs(r.mjd.values-gi.mjd)
        if len(dt) and dt.min()<=1: vis.append((gi.mjd,gi.mag,r.mag.values[dt.argmin()]))
    vis=pd.DataFrame(vis,columns=['t','g','r']).drop_duplicates('t')
    rng=np.random.default_rng(zlib.crc32(oid.encode())+7); out=[]
    for k in (1,2,3):
        if len(vis)<k: continue
        for j in range(2):
            v=vis.iloc[np.sort(rng.choice(len(vis),k,replace=False))]; gr=(v.g-v.r).values
            sl=np.polyfit(v.t,v.r,1)[0]*100 if k>=2 and np.ptp(v.t)>3 else np.nan
            out.append(dict(oid=oid,kv=k,draw=j,gr_mean=gr.mean(),gr_slope=np.polyfit(v.t,gr,1)[0]*100 if k>=2 and np.ptp(v.t)>3 else np.nan,
                            slope=sl,mmin=v[['g','r']].values.min()))
    return out


def T_from_col(col,z,l1=4770.,l2=6230.):
    if not np.isfinite(col) or not np.isfinite(z): return np.nan
    a,b=l1/(1+z),l2/(1+z); lo,hi=sc.bb_colour(1e6,a,b),sc.bb_colour(1.5e3,a,b)
    if col<=lo: return 6.0
    if col>=hi: return np.log10(1.5e3)
    return np.log10(brentq(lambda T: sc.bb_colour(T,a,b)-col,1.5e3,1e6))


def cv_auc(df,cols,seed=0):
    p=np.full(len(df),np.nan); gkf=GroupKFold(5)
    for tr,te in gkf.split(df,df.y,df.oid):
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.9,verbose=-1,random_state=seed)
        m.fit(df.iloc[tr][cols+['k']],df.y.iloc[tr]); p[te]=m.predict_proba(df.iloc[te][cols+['k']])[:,1]
    return p


def main():
    from astropy.cosmology import Planck18
    from sklearn.metrics import roc_auc_score
    ev = pd.read_parquet(REPO / "data" / "sparse" / "real_eval_ztf.parquet")
    ft = pd.read_parquet(ROOT / "work" / "features.parquet")
    dist = sre.tns_distance_mpc()
    zg = np.linspace(0.001, 1.2, 3000)
    dlg, dag = Planck18.luminosity_distance(zg).value, Planck18.angular_diameter_distance(zg).value
    oids = ev.oid.unique()

    F = pd.DataFrame([r for o in Parallel(n_jobs=14)(delayed(feats)(o) for o in oids) for r in o])
    X = ev.merge(F, on=["oid", "k", "draw"], how="left").merge(ft[["oid", "host_offset"]], on="oid", how="left")
    X["y"] = (X.cls == "TDE").astype(int)
    X["dist"] = X.oid.map(dist)
    X["Mpk"] = X.mmin - 5 * np.log10(X.dist * 1e5)
    X["offset_kpc"] = X.host_offset * np.interp(X.dist, dlg, dag) * 1e3 / 206265
    shape = ["lnB_TDE_vs_rest_known"]
    rows = []
    for name, cols in {"shape only": shape, "shape + host offset (arcsec)": shape + ["host_offset"],
                       "shape + offset (kpc)": shape + ["offset_kpc"],
                       "shape + colour & fade": shape + ["gr_mean", "gr_slope", "slope"],
                       "shape + luminosity": shape + ["Mpk"],
                       "all evidence (offset kpc)": shape + ["offset_kpc", "gr_mean", "gr_slope", "slope", "Mpk"]}.items():
        p = cv_auc(X, cols)
        rows += [dict(sampling="random epochs", n=f"k={k}", features=name, auc=roc_auc_score(g.y, p[g.index]))
                 for k, g in X.groupby("k")]
    for k, g in X.groupby("k"):
        rows.append(dict(sampling="random epochs", n=f"k={k}", features="raw lnB (no training)",
                         auc=roc_auc_score(g.y, g.lnB_TDE_vs_rest_known)))

    V = pd.DataFrame([r for o in Parallel(n_jobs=14)(delayed(vfeats)(o) for o in oids) for r in o])
    V = V.merge(X.drop_duplicates("oid")[["oid", "y", "offset_kpc", "dist"]], on="oid").reset_index(drop=True)
    V["k"] = V.kv
    V["Mpk"] = V.mmin - 5 * np.log10(V.dist * 1e5)
    V["zt"] = np.interp(V.dist, dlg, zg)
    V["logT"] = [T_from_col(c, z) for c, z in zip(V.gr_mean, V.zt)]
    V["fade_rest"] = V.slope * (1 + V.zt)
    for name, cols in {"temperature only": ["logT"], "temperature + rest fade": ["logT", "fade_rest"],
                       "offset (kpc) only": ["offset_kpc"],
                       "temperature + fade + luminosity + offset": ["logT", "fade_rest", "Mpk", "offset_kpc"]}.items():
        p = cv_auc(V, cols)
        rows += [dict(sampling="two-filter visits", n=f"{k} visit(s)", features=name, auc=roc_auc_score(g.y, p[g.index]))
                 for k, g in V.groupby("kv")]
    out = pd.DataFrame(rows)
    out.to_csv(REPO / "data" / "sparse" / "tde_evidence_auc.csv", index=False)
    print(out.pivot_table(index=["sampling", "features"], columns="n", values="auc").round(3).to_string())
    return out, X, V


if __name__ == "__main__":
    main()
