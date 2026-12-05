"""Evaluate hcv_tde.sparse against the funnel's light-curve checks on simulated HCV sources.

    .\.venv\Scripts\python.exe -W ignore scripts\sparse_eval.py [n_jobs]

Each simulated source = a constant host (the real source's median magnitude per filter) plus a real
ZTF transient (TDE / SNIa / SNII / OtherSN template, as in transfer.py) or AGN / periodic / no variability,
observed on a random real HCV cadence with that source's error model (+0.015 mag scatter floor).
Templates are split into two halves by ZTF object; sources made from one half are scored with a library
built only from the other half, so no object is ever scored by its own template.
Writes data/sparse/eval_results.parquet and data/sparse/sparse_eval.png, prints the metrics.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "sparse"
sys.path.insert(0, str(REPO / "src"))
from hcv_tde.lightcurve import LightCurve, filter_wavelength_nm as lamf
from hcv_tde.prefilter import evaluate as prefilter_evaluate
from hcv_tde.config import PrefilterConfig
from hcv_tde.features import _periodogram
from hcv_tde.funnel import FunnelConfig, flare_like, max_change_rate
from hcv_tde import sparse as sb
from hcv_tde import config, transfer
from hcv_tde.simulator import Cadence

PCFG, FCFG = PrefilterConfig(), FunnelConfig()


def host_mags(cad):
    out = np.empty(len(cad.t))
    for f in np.unique(cad.filt):
        s = cad.filt == f
        out[s] = np.median(cad.mag[s])
    return out


def best_filter_ref(cad):
    f, n = np.unique(cad.filt, return_counts=True)
    return float(np.median(cad.mag[cad.filt == f[np.argmax(n)]]))


def observe_total(cad, dm_var, rng, m_tr=None):
    """Host (constant per filter) + optional transient magnitudes m_tr + optional
    multiplicative variability dm_var (mag). Returns t, mag, err, filt, n_flare."""
    mh = host_mags(cad) + (0 if dm_var is None else dm_var)
    Fh = 10 ** (-0.4 * mh)
    Ftr = np.zeros_like(Fh) if m_tr is None else np.where(np.isfinite(m_tr), 10 ** (-0.4 * np.nan_to_num(m_tr, nan=99.0)), 0.0)
    F = Fh + Ftr
    mt = -2.5 * np.log10(F)
    err = np.clip(cad.err * 10 ** (0.4 * (mt - cad.mag)), 0.003, None)
    keep = err <= 0.5
    sig = np.hypot(err, 0.015)
    mag = mt + rng.normal(0, sig)
    nfl = int(np.sum((Ftr > 3 * F * 0.921 * sig) & keep))
    return cad.t[keep], mag[keep], err[keep], cad.filt[keep], nfl


def sim_transient(tpl, cad, rng, M_true=None):
    lam = np.array([lamf(f) for f in cad.filt])
    href = best_filter_ref(cad)
    t0 = rng.uniform(cad.t.min() - 300, cad.t.max() + 30)
    mpk = href + rng.uniform(-2.5, 1.0)
    m_tr = tpl.evaluate(cad.t - t0, lam) + (mpk - tpl.peak_mag)
    t, m, e, f, nfl = observe_total(cad, None, rng, m_tr)
    dist = np.nan
    if M_true is not None and np.isfinite(M_true):
        dm = mpk - M_true + rng.normal(0, 0.15)          # distance-modulus with 0.15 mag error
        dist = 10 ** ((dm + 5) / 5) / 1e6
    return t, m, e, f, dict(n_flare=nfl, contrast=mpk - href, dist_mpc=dist)


def sim_agn(cad, rng):
    tau, sf = float(np.exp(rng.uniform(np.log(50), np.log(1000)))), rng.uniform(0.3, 1.5)
    ut, inv = np.unique(cad.t, return_inverse=True)
    x = np.empty(len(ut)); x[0] = rng.normal(0, sf / np.sqrt(2))
    for i in range(1, len(ut)):
        a = np.exp(-(ut[i] - ut[i - 1]) / tau)
        x[i] = a * x[i - 1] + rng.normal(0, sf / np.sqrt(2) * np.sqrt(1 - a ** 2))
    lam = np.array([lamf(f) for f in cad.filt])
    t, m, e, f, _ = observe_total(cad, x[inv] * (lam / 600.0) ** -0.5, rng)
    return t, m, e, f, dict(n_flare=-1, tau=tau, sf=sf)


def sim_periodic(cad, rng):
    P = float(np.exp(rng.uniform(np.log(0.2), np.log(600))))
    amp = rng.uniform(0.3, 3.0) * (1.5 if P > 100 else 1.0)
    k = np.arange(1, rng.integers(1, 5) + 1)
    a = rng.uniform(0.3, 0.8) ** (k - 1); ph0 = rng.uniform(0, 2 * np.pi, len(k))
    g = np.linspace(0, 1, 256)
    sg = np.sum(a[:, None] * np.cos(2 * np.pi * k[:, None] * g + ph0[:, None]), 0)
    ph = ((cad.t - rng.uniform(0, P)) / P) % 1
    s = np.sum(a[:, None] * np.cos(2 * np.pi * k[:, None] * ph + ph0[:, None]), 0)
    s = (s - sg.min()) / (sg.max() - sg.min()) - 0.5
    lam = np.array([lamf(f) for f in cad.filt])
    t, m, e, f, _ = observe_total(cad, amp * s * (lam / 600.0) ** -0.5, rng)
    return t, m, e, f, dict(n_flare=-1, period=P, amp=amp)


def sim_constant(cad, rng):
    t, m, e, f, _ = observe_total(cad, None, rng)
    return t, m, e, f, dict(n_flare=-1)


def funnel_lc_pass(t, m, e, f):
    """The hcv-tde funnel's light-curve checks (1-4), exactly as pipeline.lightcurve_checks."""
    lc = LightCurve(t, m, e, f)
    pre = prefilter_evaluate(lc, PCFG)
    g = lc.select(lc.err <= PCFG.max_mag_err)
    ls = _periodogram(g.t, g.mag, g.err)["ls_power"] if len(g) >= 8 else np.nan
    row = dict(n_good=len(g), amplitude=pre["amplitude"], amplitude_sig=pre["amplitude_sig"],
               unimodal_r2=pre["unimodal_r2"], reversals=pre["reversals"], decline_frac=pre["decline_frac"],
               ls_power=ls, max_rate=max_change_rate(lc, FCFG.rate_min_gap_days, max_mag_err=FCFG.max_mag_err))
    return bool(flare_like(pd.DataFrame([row]), FCFG).iloc[0])


def score_batch(items, lib):
    """items: list of (id, t, m, e, f, dist). Scores with and without distance."""
    out = []
    for sid, t, m, e, f, dist in items:
        r = {"id": sid, "funnel_pass": funnel_lc_pass(t, m, e, f), "excess": sb.has_excess(t, m, e, f)}
        if len(t) >= 2:
            s0 = sb.score(t, m, e, f, lib, lamf)
            r.update({k: v for k, v in s0.items()})
            if dist is not None and np.isfinite(dist):
                s1 = sb.score(t, m, e, f, lib, lamf, dist_mpc=dist)
                r.update({k + "_d": v for k, v in s1.items() if k.startswith(("lnB", "P_"))})
        out.append(r)
    return out


# --------------------------------------------------------------------------- main

CAP = {"TDE": 10**6, "SNIa": 150, "SNII": 150, "OtherSN": 100}   # templates per class per library
N_PER = {"TDE": 300, "SNIa": 150, "SNII": 100, "OtherSN": 50}     # sims per class per half
N_NULL = 200                                                      # AGN, periodic, constant each


def load_templates():
    tc = config.TransferConfig(ztf_root=REPO / "ztf" / "data")
    root = Path(tc.ztf_root)
    table = pd.read_parquet(root / "work" / "features.parquet")
    zt = table["bts_type"].where(table["bts_type"].notna(), table["tns_type"])
    table = table.assign(cls=[transfer.hcv_class(t, bool(d)) for t, d in zip(zt, table["is_tde"])])
    table = table[table.cls.isin(tc.classes)]

    def one(o, c):
        try:
            return transfer._load_one(root, o, c, tc)
        except Exception:          # one SN Ia template fails polyfit (SVD) -- skipped
            return None
    tp = Parallel(n_jobs=-1, batch_size=64)(delayed(one)(o, c) for o, c in zip(table.oid, table.cls))
    return [t for t in tp if t is not None]


def tns_peak_absmag(tpls):
    """Peak absolute magnitude per template from TNS redshifts (ztf/data/tns_public_objects.csv)."""
    from astropy.cosmology import Planck18
    tns = pd.read_csv(REPO / "ztf" / "data" / "tns_public_objects.csv", skiprows=1,
                      usecols=["redshift", "internal_names"], low_memory=False).dropna()
    ex = tns.internal_names.str.extractall(r"(ZTF\d{2}[a-z]{7})")[0].reset_index(level=1, drop=True)
    z = pd.Series(tns.redshift.loc[ex.index].values, index=ex.values)
    z = z[~z.index.duplicated()]
    out = {}
    for t in tpls:
        zz = z.get(t.oid, np.nan)
        if np.isfinite(zz) and 0.002 < zz < 1:
            out[t.oid] = t.peak_mag - Planck18.distmod(zz).value + 2.5 * np.log10(1 + zz)
    return out


def main(n_jobs=14, seed=2026):
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    tpls = load_templates()
    Mmap = tns_peak_absmag(tpls)
    lc = pd.read_parquet(REPO / "data" / "hcv_lightcurves.parquet")
    lc = lc[lc.mag_err <= 0.5]
    cads = {m: Cadence(d.mjd.to_numpy(), d["filter"].to_numpy().astype(str), d.mag_err.to_numpy(), d.mag.to_numpy())
            for m, d in lc.groupby("match_id") if len(d) >= 5}
    cad_ids = np.array(list(cads))
    rng = np.random.default_rng(seed)
    fold = {}
    for c in N_PER:
        L = np.array([t for t in tpls if t.label == c], dtype=object)
        perm = rng.permutation(len(L))
        fold[c] = (list(L[perm[::2]]), list(L[perm[1::2]]))
    libs = []
    for k in (0, 1):
        r = np.random.default_rng(10 + k)
        libs.append(sb.TemplateLibrary({c: (fold[c][k] if len(fold[c][k]) <= CAP[c] else
                                            list(r.choice(np.array(fold[c][k], dtype=object), CAP[c], replace=False)))
                                        for c in fold}))
    rcad = lambda: cads[cad_ids[rng.integers(len(cad_ids))]]
    items, meta = [[], []], []
    for k in (0, 1):
        for c, n in N_PER.items():
            for j in range(n):
                while True:                      # require >= 1 point with the transient > 3 sigma
                    tpl = fold[c][k][rng.integers(len(fold[c][k]))]
                    t, m, e, f, info = sim_transient(tpl, rcad(), rng, Mmap.get(tpl.oid))
                    if info["n_flare"] >= 1:
                        break
                sid = f"{c}_{k}_{j}"
                items[1 - k].append((sid, t, m, e, f, info["dist_mpc"]))     # scored by the OTHER half
                meta.append(dict(id=sid, cls=c, oid=tpl.oid, fold=k, n_pts=len(t), span=np.ptp(t), **info))
    for c, fn in [("AGN", sim_agn), ("Periodic", sim_periodic), ("Constant", sim_constant)]:
        for j in range(N_NULL):
            t, m, e, f, info = fn(rcad(), rng)
            sid = f"{c}_{j}"
            items[j % 2].append((sid, t, m, e, f, np.nan))
            meta.append(dict(id=sid, cls=c, fold=-1, n_pts=len(t), span=np.ptp(t), **info))
    res = []
    for li in (0, 1):
        B = [items[li][i:i + 6] for i in range(0, len(items[li]), 6)]
        out = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(score_batch)(b, libs[li]) for b in B)
        res += [r for o in out for r in o]
    ev = pd.DataFrame(meta).merge(pd.DataFrame(res), on="id")
    ev.to_parquet(OUT / "eval_results.parquet", index=False)
    print(f"{len(ev)} simulated sources scored in {time.time() - T0:.0f} s")
    report(ev)


def report(ev):
    from sklearn.metrics import roc_auc_score
    null = ev[ev.cls.isin(["AGN", "Periodic", "Constant"])]
    thr = float(np.quantile(null.lnB_flare_vs_null, 0.99))
    tr = ev[ev.cls.isin(["TDE", "SNIa", "SNII", "OtherSN"])].copy()
    tr["nbin"] = pd.cut(tr.n_flare, [0, 1, 2, 3, 5, 10, 1000], labels=["1", "2", "3", "4-5", "6-10", ">10"])
    T = tr[tr.cls == "TDE"]
    print(f"flare threshold (1% of AGN/periodic/constant sims above it): lnB_flare_vs_null > {thr:.2f}")
    print(f"null sims passing funnel checks 1-4: {null.funnel_pass.mean():.3f}")
    print(f"TDE recall: sparse {(T.lnB_flare_vs_null > thr).mean():.3f}, funnel {T.funnel_pass.mean():.3f} (n={len(T)})")
    print(T.groupby("nbin", observed=True).agg(n=("id", "size"), funnel=("funnel_pass", "mean"),
          sparse=("lnB_flare_vs_null", lambda x: (x > thr).mean())).round(2).to_string())
    print(f"TDE vs SN ROC AUC (lnB_TDE_vs_rest): {roc_auc_score(tr.cls == 'TDE', tr.lnB_TDE_vs_rest):.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
