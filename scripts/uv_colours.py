r"""Measure how real TDEs and SNe depart from a blackbody in the rest-frame UV (Swift UVOT).

    .\.venv\Scripts\python.exe -W ignore scripts\uv_colours.py

Sources (real, public, fetched from GitHub):
  SOUSA     github.com/pbrown801/SOUSA       data/*.dat UVOT photometry of SNe (Vega; -> AB with Breeveld+2011),
                                             types and redshifts from database/SwiftSNweblist2026.csv
  manyTDE   github.com/sjoertvv/manyTDE      host-subtracted UVOT + ZTF g/r of optically selected TDEs
            (Mummery et al. 2024); fluxes in Jy (AB)
For each object epoch: optical temperature from same-visit B-V (SNe) or ZTF g-r interpolated to the UVOT
epoch (TDEs); departure delta_f = (m_f - m_ref) - blackbody colour(f, ref; T).
Writes data/uvot/uv_departures.parquet, data/uvot/swift_photometry.parquet (for scripts/uv_eval.py).
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "uvot"
sys.path.insert(0, str(REPO / "scripts"))
import settle_candidates as sc                                     # noqa: E402  (bb_colour)

VEGA2AB = {"UVW2": 1.73, "UVM2": 1.69, "UVW1": 1.51, "U": 1.02, "B": -0.13, "V": -0.01}
PIV = {"UVW2": 2030., "UVM2": 2231., "UVW1": 2634., "U": 3465., "B": 4329., "V": 5402., "g": 4770., "r": 6231.}


def gh_tree(repo, branch):
    t = requests.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1", timeout=60).json()
    return [x["path"] for x in t["tree"]]


def gh_raw(repo, branch, path):
    r = requests.get(f"https://raw.githubusercontent.com/{repo}/{branch}/{path}", timeout=60)
    r.raise_for_status()
    return r


def cls_map(t):
    t = str(t).strip()
    if t == "TDE":
        return "TDE"
    if t.startswith("Ia") or t.startswith("SNIa"):
        return "SNIa"
    if t in ("II", "IIP", "IIL", "SNII", "II-P", "II-L", "IIP?", "II?", "II-pec", "IIP-pec"):
        return "SNII"
    if t in ("nan", "", "SN", "unk", "?"):
        return None
    if t.upper().startswith("SLSN"):
        return "SLSN"
    return "OtherSN"


def T_pair(col, la, lb):
    lo, hi = sc.bb_colour(2e5, la, lb), sc.bb_colour(2e3, la, lb)
    if col <= lo:
        return 2e5
    if col >= hi:
        return 2e3
    return brentq(lambda T: sc.bb_colour(T, la, lb) - col, 2e3, 2e5)


def sousa():
    repo = "pbrown801/SOUSA"
    paths = [p for p in gh_tree(repo, "master") if p.startswith("data/") and p.endswith(".dat")]
    meta = pd.read_csv(io.StringIO(gh_raw(repo, "master", "database/SwiftSNweblist2026.csv").text))
    meta = meta.drop_duplicates("SNname").set_index("SNname")[["type", "redshift"]]

    def parse(p):
        try:
            txt = gh_raw(repo, "master", p).text
        except Exception:
            return []
        name, rows = p.split("/")[-1].split("_uvot")[0], []
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            a = line.split()
            k = next((i for i, x in enumerate(a[:3]) if x in VEGA2AB), None)
            if k is None or len(a) < k + 4:
                continue
            try:
                rows.append((name, a[k], float(a[k + 1]), float(a[k + 2]) + VEGA2AB[a[k]], float(a[k + 3])))
            except ValueError:
                continue
        return rows
    with ThreadPoolExecutor(16) as ex:
        rr = list(ex.map(parse, paths))
    sn = pd.DataFrame([r for x in rr for r in x], columns=["name", "filt", "mjd", "mag", "err"]).join(meta, on="name")
    sn["cls"] = sn.type.map(cls_map)
    sn["z"] = pd.to_numeric(sn.redshift, errors="coerce").fillna(0.01).clip(0, 0.5)
    return sn[sn.cls.notna() & (sn.err < 0.3)]


def manytde():
    repo = "sjoertvv/manyTDE"
    paths = [p for p in gh_tree(repo, "main") if p.startswith("manyTDE/data/sources/") and p.endswith(".json")]
    with ThreadPoolExecutor(16) as ex:
        ds = [d for d in ex.map(lambda p: gh_raw(repo, "main", p).json(), paths) if d]
    rows, seen = [], set()
    for d in ds:
        if d["name"] in seen or d.get("z") is None:
            continue
        seen.add(d["name"])
        lc = pd.DataFrame([tuple(x) for x in d["lightcurve"]["data"]], columns=[x[0] for x in d["lightcurve"]["dtype"]])
        lc = lc[(lc.flux_Jy > 0) & (lc.flux_Jy > 3 * lc.e_flux_Jy)]
        for r in lc.itertuples():
            if "." not in r.filter:
                continue
            f, inst = r.filter.split(".", 1)
            if inst in ("uvot", "ztf"):
                rows.append((d["name"], f, r.mjd, -2.5 * np.log10(r.flux_Jy / 3631), 1.0857 * r.e_flux_Jy / r.flux_Jy,
                             float(d["z"]), d["peak_mjd"], inst))
    return pd.DataFrame(rows, columns=["name", "filt", "mjd", "mag", "err", "z", "tpk", "inst"]).assign(cls="TDE")


def departures(sn, td):
    rows = []
    for (nm, c), g in sn.groupby(["name", "cls"]):
        z = g.z.iloc[0]
        opt = g[g.filt.isin(["B", "V"])]
        if opt.empty:
            continue
        tpk = opt.loc[opt.mag.idxmin(), "mjd"]
        for _, e in g.assign(ep=np.round(g.mjd / 0.5)).groupby("ep"):
            e = e.drop_duplicates("filt").set_index("filt")
            if not {"B", "V"} <= set(e.index):
                continue
            lb, lv = PIV["B"] / (1 + z), PIV["V"] / (1 + z)
            T = T_pair(e.loc["B", "mag"] - e.loc["V", "mag"], lb, lv)
            for f in ("UVW2", "UVM2", "UVW1", "U"):
                if f in e.index:
                    lf = PIV[f] / (1 + z)
                    rows.append(dict(name=nm, cls=c, z=z, phase=(e.mjd.mean() - tpk) / (1 + z), filt=f, lam_rest=lf / 10,
                                     T_opt=T, delta=(e.loc[f, "mag"] - e.loc["B", "mag"]) - sc.bb_colour(T, lf, lb),
                                     err=float(np.hypot(e.loc[f, "err"], e.loc["B", "err"]))))
    for nm, d in td.groupby("name"):
        z = d.z.iloc[0]
        g, r = (d[(d.inst == "ztf") & (d.filt == b)].sort_values("mjd") for b in ("g", "r"))
        if len(g) < 3 or len(r) < 3:
            continue
        for u in d[(d.inst == "uvot") & d.filt.isin(["UVW2", "UVM2", "UVW1", "U"])].itertuples():
            def at(x):
                j = np.searchsorted(x.mjd.values, u.mjd)
                if j == 0 or j == len(x) or x.mjd.values[j] - x.mjd.values[j - 1] > 6:
                    return np.nan
                return np.interp(u.mjd, x.mjd.values, x.mag.values)
            mg, mr = at(g), at(r)
            if not (np.isfinite(mg) and np.isfinite(mr)):
                continue
            lg, lr, lf = PIV["g"] / (1 + z), PIV["r"] / (1 + z), PIV[u.filt] / (1 + z)
            T = T_pair(mg - mr, lg, lr)
            rows.append(dict(name=nm, cls="TDE", z=z, phase=(u.mjd - u.tpk) / (1 + z), filt=u.filt, lam_rest=lf / 10,
                             T_opt=T, delta=(u.mag - mg) - sc.bb_colour(T, lf, lg), err=u.err))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sn, td = sousa(), manytde()
    dep = departures(sn, td)
    dep.to_parquet(OUT / "uv_departures.parquet", index=False)
    pk = sn[sn.filt.isin(["B", "V"])].groupby("name").apply(lambda g: g.loc[g.mag.idxmin(), "mjd"], include_groups=False)
    phot = pd.concat([td[td.inst == "uvot"][["name", "cls", "z", "filt", "mjd", "mag", "err", "tpk"]],
                      sn.assign(tpk=sn.name.map(pk))[["name", "cls", "z", "filt", "mjd", "mag", "err", "tpk"]].dropna(subset=["tpk"])])
    phot[phot.err <= 0.3].to_parquet(OUT / "swift_photometry.parquet", index=False)
    q = dep[(dep.phase > -15) & (dep.phase < 60)].groupby(["cls", "filt"]).delta.median().unstack().round(2)
    print(dep.groupby("cls").name.nunique().to_dict())
    print(q.to_string())
    return dep, phot


if __name__ == "__main__":
    main()
