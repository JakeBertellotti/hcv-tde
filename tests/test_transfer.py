import numpy as np
import pandas as pd
import pytest

from hcv_tde.classifier import train
from hcv_tde.cli import make_demo_data
from hcv_tde.config import Config, Paths, PrefilterConfig, SimConfig, TransferConfig
from hcv_tde.optimize import oof_tde_probability
from hcv_tde.simulator import Cadence, bb_color
from hcv_tde.transfer import (LAM_G, LAM_R, build_template, build_transfer_set, hcv_class,
                              load_ztf_templates, resample, temperature_from_gr)


def ztf_lightcurve(rng, kind, n_nights=90, start=-30, step=3):
    """tdeclf cache format (mjd, band, mag, mag_err, flux) for a TDE-like or SN-like flare."""
    rows = []
    for d in np.arange(start, start + n_nights * step, step, dtype=float):
        if kind == "TDE":
            m_r = 18.0 + (2.5 * (d / 20) ** 2 / np.log(10) / 2 if d < 0 else 2.5 * (5 / 3) * np.log10((d + 30) / 30))
            gr = -0.3
        else:
            m_r = 18.0 + (2.5 * (d / 8) ** 2 / np.log(10) / 2 if d < 0 else 0.04 * d)
            gr = min(1.0, max(0.0, d / 60))
        for band, m in (("g", m_r + gr), ("r", m_r)):
            if m < 21:
                mag = m + rng.normal(0, 0.02)
                rows.append(dict(mjd=59000 + d + (0.1 if band == "r" else 0.0), band=band, mag=mag,
                                 mag_err=0.02, flux=10 ** (-0.4 * (mag - 23.9))))
    return pd.DataFrame(rows)


@pytest.fixture
def ztf_root(tmp_path):
    root = tmp_path / "ztf"
    (root / "work").mkdir(parents=True)
    (root / "cache" / "lightcurves").mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = []
    for i in range(8):
        for kind, bts in (("TDE", "TDE"), ("SN", "SN Ia"), ("SN", "SN II")):
            oid = f"ZTF{bts.replace(' ', '')}{i}"
            ztf_lightcurve(rng, kind).to_parquet(root / "cache" / "lightcurves" / f"{oid}.parquet")
            rows.append(dict(oid=oid, bts_type=bts, tns_type=None, is_tde=kind == "TDE"))
    rows.append(dict(oid="ZTFnova", bts_type="nova", tns_type=None, is_tde=False))   # no HCV class
    pd.DataFrame(rows).to_parquet(root / "work" / "features.parquet")
    return root


@pytest.mark.parametrize("ztf_type,is_tde,cls", [
    ("TDE-H-He", True, "TDE"), ("SN Ia", False, "SNIa"), ("SN Ia-91T", False, "SNIa"),
    ("SN IIn", False, "SNII"), ("SN IIb", False, "SNII"), ("SN Ib", False, "OtherSN"),
    ("SN Ic-BL", False, "OtherSN"), ("SLSN-I", False, "OtherSN"), ("nova", False, None),
    ("LBV", False, None), (None, False, None)])
def test_hcv_class(ztf_type, is_tde, cls):
    assert hcv_class(ztf_type, is_tde) == cls


@pytest.mark.parametrize("temp", [5000, 10000, 20000])
def test_temperature_round_trip(temp):
    gr = bb_color(LAM_G, temp) - bb_color(LAM_R, temp)
    assert temperature_from_gr(gr) == pytest.approx(temp, rel=0.02)


def test_template_reproduces_input():
    lc = ztf_lightcurve(np.random.default_rng(0), "TDE")
    tpl = build_template(lc, "x", "TDE", TransferConfig())
    pk = lc.loc[lc["flux"].idxmax(), "mjd"]
    for band, lam in (("g", LAM_G), ("r", LAM_R)):
        d = lc[lc["band"] == band]
        pred = tpl.evaluate(d["mjd"] - pk, np.full(len(d), lam))
        ok = np.isfinite(pred)
        assert ok.mean() > 0.9
        assert np.sqrt(np.mean((pred[ok] - d["mag"][ok]) ** 2)) < 0.05
    assert np.median(tpl.gr) == pytest.approx(-0.3, abs=0.05)


def test_template_edges():
    tpl = build_template(ztf_lightcurve(np.random.default_rng(0), "TDE"), "x", "TDE", TransferConfig())
    before, last = tpl.t[0] - 5, tpl.t[-1]
    assert np.isnan(tpl.evaluate(np.array([before]), np.array([600.0])))[0]
    assert tpl.tail_slope > 0 and tpl.tail_end > last                       # fading tail added
    m_last, m_tail = tpl.evaluate(np.array([last, last + 50]), np.array([LAM_R, LAM_R]))
    assert m_tail > m_last
    assert np.isnan(tpl.evaluate(np.array([tpl.tail_end + 1]), np.array([600.0])))[0]


def test_template_rejects_sparse_or_riseless():
    rng = np.random.default_rng(0)
    cfg = TransferConfig()
    assert build_template(ztf_lightcurve(rng, "TDE").head(5), "x", "TDE", cfg) is None
    assert build_template(ztf_lightcurve(rng, "TDE", start=0), "x", "TDE", cfg) is None   # no rise data


def test_resample_on_real_style_cadence():
    rng = np.random.default_rng(3)
    tpl = build_template(ztf_lightcurve(rng, "TDE"), "x", "TDE", TransferConfig())
    t = np.repeat(np.linspace(50000, 50400, 60), 2)
    filt = np.tile(["ACS_F606W", "ACS_F814W"], 60)
    cad = Cadence(t, filt, np.full(len(t), 0.02), np.full(len(t), 22.0))
    got = None
    for _ in range(50):
        lc, params = resample(tpl, cad, rng)
        if lc is not None:
            got = (lc, params)
            break
    lc, params = got
    assert params["group"] == "x" and params["cls"] == "TDE"
    assert set(lc.filt) <= {"ACS_F606W", "ACS_F814W"}
    # F606W brightest point sits near the drawn peak magnitude (noise + filter colour aside)
    assert lc.mag.min() == pytest.approx(params["m_ref"], abs=0.5)


def test_load_and_build_set(ztf_root):
    cfg = TransferConfig(ztf_root=ztf_root, n_per_class=30, classes=("TDE", "SNIa", "SNII"))
    tpls = load_ztf_templates(cfg, n_jobs=1)
    assert {t.label for t in tpls} == {"TDE", "SNIa", "SNII"}                 # the nova is skipped
    rng = np.random.default_rng(0)
    cads = [Cadence(np.sort(rng.uniform(50000, 50600, 40)), rng.choice(["ACS_F606W", "ACS_F814W"], 40),
                    np.full(40, 0.02), np.full(40, 22.0)) for _ in range(20)]
    sims = build_transfer_set(tpls, cads, cfg, SimConfig(apply_prefilter=False), PrefilterConfig(), n_jobs=1)
    labels = pd.Series([p["cls"] for _, p in sims])
    assert labels.value_counts().to_dict() == {"TDE": 30, "SNIa": 30, "SNII": 30}
    oids = {t.oid for t in tpls}
    assert all(p["group"] in oids for _, p in sims)
    assert len({lc.source_id for lc, _ in sims}) == len(sims)


def test_grouped_training_and_oof():
    rng = np.random.default_rng(0)
    n = 400
    groups = pd.Series(np.repeat(np.arange(80), 5).astype(str))
    obj = np.repeat(np.arange(80), 5)                    # 80 objects x 5 copies, one group each
    labels = pd.Series(np.array(["TDE", "SNIa", "SNII", "AGN"])[obj % 4])
    feats = pd.DataFrame({"a": rng.normal(size=n) + (labels == "TDE") * 2, "b": rng.normal(size=n)})
    p = oof_tde_probability(feats, labels, groups=groups, folds=4)
    assert p[labels == "TDE"].mean() > p[labels != "TDE"].mean()
    meta = train(feats, labels, __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "m.txt",
                 groups=groups, log_every=0)
    assert set(meta["classes"]) == {"SNIa", "SNII", "AGN", "TDE"}


def test_stages_end_to_end(tmp_path, ztf_root):
    from hcv_tde import pipeline

    cfg = Config(paths=Paths(tmp_path / "data"), n_jobs=1)
    cfg.sim.n_per_class = 40
    cfg.transfer.ztf_root = ztf_root
    cfg.transfer.n_per_class = 40
    cfg.transfer.classes = ("TDE", "SNIa", "SNII")
    cfg.transfer.folds = 3
    make_demo_data(cfg, n_sources=300)
    pipeline.stage_simulate(cfg)
    ts = pipeline.stage_transfer(cfg)
    assert {"group", "origin", "weight"} <= set(ts.columns)
    assert set(ts.loc[ts["origin"] == "ztf", "label"]) == {"TDE", "SNIa", "SNII"}
    assert set(ts.loc[ts["origin"] == "sim", "label"]) == {"AGN", "Periodic"}
    rep = pipeline.stage_transfer_eval(cfg)
    assert {"transfer", "simulation_only"} <= set(rep)
    assert 0 <= rep["transfer"]["average_precision"] <= 1
    assert (cfg.paths.root / "transfer_report.json").exists()
    meta = pipeline.stage_train(cfg)                     # trains on the transfer set when it exists
    assert "group" not in meta["features"] and "TDE" in meta["classes"]
