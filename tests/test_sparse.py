"""Tests for hcv_tde.sparse (Bayesian flare evidence for sparse light curves).

Templates are REAL ZTF objects from ztf/data (tests skip when that cache is absent). The tests check
numerical properties only; the science validation is scripts/sparse_real_eval.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hcv_tde import config, transfer
from hcv_tde import sparse as sb
from hcv_tde.lightcurve import filter_wavelength_nm as lamf

ROOT = Path(__file__).resolve().parents[1] / "ztf" / "data"
pytestmark = pytest.mark.skipif(not (ROOT / "work" / "features.parquet").exists(),
                                reason="needs the ztf/data template cache")


@pytest.fixture(scope="module")
def lib():
    tc = config.TransferConfig(ztf_root=ROOT)
    table = pd.read_parquet(ROOT / "work" / "features.parquet")
    zt = table["bts_type"].where(table["bts_type"].notna(), table["tns_type"])
    table = table.assign(cls=[transfer.hcv_class(t, bool(d)) for t, d in zip(zt, table["is_tde"])])
    out = {}
    for c in ("TDE", "SNIa"):
        tp = []
        for o in table[table.cls == c].oid:
            try:
                t = transfer._load_one(ROOT, o, c, tc)
            except Exception:
                t = None
            if t is not None:
                tp.append(t)
            if len(tp) == 5:
                break
        out[c] = tp
    return sb.TemplateLibrary(out)


F814 = "ACS_F814W"


def test_constant_source_is_not_a_flare(lib):
    t = np.array([0.0, 40, 90, 200, 410, 800])
    m = 21.0 + np.random.default_rng(1).normal(0, 0.03, len(t))
    r = sb.score(t, m, np.full(len(t), 0.03), np.full(len(t), F814), lib, lamf)
    assert r["lnB_flare_vs_null"] < 2.0
    assert r["P_Constant"] + r["P_Stochastic"] > 0.5


def test_two_points_give_finite_scores(lib):
    r = sb.score(np.array([0.0, 100.0]), np.array([21.0, 20.0]), np.array([0.03, 0.03]),
                 np.array([F814] * 2), lib, lamf)
    assert all(np.isfinite(v) for k, v in r.items() if k.startswith(("lnB", "P_")))


def test_scores_do_not_depend_on_overall_brightness(lib):
    t = np.array([0.0, 30, 60, 120, 300, 700])
    m = np.array([21.0, 21.02, 20.1, 20.5, 20.9, 21.01])
    e = np.full(len(t), 0.03)
    f = np.full(len(t), F814)
    a, b = sb.score(t, m, e, f, lib, lamf), sb.score(t, m + 1.7, e, f, lib, lamf)
    for k in ("lnB_TDE", "lnB_SNIa", "lnB_Stochastic"):
        assert a[k] == pytest.approx(b[k], abs=1e-3)


def test_multi_filter_offsets_are_free(lib):
    """A constant source with different mean magnitudes per filter is still constant."""
    t = np.array([0.0, 0.1, 50, 50.1, 300, 300.1])
    f = np.array(["ACS_F606W", F814] * 3)
    m = np.where(f == "ACS_F606W", 22.0, 20.5) + np.random.default_rng(3).normal(0, 0.02, 6)
    r = sb.score(t, m, np.full(6, 0.02), f, lib, lamf)
    assert r["lnB_flare_vs_null"] < 2.0


def test_has_excess():
    f = np.array([F814] * 5)
    assert not sb.has_excess(np.arange(5.0), np.full(5, 21.0), np.full(5, 0.03), f)
    assert sb.has_excess(np.arange(5.0), np.array([21, 21, 20.5, 21, 21.0]), np.full(5, 0.03), f)


def test_at_z_redshifts_templates():
    """z=0 / None leaves the library unchanged; at z>0 a table equals the template evaluated at
    rest time dt/(1+z) and rest wavelength lam/(1+z)."""
    import numpy as np
    from hcv_tde import sparse as sb
    from hcv_tde.transfer import ZTFTemplate
    t = np.arange(-20.0, 101.0)
    m = 18 + 0.02 * np.abs(t)
    tp = ZTFTemplate("x", "TDE", t, m, np.full(t.shape, -0.3), 0.0, float(t[-1]))
    lib = sb.TemplateLibrary({"TDE": [tp]})
    assert lib.at_z(0) is lib and lib.at_z(None) is lib
    z = 1.0
    lz = lib.at_z(z)
    assert lz.z == 1.0 and lz.dt_min == lib.dt_min * 2 and lz.support_max() == lib.support_max() * 2
    tab = lz.table("TDE", 800.0)[0]
    dt = np.arange(lz.dt_min, lz.dt_max + 1.0)
    want = 10 ** (-0.4 * (tp.evaluate(dt / 2, np.full(dt.shape, 400.0)) - tp.peak_mag))
    want = np.where(np.isfinite(want), want, 0.0)
    assert np.allclose(tab, want, rtol=1e-5)


def test_uvtemplate_changes_only_rest_uv():
    """UVTemplate adds the Swift departure below 433 nm and leaves optical wavelengths untouched;
    attach() keeps every class's template count."""
    import numpy as np
    import pandas as pd
    from hcv_tde import uvcolour as uvc
    from hcv_tde.transfer import ZTFTemplate
    t = np.arange(-20.0, 101.0)
    base = ZTFTemplate("x", "SNIa", t, 18 + 0.02 * np.abs(t), np.full(t.shape, 0.2), 0.0, float(t[-1]))
    dep = pd.DataFrame([dict(name="sn1", cls="SNIa", phase=p, filt=f, lam_rest=l, delta=d)
                        for p in (-5.0, 0.0, 10.0, 20.0)
                        for f, l, d in (("UVM2", 223.1, 3.0), ("UVW1", 263.4, 2.0), ("U", 346.5, 0.7))])
    cur = uvc.build_curves(dep)
    assert len(cur["SNIa"]) == 1
    tp = uvc.UVTemplate(base, cur["SNIa"][0])
    dt = np.zeros(4)
    lam = np.array([600.0, 433.0, 346.5, 223.1])
    d = tp.evaluate(dt, lam) - base.evaluate(dt, lam)
    assert np.allclose(d, [0.0, 0.0, 0.7, 3.0], atol=1e-6)
    lib = uvc.attach({"SNIa": [base, base, base], "TDE": [base]}, cur, seed=0)
    assert len(lib["SNIa"]) == 3 and lib["TDE"][0] is base
