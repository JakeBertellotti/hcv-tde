import numpy as np
import pandas as pd

from hcv_tde.cuts import TDECuts, apply_cuts
from hcv_tde.optimize import evaluate_thresholds, optimize_cuts, to_tdecuts


def toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.choice(["TDE", "SNIa", "AGN"], n)
    tde = label == "TDE"
    return pd.DataFrame(dict(
        label=label,
        index=np.where(tde, rng.normal(-1.67, 0.2, n), rng.normal(-3.5, 0.5, n)),   # informative
        chi2_red=rng.lognormal(0, 0.5, n),                                         # uninformative
        p_TDE=np.where(tde, rng.beta(5, 2, n), rng.beta(2, 5, n)),
    ))


def test_finds_separating_cut_and_respects_retention():
    df = toy()
    thr, hist = optimize_cuts(df, target_retention=0.95, restarts=2, grid_points=40)
    surv = evaluate_thresholds(df, thr)["survival"]
    assert surv["TDE"] >= 0.95
    assert surv["SNIa"] < 0.2 and surv["AGN"] < 0.2
    assert thr["index_min"] is not None
    assert hist and all(h["retention"] >= 0.95 for h in hist if h["pass_"] > 0)


def test_generalizes_to_fresh_sample():
    thr, _ = optimize_cuts(toy(seed=1), target_retention=0.9, restarts=2, grid_points=40)
    surv = evaluate_thresholds(toy(seed=2), thr)["survival"]
    assert surv["TDE"] >= 0.85


def test_to_tdecuts_roundtrip():
    df = toy()
    thr, _ = optimize_cuts(df, target_retention=0.9, restarts=1, grid_points=30)
    cuts = to_tdecuts(thr)
    assert isinstance(cuts, TDECuts)
    flagged = apply_cuts(df.assign(sigma_rise=20.0, tau=50.0, delta_bic=50.0), cuts)
    np.testing.assert_allclose(flagged.groupby("label")["passes_cuts"].mean().sort_index(),
                               evaluate_thresholds(df, thr)["survival"].sort_index(), atol=1e-9)
