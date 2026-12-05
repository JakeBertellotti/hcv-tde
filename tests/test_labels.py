import numpy as np
import pandas as pd
import pytest

from hcv_tde.classifier import train
from hcv_tde.crossmatch import asiago_class, milliquas_class, vsx_class


@pytest.mark.parametrize("t,cls", [
    ("RRAB", "Periodic"), ("DCEP", "Periodic"), ("M", "Periodic"), ("EA", "Periodic"),
    ("SRA", "Periodic"), ("NA", "Nova/CV"), ("UGSS", "Nova/CV"), ("SN IA", "SNIa"),
    ("SN IIP", "SNII"), ("L", None), ("MISC", None), ("RRAB:", None), ("EA|EB", None), ("", None),
])
def test_vsx(t, cls):
    assert vsx_class(t) == cls


@pytest.mark.parametrize("t,cls", [("Q", "AGN"), ("AX", "AGN"), ("BR", "AGN"), ("N", "AGN"),
                                   ("G", None), ("", None)])
def test_milliquas(t, cls):
    assert milliquas_class(t) == cls


@pytest.mark.parametrize("t,cls", [("Ia", "SNIa"), ("Ia-pec", "SNIa"), ("IIP", "SNII"), ("IIn", "SNII"),
                                   ("Ib", None), ("Ic", None), ("", None)])
def test_asiago(t, cls):
    assert asiago_class(t) == cls


def test_train_with_real_and_sim(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    labels = pd.Series(rng.choice(["TDE", "AGN", "Periodic"], n))
    x = labels.map({"TDE": 0.0, "AGN": 1.0, "Periodic": 2.0}).to_numpy() + rng.normal(0, 0.3, n)
    feats = pd.DataFrame({"source_id": [f"s{i}" for i in range(n)], "x": x, "noise": rng.normal(size=n)})
    origin = pd.Series(np.where((labels != "TDE") & (rng.random(n) < 0.5), "real", "sim"))
    weights = pd.Series(np.where(origin == "real", 1.0, 0.5))
    meta = train(feats, labels, tmp_path / "m.txt", weights=weights, origin=origin, log_every=0)
    assert meta["report"]["accuracy"] > 0.9
    real = meta["real_report"]
    assert real is not None
    assert real.get("TDE", {}).get("support", 0) == 0     # no real TDEs; TDE may appear only as a false positive
    assert real["accuracy"] > 0.85
