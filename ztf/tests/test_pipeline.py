"""End-to-end on synthetic data: features -> nested CV for all three models -> report."""
import json

import numpy as np
import pytest
import yaml

from synthetic import make_sample
from tdeclf import cli
from tdeclf.cv import nested_cv
from tdeclf.dataset import build_dataset
from tdeclf.features import build_feature_table
from tdeclf.metrics import classification_report, precision_at_k
from tdeclf.models import get_spec


@pytest.fixture(scope="module")
def sample():
    labels, lcs = make_sample(n=60, tde_frac=0.25, seed=3)
    table = build_feature_table(labels, lcs)
    return table, lcs


def test_precision_at_k():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2])
    assert precision_at_k(y, s, 2) == 0.5
    assert precision_at_k(y, s, 3) == pytest.approx(2 / 3)


def test_report_shape():
    rep = classification_report(np.array([0, 1, 1, 0]), np.array([0.2, 0.9, 0.4, 0.6]), k=2)
    assert rep["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert rep["precision_at_2"] == 0.5


@pytest.mark.parametrize("model", ["lgbm", "mlp", "transformer"])
def test_nested_cv(sample, model):
    table, lcs = sample
    data = build_dataset(table, lcs, max_peak_mag=None, min_detections=6)
    cfg = {"transformer": {"max_len": 64, "epochs": 3, "batch_size": 16}}
    res = nested_cv(get_spec(model, cfg), data, n_splits=3, inner_splits=2, n_trials=2, seed=0)
    assert not np.isnan(res.oof).any() and set(res.fold) == {0, 1, 2}
    assert ((res.oof >= 0) & (res.oof <= 1)).all()


def test_lgbm_separates_easy_classes(sample):
    # Fixed params: on 60 objects Optuna may pick min_child_samples too large to split.
    table, _ = sample
    data = build_dataset(table, None, max_peak_mag=None)
    params = dict(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=3,
                  subsample=1.0, colsample_bytree=1.0, reg_lambda=1e-3)
    idx = np.arange(len(data))
    tr, te = idx[idx % 3 != 0], idx[idx % 3 == 0]
    scores = get_spec("lgbm").fit_predict(data, tr, te, params, seed=0)
    assert classification_report(data.y[te], scores)["average_precision"] > 0.8


def test_groups_never_straddle_folds(sample):
    from tdeclf.cv import group_kfold
    table, _ = sample
    data = build_dataset(table, None, max_peak_mag=None, group_by="sky")
    for tr, te in group_kfold(3, 0).split(data.X, data.y, data.groups):
        assert not set(data.groups[tr]) & set(data.groups[te])


def test_cli_train_and_report(sample, tmp_path, monkeypatch):
    table, lcs = sample
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["paths"] = {k: str(tmp_path / k) for k in ("cache_dir", "work_dir", "output_dir")} | \
        {"bts_csv": "", "tns_csv": ""}
    cfg["dataset"]["max_peak_mag"] = None
    cfg["cv"] |= {"n_splits": 3, "inner_splits": 2}
    cfg["optuna"] = {"lgbm_trials": 2, "mlp_trials": 2, "transformer_trials": 1}
    cfg["transformer"] = {"max_len": 64, "epochs": 2, "batch_size": 16}
    cfg["report"]["n_false_positive_plots"] = 3
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    for d in cfg["paths"].values():
        if d:
            (tmp_path / d).mkdir(parents=True, exist_ok=True)
    table.to_parquet(tmp_path / "work_dir" / "features.parquet", index=False)
    for oid, lc in lcs.items():
        lc.to_parquet(tmp_path / "cache_dir" / f"{oid}.parquet", index=False)

    cli.main(["train", "-c", str(cfg_path)])
    cli.main(["report", "-c", str(cfg_path)])

    out = tmp_path / "output_dir"
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {"lgbm", "mlp", "transformer"}
    assert "precision_at_50" in metrics["lgbm"]
    assert (out / "pr_curves.png").exists() and (out / "confusion_lgbm.png").exists()
    assert len(list((out / "false_positives" / "lgbm").glob("*.png"))) == 3


def test_checkpoint_resume_and_parallel_folds(sample, tmp_path):
    # Each outer fold run on its own (as parallel processes would) and then a plain run
    # that only restores them must equal one uninterrupted run.
    table, _ = sample
    data = build_dataset(table, None, max_peak_mag=None)
    spec = get_spec("lgbm")
    kw = dict(n_splits=3, inner_splits=2, n_trials=2, seed=0)
    full = nested_cv(spec, data, **kw)

    for k in range(3):
        nested_cv(spec, data, checkpoint_dir=tmp_path, only_folds=[k], **kw)
    assert len(list(tmp_path.glob("cv_checkpoint_lgbm_fold*.json"))) == 3

    calls = []
    orig = spec.fit_predict
    spec.fit_predict = lambda *a, **k: calls.append(1) or orig(*a, **k)
    restored = nested_cv(spec, data, checkpoint_dir=tmp_path, **kw)
    assert calls == []                                   # nothing retrained
    np.testing.assert_allclose(restored.oof, full.oof)
    np.testing.assert_array_equal(restored.fold, full.fold)


def test_only_folds_leaves_others_empty(sample, tmp_path):
    table, _ = sample
    data = build_dataset(table, None, max_peak_mag=None)
    res = nested_cv(get_spec("lgbm"), data, n_splits=3, inner_splits=2, n_trials=1, seed=0,
                    checkpoint_dir=tmp_path, only_folds=[1])
    assert set(res.fold[~np.isnan(res.oof)]) == {1}
    assert (res.fold[np.isnan(res.oof)] == -1).all()


def test_length_bucketed_batches_cover_every_index_once():
    from tdeclf.models.transformer import length_bucketed_batches
    rng = np.random.default_rng(0)
    idx = np.arange(1000)
    lengths = rng.integers(1, 200, 1000)
    batches = length_bucketed_batches(idx, lengths, 32, rng, pool=5)
    assert sorted(np.concatenate(batches).tolist()) == idx.tolist()
    assert len(batches) == int(np.ceil(1000 / 32))       # OneCycleLR's step count relies on this
    spread = np.mean([np.ptp(lengths[b]) for b in batches])
    assert spread < 60                                   # random batches would spread ~190
