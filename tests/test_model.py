import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.features import make_training_set
from nvda.model import (
    baseline_probability,
    brier,
    fit_model,
    holdout_scores,
    predict_proba_up,
    quality_gate,
    walk_forward_evaluate,
    walk_forward_splits,
)
from nvda.registry import ModelRegistry
from nvda.train import run_training
from tests.test_features import synth


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")


class Const:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X, base_rate=None):
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


def test_baseline_window_and_clip():
    assert baseline_probability(pd.Series([], dtype=float)) == 0.5
    assert baseline_probability(pd.Series([1] * 100)) == 0.95
    assert baseline_probability(pd.Series([0] * 100)) == 0.05
    y = pd.Series([0] * 100 + [1] * 30 + [0] * 30)  # last 60 -> 30 ups
    assert baseline_probability(y) == pytest.approx(0.5)


def test_brier():
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    assert brier([1, 0], [0.5, 0.5]) == 0.25


def test_walk_forward_splits_chronological():
    splits = walk_forward_splits(500, 5, 60)
    assert len(splits) == 5
    for tr, te in splits:
        assert tr.max() < te.min() and len(te) == 60
    assert splits[-1][1].max() == 499


def test_walk_forward_metrics_and_probabilities():
    df = synth(700)
    r = walk_forward_evaluate(df)
    for k in ("brier", "baseline_brier", "brier_skill", "accuracy", "balanced_accuracy", "roc_auc", "log_loss",
              "coverage", "n_test"):
        assert k in r and np.isfinite(r[k])
    assert r["n_test"] == 300
    assert 0 <= r["brier"] <= 1


def test_prediction_in_range_and_uses_only_visible_rows():
    df = synth(500)
    X, y, _ = make_training_set(df.iloc[:400])
    m = fit_model(X, y)
    p = predict_proba_up(m, df.iloc[:450])
    assert policy.PROB_CLIP[0] <= p <= policy.PROB_CLIP[1]
    assert np.isfinite(p)


def test_training_cutoff_not_after_data():
    df = synth(500)
    reg_dir = None
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        reg_dir = tmp
        res = run_training(df, ModelRegistry(reg_dir), {"kind": "test"}, "v", "0" * 64)
    assert res["outcome"] == "promoted", res
    assert res["trained_through"] <= df["date"].iloc[-1]
    assert res["mlflow_run_id"], res.get("mlflow_error")


def test_gate_accepts_good_and_rejects_constant_overconfident():
    df = synth(600)
    good = holdout_scores(lambda X, y: fit_model(X, y), df)
    ok, details = quality_gate(good, None)
    assert ok, details
    bad = holdout_scores(lambda X, y: Const(0.9), df)
    ok, details = quality_gate(bad, None)
    assert not ok and "prob_std" in details["failed_checks"]
    assert "thresholds" in details


def test_gate_rejects_worse_than_incumbent():
    cand = {"brier": 0.26, "baseline_brier": 0.26, "prob_std": 0.02, "calibration_gap": 0.01, "n": 60}
    inc = {"brier": 0.25, "baseline_brier": 0.26, "prob_std": 0.02, "calibration_gap": 0.01, "n": 60}
    ok, d = quality_gate(cand, inc)
    assert not ok and d["failed_checks"] == ["vs_incumbent"]
    ok, _ = quality_gate({**cand, "brier": 0.254}, inc)
    assert ok


def test_blocked_when_too_few_rows_or_new_labels():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        reg = ModelRegistry(tmp)
        assert run_training(synth(100), reg, {}, "v", "0" * 64)["outcome"] == "blocked"
        df = synth(500)
        assert run_training(df.iloc[:450], reg, {}, "v", "0" * 64)["outcome"] == "promoted"
        res = run_training(df.iloc[:460], reg, {}, "v", "0" * 64)
        assert res["outcome"] == "blocked"
        assert run_training(df, reg, {}, "v", "0" * 64)["outcome"] in {"promoted", "rejected"}
