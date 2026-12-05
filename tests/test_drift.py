import json
from pathlib import Path

import numpy as np
import pandas as pd

from nvda import drift

ROOT = Path(__file__).resolve().parents[1]


def make_df(n, seed=0, vol=0.02, mu=0.0, volume_scale=1.0, start=100.0):
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(mu, vol, n)))
    volume = np.exp(rng.normal(15, 0.3, n)) * volume_scale
    return pd.DataFrame({"date": pd.date_range("2015-01-01", periods=n).strftime("%Y-%m-%d"),
                         "open": close, "high": close, "low": close, "close": close,
                         "volume": volume.round()})


def test_same_distribution_no_drift():
    ref = make_df(400, seed=1)
    cur = make_df(400, seed=2)
    res = drift.check_drift(ref, cur, [])
    assert res["sufficient"] and not res["detected"]


def test_volatility_x3_detected():
    ref = make_df(400, seed=1)
    cur = make_df(400, seed=2, vol=0.06)
    res = drift.check_drift(ref, cur, [])
    assert res["detected"] and res["data"]["volatility_ratio"]["exceeded"]


def test_volume_x5_detected():
    ref = make_df(400, seed=1)
    cur = make_df(400, seed=2, volume_scale=5.0)
    res = drift.check_drift(ref, cur, [])
    assert res["detected"] and res["data"]["volume_shift"]["exceeded"]


def test_insufficient_rows():
    res = drift.check_drift(make_df(30), make_df(10), [])
    assert res["sufficient"] is False and res["detected"] is False
    assert res["reasons"]


def test_performance_drift_wrong_confident():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 30)
    matured = [{"probability_up": 0.9 if y == 0 else 0.1, "label": int(y)} for y in labels]
    ref = make_df(400, seed=1)
    res = drift.check_drift(ref, make_df(400, seed=2), matured)
    assert res["detected"] and res["performance"]["brier_excess"]["exceeded"]


def test_good_predictions_no_performance_drift():
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, 30)
    matured = [{"probability_up": 0.7 if y == 1 else 0.3, "label": int(y)} for y in labels]
    res = drift.check_drift(make_df(400, seed=1), make_df(400, seed=2), matured)
    assert not res["performance_drift"] and not res["detected"]


def test_few_matured_insufficient_performance():
    matured = [{"probability_up": 0.9, "label": 0}] * 5
    res = drift.check_drift(make_df(400, seed=1), make_df(400, seed=2), matured)
    assert res["performance"] == {} and not res["detected"]


def test_baseline_probability():
    assert drift.baseline_probability([]) == 0.5
    assert drift.baseline_probability([1] * 10) == 0.95
    assert drift.baseline_probability([0] * 10) == 0.05


def test_json_serialisable_and_finite():
    matured = [{"probability_up": 0.6, "label": i % 2} for i in range(20)]
    res = drift.check_drift(make_df(400, seed=1), make_df(400, seed=2, vol=0.05), matured)
    text = json.dumps(res, allow_nan=False)
    assert json.loads(text)["detected"] is res["detected"]


def test_thresholds_equal_policy():
    res = drift.check_drift(make_df(400, seed=1), make_df(400, seed=2),
                            [{"probability_up": 0.5, "label": i % 2} for i in range(20)])
    for section in ("data", "performance"):
        for name, v in res[section].items():
            if isinstance(v, dict):
                assert v["threshold"] == drift.DRIFT_POLICY[name]["threshold"]
