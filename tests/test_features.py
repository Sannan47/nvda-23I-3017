import numpy as np
import pandas as pd

from nvda.features import FEATURE_COLUMNS, build_features, build_labels, make_training_set


def synth(n=400, seed=0, start="2015-01-01"):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.integers(10_000_000, 50_000_000, n)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})


def test_features_are_causal():
    df = synth()
    full = build_features(df)
    for cut in (50, 120, 300):
        part = build_features(df.iloc[:cut].copy())
        pd.testing.assert_frame_equal(full.iloc[:cut], part)


def test_future_change_does_not_alter_past_features():
    df = synth()
    df2 = df.copy()
    df2.loc[250:, "close"] *= 3
    pd.testing.assert_frame_equal(build_features(df).iloc[:250], build_features(df2).iloc[:250])


def test_label_correctness_ties_and_last_row():
    df = pd.DataFrame({"date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"],
                       "open": 1.0, "high": 2.0, "low": 0.5, "close": [10.0, 11.0, 11.0, 9.0], "volume": 1})
    y = build_labels(df)
    assert list(y.iloc[:3]) == [1.0, 0.0, 0.0]  # up, tie -> 0, down -> 0
    assert np.isnan(y.iloc[-1])


def test_training_set_drops_nan_and_aligns():
    df = synth()
    X, y, dates = make_training_set(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any() and not y.isna().any()
    assert len(X) == len(y) == len(dates)
    assert dates.iloc[-1] == df["date"].iloc[-2]  # last row has no label
    assert set(y.unique()) <= {0, 1}
