"""Causal price/volume features and labels. Row t of the features uses only rows <= t."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "ret_1", "ret_2", "ret_5", "ret_10",
    "vol_5", "vol_20",
    "range_hl", "close_sma5", "close_sma20",
    "vol_ratio_20", "gap_open",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame with the same index as ``df``. Strictly causal (trailing windows only)."""
    close = df["close"].astype(float)
    log_close = np.log(close)
    r1 = log_close.diff(1)
    feats = pd.DataFrame(index=df.index)
    feats["ret_1"] = r1
    feats["ret_2"] = log_close.diff(2)
    feats["ret_5"] = log_close.diff(5)
    feats["ret_10"] = log_close.diff(10)
    feats["vol_5"] = r1.rolling(5).std()
    feats["vol_20"] = r1.rolling(20).std()
    feats["range_hl"] = (df["high"].astype(float) - df["low"].astype(float)) / close
    feats["close_sma5"] = close / close.rolling(5).mean() - 1.0
    feats["close_sma20"] = close / close.rolling(20).mean() - 1.0
    vol = df["volume"].astype(float).clip(lower=1.0)
    feats["vol_ratio_20"] = np.log(vol / vol.rolling(20).mean())
    feats["gap_open"] = np.log(df["open"].astype(float) / close.shift(1))
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats[FEATURE_COLUMNS]


def build_labels(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if close_{t+1} > close_t else 0 (ties = 0). NaN for the last row (no future close)."""
    close = df["close"].astype(float)
    nxt = close.shift(-1)
    y = (nxt > close).astype(float)
    y[nxt.isna()] = np.nan
    y.name = "label"
    return y


def make_training_set(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, y, dates) restricted to rows with complete features and a label."""
    X = build_features(df)
    y = build_labels(df)
    mask = X.notna().all(axis=1) & y.notna()
    dates = df["date"].astype(str) if "date" in df.columns else pd.Series(df.index.astype(str), index=df.index)
    return X[mask], y[mask].astype(int), dates[mask]
