"""Calibrate frozen drift thresholds: false-alarm rate on unshifted history, detection on shifts.

Usage (from project root): PYTHONPATH=src python scripts/calibrate_drift.py [--csv data/nvda.csv]
Rolling windows: reference = preceding 250 rows, current = next 20 rows, step 5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nvda import drift

ROOT = Path(__file__).resolve().parents[1]
DATA_STATS = ["psi_returns", "volatility_ratio", "volume_shift", "mean_return_tstat"]


def load(csv: Path | None) -> pd.DataFrame:
    path = csv or ROOT / "data" / "nvda.csv"
    if path.exists():
        return pd.read_csv(path)[["date", "open", "high", "low", "close", "volume"]]
    raw = pd.read_csv(ROOT / "_assignment" / "all_stocks_5yr.csv")
    raw = raw[raw["Name"] == "NVDA"]
    return raw[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def shift(cur: pd.DataFrame, kind: str) -> pd.DataFrame:
    cur = cur.copy()
    if kind == "none":
        return cur
    if kind == "volume_x3":
        cur["volume"] = cur["volume"] * 3
        return cur
    close = cur["close"].to_numpy(float)
    ret = np.diff(np.log(close))
    ret = ret * 2.5 if kind == "vol_x2.5" else ret + np.log(1.01)
    cur["close"] = np.concatenate([[close[0]], close[0] * np.exp(np.cumsum(ret))])
    return cur


def windows(df: pd.DataFrame, step: int = 5):
    for i in range(251, len(df) - 20, step):
        yield df.iloc[i - 251:i], df.iloc[i - 1:i + 20]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "evidence" / "drift_calibration.json")
    args = ap.parse_args()
    df = load(args.csv)
    kinds = ["none", "vol_x2.5", "volume_x3", "drift_+1pct_day"]
    stats = {k: [] for k in kinds}
    for ref, cur in windows(df):
        for k in kinds:
            s = drift.data_statistics(ref, shift(cur, k))
            if s:
                stats[k].append(s)
    thr = {n: drift.DRIFT_POLICY[n]["threshold"] for n in DATA_STATS}
    result = {"n_windows": len(stats["none"]), "thresholds": thr, "rates": {}}
    for k in kinds:
        rows = stats[k]
        per = {n: float(np.mean([r[n] > thr[n] for r in rows])) for n in DATA_STATS}
        per["any"] = float(np.mean([any(r[n] > thr[n] for n in DATA_STATS) for r in rows]))
        result["rates"][k] = per
    result["false_alarm_rate"] = result["rates"]["none"]
    result["detection_rate"] = {k: result["rates"][k] for k in kinds[1:]}
    perf = {n: drift.DRIFT_POLICY[n]["threshold"] for n in ("brier_excess", "calibration_gap")}
    result["performance_thresholds"] = perf
    result["quantiles_unshifted"] = {
        n: {q: float(np.quantile([r[n] for r in stats["none"]], q)) for q in (0.5, 0.9, 0.95, 0.99)}
        for n in DATA_STATS
    }
    result["quantiles_by_shift"] = {
        k: {n: {q: float(np.quantile([r[n] for r in stats[k]], q)) for q in (0.05, 0.1, 0.5)} for n in DATA_STATS}
        for k in kinds[1:]
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"windows: {result['n_windows']}")
    print(f"{'shift':18s}" + "".join(f"{n:>20s}" for n in DATA_STATS + ["any"]))
    for k in kinds:
        print(f"{k:18s}" + "".join(f"{result['rates'][k][n]:20.3f}" for n in DATA_STATS + ["any"]))
    print("(row 'none' = false-alarm rate; other rows = detection rate)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
