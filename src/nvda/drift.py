"""Drift detection: data-distribution drift and prediction-performance drift.

Only validated rows are ever passed in (malformed data is a data-quality issue, not drift).

Data drift compares the last ``ref_window`` 1-day log returns / log volumes of ``reference``
(the serving model's training window) with the last ``cur_window`` of ``current``. Any one of
four statistics exceeding its frozen threshold marks data drift. Performance drift looks at the
last ``window`` matured predictions: model Brier minus baseline Brier, or calibration gap.
Thresholds were calibrated with scripts/calibrate_drift.py (see evidence/drift_calibration.json).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

REF_WINDOW = 250
CUR_WINDOW = 20
MIN_REF_RETURNS = 100
MIN_CUR_RETURNS = 15
PERF_WINDOW = 30
MIN_MATURED = 15
BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)

DRIFT_POLICY: dict = {
    "psi_returns": {
        "statistic": "PSI of 1-day log returns, 10 reference-quantile bins, epsilon-smoothed",
        "threshold": 3.2,
        "window": {"reference": REF_WINDOW, "current": CUR_WINDOW},
        "min_rows": {"reference": MIN_REF_RETURNS, "current": MIN_CUR_RETURNS},
        "rationale": "PSI is biased high with only 20 current points in 10 bins (unshifted median ~1.0), so the threshold sits at the unshifted 99th percentile: 1.0% false alarms on 198 rolling NVDA windows; fires on 23% of 2.5x-volatility shifts (mostly a backstop).",
    },
    "volatility_ratio": {
        "statistic": "std(current returns)/std(reference returns); exceeded if > tau or < 1/tau",
        "threshold": 1.95,
        "window": {"reference": REF_WINDOW, "current": CUR_WINDOW},
        "min_rows": {"reference": MIN_REF_RETURNS, "current": MIN_CUR_RETURNS},
        "rationale": "Variance of a 20-day window is noisy and NVDA has volatility regimes; tau=1.95 gives 5.6% false alarms on unshifted history and detects 69% of 2.5x-volatility shifts (detection is far higher when the shift persists beyond the first 20 days).",
    },
    "volume_shift": {
        "statistic": "|mean log-volume(cur) - mean log-volume(ref)| / std log-volume(ref)",
        "threshold": 1.8,
        "window": {"reference": REF_WINDOW, "current": CUR_WINDOW},
        "min_rows": {"reference": MIN_REF_RETURNS, "current": MIN_CUR_RETURNS},
        "rationale": "Log-volume is the most separable signal: 1.8 reference std gives 1.5% false alarms and detects 95.5% of 3x volume shifts (log 3 = 1.1 is about 2.7 reference std).",
    },
    "mean_return_tstat": {
        "statistic": "|mean(current returns)| / (std(reference returns)/sqrt(n_cur))",
        "threshold": 2.5,
        "window": {"reference": REF_WINDOW, "current": CUR_WINDOW},
        "min_rows": {"reference": MIN_REF_RETURNS, "current": MIN_CUR_RETURNS},
        "rationale": "20-day mean return against reference sampling noise; 2.5 gives 4.0% false alarms and detects 61% of +1%/day drift shifts (0.5 reference std per day: only ~2.2 sigma over 20 days, so higher power needs a longer window).",
    },
    "brier_excess": {
        "statistic": "mean Brier(model) - mean Brier(baseline rule) over matured predictions",
        "threshold": 0.05,
        "window": PERF_WINDOW,
        "min_rows": MIN_MATURED,
        "rationale": "Model must not be materially worse than the instructor's baseline rule: excess Brier above 0.05 means systematic error (a constant coin-flip scores 0.25; confidently wrong scores far above). Needs >= 15 matured items, window 30.",
    },
    "calibration_gap": {
        "statistic": "|mean(probability_up) - mean(label)| over matured predictions",
        "threshold": 0.25,
        "window": PERF_WINDOW,
        "min_rows": MIN_MATURED,
        "rationale": "Mean predicted P(UP) differing from realised UP frequency by more than 0.25 over the last 30 matured items (binomial sd of a 30-sample mean is ~0.09, so 0.25 is ~2.8 sigma) signals systematic bias.",
    },
}


def _series(df: pd.DataFrame, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (log returns, log volumes of the same rows) over the last n returns."""
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(close) & (close > 0) & np.isfinite(vol) & (vol > 0)
    close, vol = close[ok], vol[ok]
    if len(close) < 2:
        return np.array([]), np.array([])
    ret = np.diff(np.log(close))
    lv = np.log(vol[1:])
    return ret[-n:], lv[-n:]


def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    edges = np.unique(edges)
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / len(cur)
    r = np.clip(r, eps, None)
    c = np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def data_statistics(reference: pd.DataFrame, current: pd.DataFrame) -> dict | None:
    """Raw data-drift statistics, or None if there are too few rows."""
    r_ret, r_lv = _series(reference, REF_WINDOW)
    c_ret, c_lv = _series(current, CUR_WINDOW)
    if len(r_ret) < MIN_REF_RETURNS or len(c_ret) < MIN_CUR_RETURNS:
        return None
    sd_r = float(np.std(r_ret, ddof=1))
    sd_c = float(np.std(c_ret, ddof=1)) if len(c_ret) > 1 else 0.0
    sd_lv = float(np.std(r_lv, ddof=1))
    if sd_r <= 0 or sd_lv <= 0:
        return None
    ratio = max(sd_c, 1e-12) / sd_r
    tau = max(ratio, 1.0 / ratio)  # symmetric: > 1 always, exceeded if > tau
    return {
        "psi_returns": _psi(r_ret, c_ret),
        "volatility_ratio": float(tau),
        "volume_shift": float(abs(c_lv.mean() - r_lv.mean()) / sd_lv),
        "mean_return_tstat": float(abs(c_ret.mean()) / (sd_r / math.sqrt(len(c_ret)))),
    }


def baseline_probability(labels: list[int]) -> float:
    """Instructor baseline: UP fraction of the last 60 labels clipped to [0.05, 0.95]; 0.5 if empty."""
    last = labels[-BASELINE_WINDOW:]
    if not last:
        return 0.5
    return float(min(max(sum(last) / len(last), BASELINE_CLIP[0]), BASELINE_CLIP[1]))


def performance_statistics(matured: list[dict]) -> dict | None:
    items = [m for m in matured if m.get("probability_up") is not None and m.get("label") is not None]
    if len(items) < MIN_MATURED:
        return None
    items = items[-PERF_WINDOW:]
    p = np.array([float(m["probability_up"]) for m in items])
    y = np.array([float(m["label"]) for m in items])
    # baseline: provided baseline_p if present, else rule over labels known before each item
    b = []
    all_labels = [int(m["label"]) for m in matured if m.get("label") is not None]
    offset = len(all_labels) - len(items)
    for i, m in enumerate(items):
        if m.get("baseline_p") is not None:
            b.append(float(m["baseline_p"]))
        else:
            b.append(baseline_probability(all_labels[: offset + i]))
    b = np.array(b)
    return {
        "brier_excess": float(np.mean((p - y) ** 2) - np.mean((b - y) ** 2)),
        "calibration_gap": float(abs(p.mean() - y.mean())),
        "n": len(items),
    }


def _entry(name: str, value: float) -> dict:
    thr = float(DRIFT_POLICY[name]["threshold"])
    return {
        "value": float(value),
        "threshold": thr,
        "window": DRIFT_POLICY[name]["window"],
        "exceeded": bool(value > thr),
    }


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, matured: list[dict]) -> dict:
    reasons: list[str] = []
    data: dict = {}
    perf: dict = {}
    data_ok = perf_ok = False
    data_hit = perf_hit = False

    ds = data_statistics(reference, current) if len(reference) and len(current) else None
    if ds is None:
        reasons.append(
            f"insufficient data for data drift (need >= {MIN_REF_RETURNS} reference and "
            f">= {MIN_CUR_RETURNS} current returns)"
        )
    else:
        data_ok = True
        for name, v in ds.items():
            data[name] = _entry(name, v)
            if data[name]["exceeded"]:
                data_hit = True
                reasons.append(
                    f"data drift: {name}={v:.4f} > {data[name]['threshold']}"
                )

    ps = performance_statistics(matured or [])
    if ps is None:
        reasons.append(f"insufficient matured predictions for performance drift (need >= {MIN_MATURED})")
    else:
        perf_ok = True
        for name in ("brier_excess", "calibration_gap"):
            perf[name] = _entry(name, ps[name])
            if perf[name]["exceeded"]:
                perf_hit = True
                reasons.append(f"performance drift: {name}={ps[name]:.4f} > {perf[name]['threshold']}")
        perf["n"] = int(ps["n"])

    sufficient = data_ok or perf_ok
    return {
        "detected": bool(data_hit or perf_hit),
        "sufficient": bool(sufficient),
        "data_drift": bool(data_hit),
        "performance_drift": bool(perf_hit),
        "data": data,
        "performance": perf,
        "reasons": reasons,
    }
