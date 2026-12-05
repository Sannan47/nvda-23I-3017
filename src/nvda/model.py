"""Models, calibrated-shrinkage predictors, walk-forward evaluation and the promotion quality gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nvda import policy
from nvda.features import build_features, build_labels, make_training_set

# Chosen by walk-forward Brier (see evidence/model_selection.json and DECISIONS.md).
DEFAULT_PARAMS: dict = {"family": "logistic", "C": 0.05, "shrink": 0.5}


# --- baseline & scoring ------------------------------------------------------------------------
def baseline_probability(y) -> float:
    """UP fraction of the last BASELINE_WINDOW labels, clipped to BASELINE_CLIP; 0.5 if empty."""
    arr = np.asarray(pd.Series(y).dropna(), dtype=float)[-policy.BASELINE_WINDOW:]
    if arr.size == 0:
        return 0.5
    lo, hi = policy.BASELINE_CLIP
    return float(min(max(arr.mean(), lo), hi))


def brier(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def _clip(p):
    lo, hi = policy.PROB_CLIP
    return np.clip(p, lo, hi)


def rolling_baseline(y_all: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Baseline prob for each position: UP fraction of up to 60 labels strictly before it."""
    lo, hi = policy.BASELINE_CLIP
    out = []
    for pos in positions:
        window = y_all[max(0, pos - policy.BASELINE_WINDOW):pos]
        out.append(0.5 if len(window) == 0 else min(max(float(np.mean(window)), lo), hi))
    return np.asarray(out)


# --- estimators --------------------------------------------------------------------------------
class ConstantBaseline:
    """Predicts the clipped UP rate of the last 60 training labels."""

    def fit(self, X, y):
        self.base_rate_ = baseline_probability(y)
        self.feature_names_ = list(getattr(X, "columns", FEATURES_FALLBACK))
        return self

    def predict_proba(self, X, base_rate=None):
        p = np.full(len(X), self.base_rate_ if base_rate is None else base_rate)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """P(UP) per row (lets MLflow log a reloadable python_function flavour)."""
        return self.predict_proba(X)[:, 1]


FEATURES_FALLBACK: list[str] = []


class ShrunkClassifier:
    """p = (1 - w) * baseline + w * p_estimator; heavy shrinkage toward the UP-rate baseline."""

    def __init__(self, estimator, shrink: float = 0.5):
        self.estimator = estimator
        self.shrink = shrink

    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.base_rate_ = baseline_probability(y)
        self.feature_names_ = list(getattr(X, "columns", []))
        return self

    def predict_proba(self, X, base_rate=None):
        base = self.base_rate_ if base_rate is None else base_rate
        raw = self.estimator.predict_proba(X)[:, 1]
        p = _clip((1 - self.shrink) * base + self.shrink * raw)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """P(UP) per row (lets MLflow log a reloadable python_function flavour)."""
        return self.predict_proba(X)[:, 1]


def _build_estimator(params: dict):
    family = params.get("family", "logistic")
    if family == "baseline":
        return ConstantBaseline()
    if family == "logistic":
        lr = LogisticRegression(C=params.get("C", 0.05), max_iter=1000)
        return ShrunkClassifier(make_pipeline(StandardScaler(), lr), shrink=params.get("shrink", 0.5))
    if family == "hgb":
        hgb = HistGradientBoostingClassifier(max_depth=params.get("max_depth", 2), max_iter=params.get("max_iter", 60),
                                             learning_rate=params.get("learning_rate", 0.03),
                                             l2_regularization=params.get("l2", 5.0),
                                             min_samples_leaf=params.get("min_samples_leaf", 40), random_state=0)
        return ShrunkClassifier(hgb, shrink=params.get("shrink", 0.3))
    raise ValueError(f"unknown model family {family!r}")


def fit_model(X, y, params: dict | None = None):
    est = _build_estimator({**DEFAULT_PARAMS, **(params or {})})
    return est.fit(X, y)


def predict_proba_up(model, df: pd.DataFrame) -> float:
    """P(up) for the LAST row of df, clipped to PROB_CLIP and finite. The baseline component is
    refreshed from the labels visible in df (UP rate of its last 60 labeled transitions)."""
    X = build_features(df).iloc[[-1]]
    if X.isna().any(axis=None):
        raise ValueError("insufficient history to build features for the last row")
    labels = build_labels(df).dropna()
    base = baseline_probability(labels) if len(labels) else None
    p = float(model.predict_proba(X, base_rate=base)[0, 1])
    if not np.isfinite(p):
        raise ValueError("non-finite probability")
    return float(_clip(p))


# --- evaluation --------------------------------------------------------------------------------
def _safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 and np.ptp(p) > 0 else 0.5


def _summarise(y, p, base) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    b = brier(y, p)
    bb = brier(y, base)
    pred = (p > 0.5).astype(int)
    return {
        "brier": b,
        "baseline_brier": bb,
        "brier_skill": float(1 - b / bb) if bb > 0 else 0.0,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": _safe_auc(y, p),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "n_test": len(y),
    }


def walk_forward_splits(n: int, n_folds: int = 5, test_size: int = 60, min_train: int = 120):
    """Expanding-window splits over the last n_folds*test_size rows; test strictly after train."""
    start = n - n_folds * test_size
    while start < min_train and n_folds > 1:
        n_folds -= 1
        start = n - n_folds * test_size
    if start < min_train:
        return []
    return [(np.arange(0, start + k * test_size), np.arange(start + k * test_size, start + (k + 1) * test_size))
            for k in range(n_folds)]


def walk_forward_evaluate(df: pd.DataFrame, params: dict | None = None, n_folds: int = 5, test_size: int = 60) -> dict:
    X, y, _ = make_training_set(df)
    yv = y.to_numpy()
    splits = walk_forward_splits(len(X), n_folds, test_size)
    if not splits:
        raise ValueError("not enough labeled rows for walk-forward evaluation")
    ys, ps, bs = [], [], []
    for tr, te in splits:
        assert tr.max() < te.min()
        m = fit_model(X.iloc[tr], y.iloc[tr], params)
        ps.append(m.predict_proba(X.iloc[te], base_rate=None)[:, 1])
        ys.append(yv[te])
        bs.append(rolling_baseline(yv, te))
    out = _summarise(np.concatenate(ys), np.concatenate(ps), np.concatenate(bs))
    out["coverage"] = 1.0
    out["n_folds"] = len(splits)
    return out


def holdout_scores(model_factory, df: pd.DataFrame, holdout_rows: int | None = None) -> dict:
    """Fit ``model_factory(X, y)`` on all labeled rows before the last ``holdout_rows`` and score those rows."""
    n_hold = holdout_rows or policy.GATE_HOLDOUT_ROWS
    X, y, _ = make_training_set(df)
    cut = len(X) - n_hold
    if cut < 1:
        raise ValueError("not enough labeled rows for a holdout")
    model = model_factory(X.iloc[:cut], y.iloc[:cut])
    return score_fitted(model, df, holdout_rows=n_hold)


def score_fitted(model, df: pd.DataFrame, holdout_rows: int | None = None) -> dict:
    """Score an already-fitted model on the last ``holdout_rows`` labeled rows."""
    n_hold = holdout_rows or policy.GATE_HOLDOUT_ROWS
    X, y, _ = make_training_set(df)
    cut = len(X) - n_hold
    yv = y.to_numpy()
    p = np.asarray(model.predict_proba(X.iloc[cut:])[:, 1], dtype=float)
    p = _clip(p)
    base = rolling_baseline(yv, np.arange(cut, len(X)))
    return {
        "brier": brier(yv[cut:], p),
        "baseline_brier": brier(yv[cut:], base),
        "prob_std": float(np.std(p)),
        "calibration_gap": float(abs(np.mean(p) - np.mean(yv[cut:]))),
        "n": len(p),
    }


def quality_gate(candidate_holdout: dict, incumbent_holdout: dict | None) -> tuple[bool, dict]:
    c = candidate_holdout
    checks = {
        "beats_baseline": {
            "value": c["brier"], "limit": c["baseline_brier"] + policy.GATE_MAX_BRIER_VS_BASELINE,
            "passed": bool(c["brier"] <= c["baseline_brier"] + policy.GATE_MAX_BRIER_VS_BASELINE),
        },
        "prob_std": {"value": c["prob_std"], "limit": policy.GATE_MIN_PROB_STD,
                     "passed": bool(c["prob_std"] >= policy.GATE_MIN_PROB_STD)},
        "calibration_gap": {"value": c["calibration_gap"], "limit": policy.GATE_MAX_ABS_CALIBRATION_GAP,
                            "passed": bool(c["calibration_gap"] <= policy.GATE_MAX_ABS_CALIBRATION_GAP)},
    }
    if incumbent_holdout is not None:
        lim = incumbent_holdout["brier"] + policy.GATE_MAX_BRIER_VS_INCUMBENT
        checks["vs_incumbent"] = {"value": c["brier"], "limit": lim, "passed": bool(c["brier"] <= lim)}
    passed = all(v["passed"] for v in checks.values())
    failed = [k for k, v in checks.items() if not v["passed"]]
    return passed, {
        "passed": passed, "failed_checks": failed, "checks": checks,
        "candidate": dict(c), "incumbent": dict(incumbent_holdout) if incumbent_holdout else None,
        "thresholds": {k: getattr(policy, k) for k in dir(policy) if k.startswith("GATE_")},
    }


def select_family(df: pd.DataFrame, candidates: dict[str, dict] | None = None) -> dict:
    """Walk-forward comparison of the candidate families."""
    candidates = candidates or {
        "baseline": {"family": "baseline"},
        "logistic_C0.05_shrink1.0": {"family": "logistic", "C": 0.05, "shrink": 1.0},
        "logistic_C0.05_shrink0.5": {"family": "logistic", "C": 0.05, "shrink": 0.5},
        "logistic_C0.1_shrink0.5": {"family": "logistic", "C": 0.1, "shrink": 0.5},
        "logistic_C0.05_shrink0.3": {"family": "logistic", "C": 0.05, "shrink": 0.3},
        "hgb_shrink0.3": {"family": "hgb", "shrink": 0.3},
        "hgb_shrink0.5": {"family": "hgb", "shrink": 0.5},
    }
    return {name: {"params": p, **walk_forward_evaluate(df, p)} for name, p in candidates.items()}
