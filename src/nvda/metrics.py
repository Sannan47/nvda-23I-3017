"""Prometheus metrics for the NVDA service (names are part of the assignment contract)."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry(auto_describe=True)

PREDICTION_STATUSES = ("PREDICTED", "ABSTAINED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed")
EVENT_OUTCOMES = ("processed", "submitted", "abstained", "invalid_data", "failed", "skipped")
DRIFT_STATISTICS = ("return_psi", "volume_psi", "volatility_ratio", "brier_gap")

PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total", "Accepted prediction records by status", ["status"], registry=REGISTRY
)
DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total", "Snapshots/bars that failed data validation", registry=REGISTRY
)
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 if actionable drift/bias is currently detected", registry=REGISTRY)
MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total", "Retraining attempts by outcome", ["outcome"], registry=REGISTRY
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing duration (excluding polling)",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
    registry=REGISTRY,
)
SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total", "Failed prediction submission attempts", registry=REGISTRY
)
MODEL_INFO = Gauge("nvda_model_info", "Currently serving model", ["version", "sha256"], registry=REGISTRY)
DRIFT_STATISTIC = Gauge("nvda_drift_statistic", "Latest drift statistic value", ["name"], registry=REGISTRY)
EVENTS_PROCESSED_TOTAL = Counter(
    "nvda_events_processed_total", "Events processed by outcome", ["outcome"], registry=REGISTRY
)
AGENT_UP = Gauge("nvda_agent_up", "1 if the agent loop is running", registry=REGISTRY)
LAST_EVENT_TIMESTAMP_SECONDS = Gauge(
    "nvda_last_event_timestamp_seconds", "Unix time of the last processed event", registry=REGISTRY
)
RETRAIN_BLOCKED_TOTAL = Counter(
    "nvda_retrain_blocked_total", "Retraining attempts blocked by insufficient safe labeled data", registry=REGISTRY
)
EVIDENCE_DELIVERY_FAILURES_TOTAL = Counter(
    "nvda_evidence_delivery_failures_total", "Failed central evidence deliveries", registry=REGISTRY
)


def _init_series() -> None:
    for s in PREDICTION_STATUSES:
        PREDICTIONS_TOTAL.labels(status=s)
    for o in RETRAIN_OUTCOMES:
        MODEL_RETRAINS_TOTAL.labels(outcome=o)
    for o in EVENT_OUTCOMES:
        EVENTS_PROCESSED_TOTAL.labels(outcome=o)
    for n in DRIFT_STATISTICS:
        DRIFT_STATISTIC.labels(name=n).set(0)
    DRIFT_DETECTED.set(0)
    AGENT_UP.set(0)
    LAST_EVENT_TIMESTAMP_SECONDS.set(0)
    MODEL_INFO.labels(version="none", sha256="none").set(1)


_init_series()


def set_model_info(version: str, sha256: str) -> None:
    """Expose exactly one serving-model series."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(version=version or "none", sha256=sha256 or "none").set(1)


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
