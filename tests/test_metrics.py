from nvda import metrics

REQUIRED = [
    "nvda_predictions_total",
    "nvda_data_validation_failures_total",
    "nvda_drift_detected",
    "nvda_model_retrains_total",
    "nvda_prediction_latency_seconds",
    "nvda_submission_failures_total",
    "nvda_model_info",
    "nvda_drift_statistic",
    "nvda_events_processed_total",
    "nvda_agent_up",
    "nvda_last_event_timestamp_seconds",
    "nvda_retrain_blocked_total",
    "nvda_evidence_delivery_failures_total",
]


def test_render_has_all_names_before_any_event():
    body, ctype = metrics.render()
    text = body.decode()
    assert ctype.startswith("text/plain")
    for name in REQUIRED:
        assert name in text, name


def test_labelled_series_preinitialised():
    text = metrics.render()[0].decode()
    for s in ("PREDICTED", "ABSTAINED"):
        assert f'nvda_predictions_total{{status="{s}"}} ' in text
    for o in ("promoted", "rejected", "failed"):
        assert f'nvda_model_retrains_total{{outcome="{o}"}} ' in text


def test_counters_and_model_info():
    metrics.PREDICTIONS_TOTAL.labels(status="PREDICTED").inc()
    metrics.set_model_info("nvda-v1", "ab" * 32)
    metrics.PREDICTION_LATENCY_SECONDS.observe(0.2)
    text = metrics.render()[0].decode()
    assert 'nvda_model_info{sha256="' + "ab" * 32 + '",version="nvda-v1"} 1.0' in text
    assert 'version="none"' not in text
    assert "nvda_prediction_latency_seconds_bucket" in text
