"""REST API shapes plus an end-to-end replay against the in-process mock instructor API."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mock_server.app import create_app as create_mock
from nvda.agent import Agent
from nvda.api import create_app
from nvda.client import MarketClient
from nvda.config import ConfigError
from nvda.registry import ModelRegistry
from nvda.store import Store
from tests.test_agent import FakeDrift, FakeTrainer, Sim, seed_model, settings, write_csv
from tests.test_client import ASGIBridge

REQUIRED_METRICS = ["nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                    "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"]


def offline_agent(tmp_path):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 120)
    seed_model(tmp_path, sim)
    ag = Agent(settings(tmp_path, "offline"), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"),
               trainer=FakeTrainer(), drift_fn=FakeDrift())
    return ag


def test_endpoints_before_and_after_startup(tmp_path):
    ag = offline_agent(tmp_path)
    with TestClient(create_app(agent=ag)) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "T-1"}
        assert c.get("/ready").status_code == 503 and c.get("/ready").json()["ready"] is False
        assert c.get("/prediction/latest").status_code == 404
        st = c.get("/agent/status").json()
        assert set(st) == {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                           "last_receipt_id"} and st["state"] == "STARTING" and st["last_event_id"] is None
        ag.startup()
        r = c.get("/ready")
        assert r.status_code == 200 and r.json() == {"ready": True, "model_version": "nvda-v1"}
        p = c.get("/prediction/latest")
        assert p.status_code == 200 and p.json()["status"] == "PREDICTED"
        assert c.get("/agent/status").json()["state"] == "OFFLINE_IDLE"
        m = c.get("/metrics")
        assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
        for name in REQUIRED_METRICS:
            assert name in m.text, name
        assert 'nvda_predictions_total{status="PREDICTED"}' in m.text


def test_replay_without_credentials_fails_loudly(monkeypatch, tmp_path):
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATA_MODE", "replay")
    monkeypatch.setenv("ROLL_NO", "T-1")
    with pytest.raises(ConfigError), TestClient(create_app()):
        pass


def test_offline_lifespan_from_environment(monkeypatch, tmp_path):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 120)
    seed_model(tmp_path, sim)
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("ROLL_NO", "T-1")
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "dev.csv"))
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "ev"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    with TestClient(create_app()) as c:
        for _ in range(100):
            if c.get("/ready").status_code == 200:
                break
            import time
            time.sleep(0.1)
        assert c.get("/ready").status_code == 200
        assert c.get("/agent/status").json()["state"] == "OFFLINE_IDLE"


DEV = Path(__file__).resolve().parent.parent / "data" / "nvda.csv"


@pytest.mark.skipif(not DEV.exists(), reason="dev dataset missing")
def test_end_to_end_replay_against_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    full = pd.read_csv(DEV)
    dates = list(full["date"])
    full.to_csv(tmp_path / "mock.csv", index=False)
    full.iloc[:900].to_csv(tmp_path / "dev.csv", index=False)
    mock = create_mock(dataset=str(tmp_path / "mock.csv"), events=3, start_date=dates[1000], window=60,
                       roll_no="T-1", session_id="s1", token="tok")
    tc = TestClient(mock)
    client = MarketClient("http://mock", "tok", transport=ASGIBridge(tc))
    s = settings(tmp_path)
    ag = Agent(s, Store(s.evidence_path), ModelRegistry(s.model_dir), client=client, sleep=lambda x: None,
               sync_retrain=True)
    ag.startup()
    assert ag.model_version == "nvda-v1", ag.store.read_jsonl("agent_events.jsonl")[-3:]
    ag.tick()
    assert ag.status()["state"] == "WAITING"
    for n in range(1, 4):
        assert tc.post("/mock/advance").status_code == 200
        ag.tick()
        assert ag.store.get_event(f"s1::evt-{n:04d}")["status"] == "accepted"
    tc.post("/mock/advance")  # final bar -> FINISHED
    ag.tick()
    assert ag.status()["state"] == "FINISHED"
    ag.deliver_outbox_once()
    preds = ag.store.read_jsonl("predictions.jsonl")
    assert len(preds) == 3 and all(p["http_status"] == 201 and p["receipt"]["receipt_id"] for p in preds)
    assert {p["payload"]["status"] for p in preds} == {"PREDICTED"}
    subs = tc.get("/mock/submissions").json()
    assert len(subs if isinstance(subs, list) else subs.get("submissions", subs)) >= 3
    receipts = ag.store.read_jsonl("agent_receipts.jsonl")
    assert sum(1 for r in receipts if r["payload"]["action"] == "DRIFT_CHECK" and r["http_status"] == 201) == 3
    assert ag.store.state["matured"], "labels should have matured"
    blob = "".join(f.read_text(encoding="utf-8", errors="ignore") for f in (tmp_path / "ev").rglob("*") if f.is_file())
    assert "tok\"" not in blob and "Bearer" not in blob
    json.dumps(ag.status())
