"""Tests of the mock instructor API (phases, contract, scenarios)."""
from __future__ import annotations

import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mock_server.app import create_app

H = {"Authorization": "Bearer dev-token"}
SHA = "a" * 64


def make_csv(path, n=40):
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    rows = []
    for i, d in enumerate(dates):
        c = 100 + i * 0.5 + (i % 3)
        rows.append({"date": d, "open": c - 0.2, "high": c + 1, "low": c - 1, "close": c, "volume": 1_000_000 + i,
                     "Name": "NVDA"})
        rows.append({"date": d, "open": 5, "high": 6, "low": 4, "close": 5, "volume": 10, "Name": "AAPL"})
    pd.DataFrame(rows).to_csv(path, index=False)
    return list(dates)


@pytest.fixture
def env(tmp_path):
    csv = tmp_path / "d.csv"
    dates = make_csv(csv)

    def build(**kw):
        app = create_app(dataset=str(csv), events=kw.pop("events", 3), window=kw.pop("window", 90),
                         start_date=dates[30], **kw)
        return TestClient(app), app.state.mock, dates
    return build


def payload(sess, **over):
    p = {"schema_version": "1.0", "roll_no": "T-1", "session_id": sess["session_id"], "event_id": sess["event_id"],
         "symbol": "NVDA", "as_of": sess["as_of"], "target_date": sess["next_session"], "status": "PREDICTED",
         "direction": "UP", "probability_up": 0.6, "model_version": "nvda-v1", "model_sha256": SHA,
         "trained_through": sess["as_of"], "data_sha256": SHA, "drift_detected": False, "reason_code": "OK"}
    p.update(over)
    return p


def evidence(sess, eid="e1", **over):
    e = {"schema_version": "1.0", "roll_no": "T-1", "session_id": sess["session_id"], "event_id": sess["event_id"],
         "evidence_id": eid, "timestamp_utc": "2026-12-05T10:00:15Z", "action": "DRIFT_CHECK", "outcome": "OK",
         "model_version": None, "details": {"x": 1}}
    e.update(over)
    return e


def test_auth_required(env):
    c, _, _ = env()
    assert c.get("/v1/session").status_code == 401
    r = c.get("/v1/session", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401 and set(r.json()) == {"error_code", "message"}


def test_phase_transitions(env):
    c, _st, dates = env(events=2)
    s = c.get("/v1/session", headers=H).json()
    assert s["phase"] == "WAITING" and s["event_id"] is None and s["as_of"] is None and s["mode"] == "REPLAY"
    b = c.get("/v1/bars?limit=5", headers=H).json()
    assert b["event_id"] is None and len(b["bars"]) == 5 and b["bars"][-1]["date"] == dates[30]
    s = c.post("/mock/advance").json()
    assert s["phase"] == "OPEN" and s["event_id"] == "evt-0001" and s["as_of"] == dates[31]
    assert s["next_session"] == dates[32] and s["deadline_utc"].endswith("Z")
    assert c.get("/v1/bars", headers=H).json()["bars"][-1]["date"] == dates[31]
    c.post("/mock/close")
    assert c.get("/v1/session", headers=H).json()["phase"] == "CLOSED"
    c.post("/mock/advance")
    s = c.post("/mock/advance").json()
    assert s["phase"] == "FINISHED" and s["event_id"] is None and s["next_session"] is None
    assert s["deadline_utc"] is None and s["as_of"] == dates[33] and s["evidence_deadline_utc"]
    assert c.get("/v1/bars?limit=1", headers=H).json()["bars"][0]["date"] == dates[33]
    assert c.post("/mock/advance").status_code == 409


def test_natural_close_by_deadline(env):
    c, _, _ = env(window=0.2)
    c.post("/mock/advance")
    assert c.get("/v1/session", headers=H).json()["phase"] == "OPEN"
    time.sleep(0.35)
    assert c.get("/v1/session", headers=H).json()["phase"] == "CLOSED"


def test_bars_limit_validation(env):
    c, _, _ = env()
    for lim in ("0", "1501", "x"):
        assert c.get(f"/v1/bars?limit={lim}", headers=H).status_code == 422


def test_prediction_lifecycle(env):
    c, _, _ = env()
    s = c.post("/mock/advance").json()
    p = payload(s)
    r = c.post("/v1/predictions", json=p, headers=H)
    assert r.status_code == 201 and r.json()["status"] == "ACCEPTED"
    r2 = c.post("/v1/predictions", json=p, headers=H)
    assert r2.status_code == 200 and r2.json() == r.json()
    r3 = c.post("/v1/predictions", json=payload(s, probability_up=0.7), headers=H)
    assert r3.status_code == 409
    assert c.get("/mock/submissions").json()["count"] == 1


def test_prediction_validation_and_identity(env):
    c, _, _ = env()
    s = c.post("/mock/advance").json()
    assert c.post("/v1/predictions", json=payload(s, direction="DOWN"), headers=H).status_code == 422
    assert c.post("/v1/predictions", json=payload(s, probability_up=1.5, direction="UP"), headers=H).status_code == 422
    assert c.post("/v1/predictions", json=payload(s, status="ABSTAINED", direction=None, probability_up=None,
                                                  reason_code="OK"), headers=H).status_code == 422
    bad = payload(s)
    del bad["symbol"]
    assert c.post("/v1/predictions", json=bad, headers=H).status_code == 422
    assert c.post("/v1/predictions", json=payload(s, as_of="2019-01-01"), headers=H).status_code == 422
    assert c.post("/v1/predictions", json=payload(s, session_id="other"), headers=H).status_code == 403
    ab = payload(s, status="ABSTAINED", direction=None, probability_up=None, reason_code="DRIFT_UNSAFE")
    assert c.post("/v1/predictions", json=ab, headers=H).status_code == 201
    assert c.post("/v1/predictions", json=payload(s, roll_no="OTHER"), headers=H).status_code == 403


def test_prediction_after_close_or_stale_is_409(env):
    c, _, _ = env()
    s1 = c.post("/mock/advance").json()
    c.post("/mock/advance")  # evt-0001 now stale
    assert c.post("/v1/predictions", json=payload(s1), headers=H).status_code == 409
    s2 = c.get("/v1/session", headers=H).json()
    c.post("/mock/close")
    assert c.post("/v1/predictions", json=payload(s2), headers=H).status_code == 409


def test_agent_events(env):
    c, _, _ = env()
    s = c.post("/mock/advance").json()
    e = evidence(s)
    r = c.post("/v1/agent-events", json=e, headers=H)
    assert r.status_code == 201
    assert c.post("/v1/agent-events", json=e, headers=H).json() == r.json()
    assert c.post("/v1/agent-events", json=evidence(s, outcome="DETECTED"), headers=H).status_code == 409
    assert c.post("/v1/agent-events", json=evidence(s, "e2", action="BOGUS"), headers=H).status_code == 422
    assert c.post("/v1/agent-events", json=evidence(s, "x" * 129), headers=H).status_code == 422
    assert c.post("/v1/agent-events", json=evidence(s, "e3", details="no"), headers=H).status_code == 422
    assert c.post("/v1/agent-events", json=evidence(s, "e4", session_id="zzz"), headers=H).status_code == 403
    big = evidence(s, "e5", details={"blob": "x" * 70000})
    assert c.post("/v1/agent-events", json=big, headers=H).status_code == 413
    # after the event closes evidence is still accepted, and session-level events (null event) work
    c.post("/mock/close")
    assert c.post("/v1/agent-events", json=evidence(s, "e6", event_id=None), headers=H).status_code == 201
    assert c.post("/v1/agent-events", json=evidence(s, "e7"), headers=H).status_code == 201
    assert c.get("/mock/evidence").json()["count"] == 3


def test_malformed_then_repair(env):
    c, _, dates = env(events=3)
    c.post("/mock/scenario", json={"malformed": [1]})
    c.post("/mock/advance")
    bars = c.get("/v1/bars?limit=3", headers=H).json()["bars"]
    assert bars[-1]["close"] is None and bars[-1]["date"] == dates[31]
    c.post("/mock/advance")
    bars = c.get("/v1/bars?limit=3", headers=H).json()["bars"]
    assert all(b["close"] is not None for b in bars) and bars[-2]["date"] == dates[31]


@pytest.mark.parametrize("n,check", [
    (2, lambda b: b[-1]["volume"] < 0),
    (3, lambda b: b[-1]["high"] < b[-1]["low"]),
    (4, lambda b: [x["date"] for x in b].count(b[-1]["date"]) == 2),
])
def test_malformed_kinds(env, n, check):
    c, _, _ = env(events=6)
    c.post("/mock/scenario", json={"malformed": [1, 2, 3, 4][:n]})
    # events are 1-indexed; kind follows the position in the malformed list
    for _ in range(n):
        c.post("/mock/advance")
    c.post("/mock/scenario", json={"repair_next": False})
    bars = c.get("/v1/bars?limit=10", headers=H).json()["bars"]
    assert check(bars)


def test_drift_scenario_scales_volume_and_returns(env):
    c, st, _dates = env(events=3)
    c.post("/mock/scenario", json={"drift_from_event": 2, "return_scale": 3.0, "volume_scale": 5.0})
    c.post("/mock/advance")
    b1 = c.get("/v1/bars?limit=2", headers=H).json()["bars"]
    c.post("/mock/advance")
    b2 = c.get("/v1/bars?limit=2", headers=H).json()["bars"]
    real = {b["date"]: b for b in st.real}
    assert b1[-1]["volume"] == real[b1[-1]["date"]]["volume"]
    assert b2[-1]["volume"] == real[b2[-1]["date"]]["volume"] * 5
    r_real = real[b2[-1]["date"]]["close"] / real[b2[-2]["date"]]["close"] - 1
    r_new = b2[-1]["close"] / b2[-2]["close"] - 1
    assert r_new == pytest.approx(3 * r_real, rel=1e-3)
    assert b2[-1]["low"] <= b2[-1]["close"] <= b2[-1]["high"]


def test_failure_injection(env):
    c, _, _ = env()
    c.post("/mock/scenario", json={"rate_limit_every": 2})
    codes = [c.get("/v1/session", headers=H) for _ in range(4)]
    assert [r.status_code for r in codes] == [200, 429, 200, 429]
    assert codes[1].headers["retry-after"] == "1"
    c.post("/mock/scenario", json={"rate_limit_every": 0, "fail_rate_503": 1.0})
    assert c.get("/v1/session", headers=H).status_code == 503
    assert c.post("/mock/scenario", json={"bogus": 1}).status_code == 422
