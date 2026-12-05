"""Agent behaviour with fakes (no network): idempotence, restart safety, validation, drift/retrain, evidence."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nvda import metrics as M
from nvda.agent import Agent
from nvda.client import AuthError, ConflictError, ContractError, TransientError
from nvda.config import Settings
from nvda.registry import ModelRegistry
from nvda.store import Store

TOKEN = "SECRET-TOKEN-XYZ"
HEX64 = set("0123456789abcdef")


class FakeModel:
    def predict_proba(self, X, base_rate=None):
        return np.array([[0.4, 0.6]] * len(X))


class Sim:
    """A tiny instructor: bars list, current event pointer, optional corruption of served bars."""

    def __init__(self, n=160, start=100):
        dates = pd.bdate_range("2021-01-01", periods=n).strftime("%Y-%m-%d")
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        self.bars = [{"date": d, "open": float(c), "high": float(c) * 1.01, "low": float(c) * 0.99,
                      "close": float(c), "volume": int(1_000_000 + 1000 * i)}
                     for i, (d, c) in enumerate(zip(dates, close, strict=True))]
        self.k = start - 1
        self.events = 0
        self.phase = "WAITING"
        self.corrupt: dict[str, dict] = {}
        self.deadline = datetime.now(UTC) + timedelta(seconds=90)
        self.mismatch = False

    def open(self):
        self.k += 1
        self.events += 1
        self.phase = "OPEN"
        self.deadline = datetime.now(UTC) + timedelta(seconds=90)

    def finish(self):
        self.k += 1
        self.phase = "FINISHED"

    def visible(self):
        out = []
        for b in self.bars[: self.k + 1]:
            b = dict(b)
            b.update(self.corrupt.get(b["date"], {}))
            out.append(b)
        return out

    @property
    def event_id(self):
        return f"evt-{self.events:04d}" if self.phase in ("OPEN", "CLOSED") else None

    def session(self):
        fin = self.phase == "FINISHED"
        return {"session_id": "s1", "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "as_of": self.bars[self.k]["date"] if self.phase != "WAITING" else None,
                "next_session": None if fin or self.phase == "WAITING" else self.bars[self.k + 1]["date"],
                "event_id": self.event_id,
                "deadline_utc": None if fin or self.phase == "WAITING" else self.deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "poll_seconds": 1}


class FakeClient:
    def __init__(self, sim: Sim):
        self.sim = sim
        self.post_fail: list[Exception] = []
        self.evidence_fail: list[Exception] = []
        self.attempt_payloads: list[dict] = []
        self.accepted: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.bars_calls = 0

    def get_session(self):
        return self.sim.session()

    def get_bars(self, limit):
        self.bars_calls += 1
        s = self.sim.session()
        eid = s["event_id"] + "-OTHER" if self.sim.mismatch and s["event_id"] else s["event_id"]
        return {"session_id": "s1", "event_id": eid, "as_of": s["as_of"], "bars": self.sim.visible()[-limit:]}

    def post_prediction(self, payload):
        self.attempt_payloads.append(json.loads(json.dumps(payload)))
        if self.post_fail:
            raise self.post_fail.pop(0)
        eid = payload["event_id"]
        if eid in self.accepted:
            return 200, self.accepted[eid], None
        self.accepted[eid] = {"receipt_id": f"r-{eid}", "accepted_at": "2026-12-05T10:00:00Z", "status": "ACCEPTED"}
        return 201, self.accepted[eid], None

    def post_agent_event(self, payload):
        if self.evidence_fail:
            raise self.evidence_fail.pop(0)
        self.evidence[payload["evidence_id"]] = payload
        return 201, {"receipt_id": "e-" + payload["evidence_id"], "accepted_at": "x", "status": "ACCEPTED"}, None


class FakeTrainer:
    def __init__(self, *script):
        self.script = list(script) or ["promote"]
        self.calls: list[dict] = []

    def __call__(self, df, registry, trigger, data_version, data_sha256, incumbent=None, params=None):
        mode = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        self.calls.append({"trigger": trigger, "data_version": data_version, "last": df["date"].iloc[-1], "mode": mode})
        base = {"outcome": mode, "version": None, "sha256": None, "gate": {}, "metrics": {}, "mlflow_run_id": None,
                "trained_through": None, "reason": mode}
        if mode in ("blocked", "failed"):
            return base
        rec = registry.save_candidate(FakeModel(), {"trained_through": df["date"].iloc[-1],
                                                    "data_sha256": data_sha256, "metrics": {"brier": 0.25}})
        passed = mode == "promote"
        if passed:
            registry.promote(rec["version"], "gate ok")
        else:
            registry.reject(rec["version"], "gate failed")
        base.update(outcome="promoted" if passed else "rejected", version=rec["version"], sha256=rec["sha256"],
                    trained_through=rec["trained_through"], gate={"passed": passed, "failed_checks": [] if passed else ["x"]},
                    metrics={"wf_brier": 0.25, "holdout_brier": 0.24, "incumbent_holdout_brier": 0.25},
                    reason="quality gate passed" if passed else "quality gate failed: x")
        return base


class FakeDrift:
    def __init__(self, detect_always=False):
        self.detect_dates: set[str] = set()
        self.detect_always = detect_always
        self.calls: list[dict] = []

    def __call__(self, reference, current, matured):
        self.calls.append({"ref": len(reference), "cur": len(current), "matured": list(matured)})
        det = self.detect_always or current["date"].iloc[-1] in self.detect_dates
        return {"detected": det, "sufficient": True, "reasons": ["fake shift"] if det else [],
                "data": {"return_psi": {"value": 0.5 if det else 0.01, "threshold": 0.2, "window": 20,
                                        "exceeded": det}}, "performance": {}}


def settings(tmp_path, mode="replay", dataset=None):
    return Settings(roll_no="T-1", data_mode=mode, dataset_path=dataset or tmp_path / "dev.csv",
                    market_api_url="http://x" if mode == "replay" else "", market_api_token=TOKEN if mode == "replay" else "",
                    session_id="s1" if mode == "replay" else "", poll_seconds=1, bars_limit=750,
                    evidence_path=tmp_path / "ev", model_dir=tmp_path / "models", mlflow_tracking_uri="",
                    http_timeout_seconds=1, log_level="INFO")


def write_csv(path, sim, n):
    pd.DataFrame(sim.bars[:n]).to_csv(path, index=False)


def seed_model(tmp_path, sim, idx=50):
    reg = ModelRegistry(tmp_path / "models")
    rec = reg.save_candidate(FakeModel(), {"trained_through": sim.bars[idx]["date"], "data_sha256": "d" * 64,
                                           "metrics": {}})
    reg.promote(rec["version"], "seed")
    return reg


@pytest.fixture
def env(tmp_path):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 100)
    seed_model(tmp_path, sim)

    def build(client=None, trainer=None, drift=None, **kw):
        client = client or FakeClient(sim)
        ag = Agent(settings(tmp_path), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"), client=client,
                   trainer=trainer or FakeTrainer(), drift_fn=drift or FakeDrift(), sleep=lambda s: None,
                   sync_retrain=True, **kw)
        ag.startup()
        return ag, client

    return sim, tmp_path, build


def step(sim, ag):
    sim.open()
    ag.tick()


def event_rec(ag, n):
    return ag.store.get_event(f"s1::evt-{n:04d}")


def actions(ag):
    return [(r["action"], r["outcome"]) for r in ag.store.read_jsonl("agent_events.jsonl")]


# ---------------------------------------------------------------------------------------------------
def test_offline_never_constructs_client(tmp_path, monkeypatch):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 120)
    seed_model(tmp_path, sim)

    def boom(*a, **k):
        raise AssertionError("client constructed in offline mode")

    monkeypatch.setattr("nvda.agent.MarketClient", boom)
    ag = Agent(settings(tmp_path, "offline"), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"),
               trainer=FakeTrainer(), drift_fn=FakeDrift())
    ag.startup()
    assert ag.client is None and ag.status()["state"] == "OFFLINE_IDLE" and ag.ready()
    latest = ag.latest_prediction()
    assert latest["status"] == "PREDICTED" and latest["as_of"] == sim.bars[119]["date"]
    assert (tmp_path / "ev" / "offline_predictions.jsonl").exists()
    assert ag.store.state["outbox"] == {}
    assert ag.deliver_outbox_once() == 0


def test_same_event_polled_three_times_one_decision(env):
    sim, _, build = env
    ag, client = build()
    sim.open()
    for _ in range(3):
        ag.tick()
    assert len(client.attempt_payloads) == 1
    assert len(ag.store.state["events"]) == 1
    assert event_rec(ag, 1)["status"] == "accepted" and ag.status()["state"] == "SUBMITTED"
    assert ag.status()["last_receipt_id"] == "r-evt-0001"
    p = client.attempt_payloads[0]
    assert p["status"] == "PREDICTED" and p["direction"] == "UP" and p["probability_up"] == 0.6
    assert p["model_version"] == "nvda-v1" and len(p["model_sha256"]) == 64 and set(p["model_sha256"]) <= HEX64
    assert p["trained_through"] <= p["as_of"] and len(p["data_sha256"]) == 64
    assert p["target_date"] == sim.bars[sim.k + 1]["date"] and p["roll_no"] == "T-1"


def test_restart_with_pending_payload_resends_identical_bytes(env):
    sim, _tmp_path, build = env
    ag1, c1 = build()
    c1.post_fail = [TransientError("down", 503) for _ in range(5)]
    sim.open()
    ag1.tick()
    assert event_rec(ag1, 1)["status"] == "pending" and len(c1.attempt_payloads) == 5
    stored = event_rec(ag1, 1)["payload"]
    lines = ag1.store.read_jsonl("predictions.jsonl")
    assert len(lines) == 5 and [r["attempt_no"] for r in lines] == [1, 2, 3, 4, 5]
    assert all(r["http_status"] == 503 and r["receipt"] is None for r in lines)
    # new process, same state dir; a *different* model state must not alter the decision
    ag2, c2 = build()
    ag2.tick()
    assert len(c2.attempt_payloads) == 1
    assert json.dumps(c2.attempt_payloads[0], sort_keys=True) == json.dumps(stored, sort_keys=True)
    assert json.dumps(c1.attempt_payloads[0], sort_keys=True) == json.dumps(stored, sort_keys=True)
    assert event_rec(ag2, 1)["status"] == "accepted"
    ag2.tick()
    assert len(c2.attempt_payloads) == 1


def test_retry_after_timeout_reuses_payload(env):
    sim, _, build = env
    ag, client = build()
    client.post_fail = [TransientError("timeout", None), TransientError("slow", 429)]
    sim.open()
    ag.tick()
    assert len(client.attempt_payloads) == 3
    assert len({json.dumps(p, sort_keys=True) for p in client.attempt_payloads}) == 1
    assert event_rec(ag, 1)["status"] == "accepted"
    codes = [r["http_status"] for r in ag.store.read_jsonl("predictions.jsonl")]
    assert codes == [None, 429, 201]


@pytest.mark.parametrize("exc,status", [(ConflictError("closed", 409), "rejected"),
                                        (ContractError("bad", 422), "rejected"),
                                        (AuthError("no", 401), "auth_failed")])
def test_non_transient_errors_are_not_retried(env, exc, status):
    sim, _, build = env
    ag, client = build()
    client.post_fail = [exc]
    sim.open()
    ag.tick()
    assert len(client.attempt_payloads) == 1 and event_rec(ag, 1)["status"] == status
    ag.tick()
    ag.tick()
    assert len(client.attempt_payloads) == 1 and not client.accepted


def test_closed_phase_recovers_receipt_with_identical_retry_once(env):
    sim, _, build = env
    ag, client = build()
    client.post_fail = [TransientError("t", 503) for _ in range(5)]
    sim.open()
    ag.tick()
    stored = json.dumps(event_rec(ag, 1)["payload"], sort_keys=True)
    sim.phase = "CLOSED"
    ag.tick()
    assert event_rec(ag, 1)["status"] == "accepted"
    assert json.dumps(client.attempt_payloads[-1], sort_keys=True) == stored
    assert ag.status()["state"] == "CLOSED"


def test_event_identity_mismatch_is_discarded(env):
    sim, _, build = env
    ag, client = build()
    sim.mismatch = True
    sim.open()
    ag.tick()
    assert ag.store.state["events"] == {} and client.attempt_payloads == []
    sim.mismatch = False
    ag.tick()
    assert event_rec(ag, 1)["status"] == "accepted"


def test_malformed_latest_bar_abstains_and_repair_replaces_history(env):
    sim, tmp_path, build = env
    ag, _client = build()
    bad = sim.bars[100]["date"]
    sim.corrupt = {bad: {"close": None}}
    sim.open()
    ag.tick()
    p = event_rec(ag, 1)["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["direction"] is None and p["probability_up"] is None and len(p["data_sha256"]) == 64
    assert bad not in set(ag.store.history()["date"])
    assert ("VALIDATE", "FAILED") in actions(ag) and ("ABSTAIN", "INVALID_DATA") in actions(ag)
    snap = tmp_path / "ev" / "snapshots" / "s1" / "evt-0001.json"
    original = snap.read_bytes()
    assert json.loads(original)["bars"][-1]["close"] is None
    sim.corrupt = {}
    step(sim, ag)
    assert snap.read_bytes() == original  # raw snapshot is immutable
    h = ag.store.history()
    assert bad in set(h["date"]) and h.loc[h.date == bad, "close"].iloc[0] == sim.bars[100]["close"]
    assert event_rec(ag, 2)["payload"]["status"] == "PREDICTED"


def test_labels_settle_only_when_target_bar_valid(env):
    sim, _, build = env
    ag, _ = build()
    sim.open()
    ag.tick()
    assert len(ag.store.state["open_predictions"]) == 1 and ag.store.state["matured"] == []
    nxt = sim.bars[101]["date"]
    sim.corrupt = {nxt: {"close": -5.0}}  # target bar arrives invalid
    step(sim, ag)
    assert ag.store.state["matured"] == []
    assert [o["event_id"] for o in ag.store.state["open_predictions"]] == ["evt-0001"]
    sim.corrupt = {}
    step(sim, ag)
    m = ag.store.state["matured"]
    assert len(m) == 1 and m[0]["label"] == int(sim.bars[101]["close"] > sim.bars[100]["close"])


def test_insufficient_data_abstains(tmp_path):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 10)
    sim.k = 29  # only 10 seeded + 30 snapshot rows would still be < 60
    client = FakeClient(sim)
    orig = client.get_bars
    client.get_bars = lambda limit: {**orig(limit), "bars": orig(limit)["bars"][-30:]}
    ag = Agent(settings(tmp_path), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"), client=client,
               trainer=FakeTrainer("failed"), drift_fn=FakeDrift(), sleep=lambda s: None, sync_retrain=True)
    ag.startup()
    sim.open()
    ag.tick()
    p = event_rec(ag, 1)["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INSUFFICIENT_DATA"


def test_no_model_uses_baseline_fallback(tmp_path):
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 100)
    client = FakeClient(sim)
    ag = Agent(settings(tmp_path), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"), client=client,
               trainer=FakeTrainer("failed"), drift_fn=FakeDrift(), sleep=lambda s: None, sync_retrain=True)
    ag.startup()
    assert ag.ready() and ag.status()["model_version"] == "baseline"
    sim.open()
    ag.tick()
    p = event_rec(ag, 1)["payload"]
    assert p["status"] == "PREDICTED" and p["model_version"] == "baseline" and p["reason_code"] == "OK"
    assert len(p["model_sha256"]) == 64 and 0.05 <= p["probability_up"] <= 0.95
    assert (tmp_path / "models" / "baseline.json").exists()


def test_drift_triggers_retrain_and_hot_swap(env):
    sim, _tmp_path, build = env
    drift = FakeDrift()
    drift.detect_dates = {sim.bars[102]["date"]}
    trainer = FakeTrainer("promote")
    ag, client = build(trainer=trainer, drift=drift)
    for _ in range(4):
        step(sim, ag)
    assert len(trainer.calls) == 1
    call = trainer.calls[0]
    assert call["trigger"]["kind"] == "drift" and call["last"] == sim.bars[102]["date"]
    assert call["data_version"] == f"replay-{sim.bars[102]['date']}"
    assert ag.model_version == "nvda-v2" and ag.registry.current()["version"] == "nvda-v2"
    assert event_rec(ag, 3)["payload"]["drift_detected"] is True
    assert event_rec(ag, 2)["payload"]["model_version"] == "nvda-v1"
    assert event_rec(ag, 3)["payload"]["trained_through"] <= event_rec(ag, 3)["payload"]["as_of"]
    assert event_rec(ag, 4)["payload"]["model_version"] == "nvda-v2"
    acts = [a for a, _ in actions(ag)]
    for needed in ("DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE"):
        assert needed in acts
    ag.deliver_outbox_once()
    promote = next(e for e in client.evidence.values() if e["action"] == "PROMOTE")
    assert promote["details"]["serving"]["verified"] is True
    assert promote["details"]["old_version"] == "nvda-v1" and promote["details"]["new_version"] == "nvda-v2"
    req = next(e for e in client.evidence.values() if e["action"] == "RETRAIN_REQUESTED")
    assert req["details"]["trigger_evidence_id"] in client.evidence
    assert 'nvda_model_info{{sha256="{}",version="nvda-v2"}}'.format(ag.record["sha256"]) in M.render()[0].decode() or \
        'version="nvda-v2"' in M.render()[0].decode()


def test_failing_gate_rejects_and_keeps_incumbent(env):
    sim, _, build = env
    drift = FakeDrift()
    drift.detect_dates = {sim.bars[100]["date"]}
    ag, _client = build(trainer=FakeTrainer("reject"), drift=drift)
    step(sim, ag)
    assert ag.model_version == "nvda-v1" and ag.registry.current()["version"] == "nvda-v1"
    assert ("QUALITY_CHECK", "FAILED") in actions(ag) and ("REJECT", "REJECTED") in actions(ag)
    assert ("PROMOTE", "PROMOTED") not in actions(ag)
    step(sim, ag)
    assert event_rec(ag, 2)["payload"]["model_version"] == "nvda-v1"


def test_blocked_retrain_resumes_automatically(env):
    sim, _, build = env
    drift = FakeDrift()
    drift.detect_dates = {sim.bars[100]["date"]}
    trainer = FakeTrainer("blocked", "promote")
    ag, _ = build(trainer=trainer, drift=drift)
    step(sim, ag)
    assert len(trainer.calls) == 1 and ag.store.state["retrain_pending_reason"]
    assert ag.store.state["blocked_attempts"] == 1 and ("TRAIN", "BLOCKED") in actions(ag)
    step(sim, ag)  # drift no longer detected, but the blocked attempt resumes by itself
    assert len(trainer.calls) == 2 and ag.model_version == "nvda-v2"
    assert ag.store.state["retrain_pending_reason"] is None


def test_persisting_alert_respects_cooldown(env):
    sim, _, build = env
    trainer = FakeTrainer("promote")
    ag, _ = build(trainer=trainer, drift=FakeDrift(detect_always=True))
    for _ in range(5):
        step(sim, ag)
    assert len(trainer.calls) == 1
    step(sim, ag)
    assert len(trainer.calls) == 2


def test_finished_settles_labels_and_stops_polling_bars(env):
    sim, _, build = env
    ag, client = build()
    sim.open()
    ag.tick()
    sim.finish()
    ag.tick()
    assert ag.status()["state"] == "FINISHED"
    assert ag.store.state["finished_at"] and len(ag.store.state["matured"]) == 1
    calls, posts = client.bars_calls, len(client.attempt_payloads)
    ag.tick()
    ag.tick()
    assert client.bars_calls == calls and len(client.attempt_payloads) == posts
    assert (ag.store.root / "snapshots" / "s1" / f"final-{sim.bars[101]['date']}.json").exists()


def test_waiting_warmup_merges_history_once(env):
    _sim, _, build = env
    ag, client = build()
    ag.tick()
    ag.tick()
    assert ag.status()["state"] == "WAITING" and client.bars_calls == 1
    assert len(ag.store.history()) >= 100 and client.attempt_payloads == []


def test_evidence_delivery_retries_and_records_receipts(env):
    sim, _tmp_path, build = env
    ag, client = build()
    client.evidence_fail = [TransientError("503", 503), ConflictError("dup", 409)]
    sim.open()
    ag.tick()
    step(sim, ag)
    pending = len(ag.store.outbox_pending())
    assert pending >= 2  # one DRIFT_CHECK per event
    ag.deliver_outbox_once()
    assert len(ag.store.outbox_pending()) == pending - 1  # first failed (kept), second rejected (409, not retried)
    ag._next_try.clear()
    ag.deliver_outbox_once()
    ag._next_try.clear()
    ag.deliver_outbox_once()
    assert ag.store.outbox_pending() == []
    drift = next(e for e in client.evidence.values() if e["action"] == "DRIFT_CHECK")
    assert set(drift) == {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                          "action", "outcome", "model_version", "details"}
    assert drift["event_id"] == "evt-0001" and drift["details"]["statistics"]["return_psi"]["threshold"] == 0.2
    assert len(drift["evidence_id"]) <= 128
    rec = ag.store.read_jsonl("agent_receipts.jsonl")
    assert any(r["http_status"] == 503 for r in rec) and any(r["http_status"] == 409 for r in rec)
    assert any(r["receipt"] for r in rec)
    for r in rec:
        assert {"payload", "http_status", "receipt", "timestamp_utc", "error"} <= set(r)


def test_evidence_after_cutoff_expires(env):
    sim, _, build = env
    ag, client = build()
    sim.open()
    ag.tick()
    ag.store.state["evidence_deadline_utc"] = (datetime.now(UTC) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ag.deliver_outbox_once()
    assert client.evidence == {} and ag.store.outbox_pending() == []


def test_required_log_fields_and_no_token_anywhere(env):
    sim, tmp_path, build = env
    ag, client = build()
    client.post_fail = [AuthError("bad token", 401)]
    sim.open()
    ag.tick()
    step(sim, ag)
    ag._next_try.clear()
    ag.deliver_outbox_once()
    for r in ag.store.read_jsonl("predictions.jsonl"):
        assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
                "receipt", "error"} <= set(r)
    for r in ag.store.read_jsonl("agent_events.jsonl"):
        assert {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome", "model_version",
                "details"} <= set(r)
    for f in (tmp_path / "ev").rglob("*"):
        if f.is_file():
            assert TOKEN not in f.read_text(encoding="utf-8", errors="ignore")


def test_auth_failed_event_is_retried_after_restart(env):
    sim, _, build = env
    ag1, c1 = build()
    c1.post_fail = [AuthError("no", 401)]
    sim.open()
    ag1.tick()
    assert event_rec(ag1, 1)["status"] == "auth_failed"
    ag2, c2 = build()
    ag2.tick()
    assert event_rec(ag2, 1)["status"] == "accepted"
    assert json.dumps(c2.attempt_payloads[0], sort_keys=True) == json.dumps(c1.attempt_payloads[0], sort_keys=True)


def test_drift_reference_is_data_up_to_model_cutoff(env):
    sim, _, build = env
    drift = FakeDrift()
    ag, _ = build(drift=drift)
    sim.open()
    ag.tick()
    c = drift.calls[0]
    assert c["ref"] == 51 and c["cur"] == 101  # trained_through = bars[50]; current = all <= as_of


def test_history_never_contains_rows_after_as_of(env):
    sim, tmp_path, build = env
    write_csv(tmp_path / "dev.csv", sim, 150)  # dev CSV extends beyond the replay position
    ag, _ = build()
    sim.open()
    ag.tick()
    assert ag.store.history()["date"].max() == sim.bars[100]["date"]


def test_initial_training_does_not_block_polling_in_replay(tmp_path):
    """Regression (found in the compose demo): events released while the first model trains were MISSED."""
    import threading
    sim = Sim()
    write_csv(tmp_path / "dev.csv", sim, 100)
    gate = threading.Event()
    inner = FakeTrainer("promote")

    def slow_trainer(*a, **kw):
        gate.wait(10)
        return inner(*a, **kw)

    ag = Agent(settings(tmp_path), Store(tmp_path / "ev"), ModelRegistry(tmp_path / "models"), client=FakeClient(sim),
               trainer=slow_trainer, drift_fn=FakeDrift(), sleep=lambda s: None, sync_retrain=False)
    ag.startup()  # returns immediately; training runs in the background
    assert ag.ready()
    sim.open()
    ag.tick()
    p = event_rec(ag, 1)["payload"]
    assert event_rec(ag, 1)["status"] == "accepted"
    assert p["status"] == "PREDICTED" and p["model_version"] == "baseline"
    gate.set()
    ag.join_retrain(10)
    sim.open()
    ag.tick()
    assert event_rec(ag, 2)["payload"]["model_version"] == "nvda-v1"
