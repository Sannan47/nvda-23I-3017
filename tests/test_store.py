"""Persistent store: JSONL logs, atomic state, outbox idempotence, history merge, immutable snapshots."""
from __future__ import annotations

import json

import pandas as pd

from nvda.store import Store


def bars(dates, close=10.0):
    return pd.DataFrame({"date": dates, "open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 100})


def test_jsonl_append_and_read(tmp_path):
    s = Store(tmp_path)
    s.append_jsonl("predictions.jsonl", {"a": 1, "text": "café"})
    s.append_jsonl("predictions.jsonl", {"a": 2})
    assert [r["a"] for r in s.read_jsonl("predictions.jsonl")] == [1, 2]
    raw = (tmp_path / "predictions.jsonl").read_bytes().decode("utf-8")
    assert raw.count("\n") == 2 and "café" in raw


def test_state_survives_restart_and_is_atomic(tmp_path):
    s = Store(tmp_path)
    s.put_event("s::evt-1", {"payload": {"x": 1}, "status": "pending", "receipt": None, "attempts": 0})
    s.update_event("s::evt-1", attempts=2)
    assert s.next_seq("k") == 1 and s.next_seq("k") == 2
    s2 = Store(tmp_path)
    assert s2.get_event("s::evt-1")["attempts"] == 2
    assert s2.next_seq("k") == 3
    assert not list((tmp_path / "state").glob("*.tmp"))


def test_corrupt_state_falls_back_to_defaults(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "state.json").write_text("{not json", encoding="utf-8")
    s = Store(tmp_path)
    assert s.state["events"] == {} and s.state["outbox"] == {}


def test_outbox_enqueue_is_idempotent(tmp_path):
    s = Store(tmp_path)
    assert s.enqueue_evidence("a", {"v": 1}) is True
    assert s.enqueue_evidence("a", {"v": 2}) is False
    assert s.state["outbox"]["a"]["payload"] == {"v": 1}
    assert len(s.outbox_pending()) == 1
    s.update_outbox("a", status="accepted", receipt={"receipt_id": "r"})
    assert Store(tmp_path).outbox_pending() == []


def test_history_merge_snapshot_authoritative(tmp_path):
    s = Store(tmp_path)
    s.set_history(bars(["2020-01-01", "2020-01-02", "2020-01-03"], 10.0))
    merged = s.merge_history(bars(["2020-01-03", "2020-01-04"], 20.0))
    assert list(merged["date"]) == ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
    assert merged.loc[merged.date == "2020-01-03", "close"].iloc[0] == 20.0
    assert merged.loc[merged.date == "2020-01-01", "close"].iloc[0] == 10.0
    assert list(Store(tmp_path).history()["date"]) == list(merged["date"])


def test_merge_history_max_date_drops_future_rows(tmp_path):
    s = Store(tmp_path)
    s.set_history(bars(["2020-01-01", "2020-01-09"]))
    merged = s.merge_history(bars(["2020-01-02", "2020-01-03"]), max_date="2020-01-03")
    assert merged["date"].max() == "2020-01-03"


def test_snapshot_never_overwritten(tmp_path):
    s = Store(tmp_path)
    p = s.save_snapshot("sess/1", "evt-0001", {"bars": [1]})
    first = p.read_bytes()
    s.save_snapshot("sess/1", "evt-0001", {"bars": [2, 3]})
    assert p.read_bytes() == first
    assert json.loads(first)["bars"] == [1]
    assert p.parent.parent.name == "snapshots"
