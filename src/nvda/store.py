"""Durable local store for the agent: JSONL evidence logs, atomic JSON state, history, raw snapshots.

Layout under ``evidence_dir``::

    predictions.jsonl  agent_events.jsonl  agent_receipts.jsonl  offline_predictions.jsonl
    snapshots/<session_id>/<name>.json     (immutable raw snapshots; never overwritten)
    state/state.json                       (atomic; events, outbox, labels, drift/retrain state)
    state/history.csv                      (valid bars history)

Everything is guarded by a single re-entrant lock. Tokens are never written (callers never pass them).
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from nvda.data import REQUIRED_COLUMNS, merge_history

DEFAULT_STATE: dict[str, Any] = {
    "events": {},                # "<session>::<event>" -> {payload,status,receipt,attempts,error,deadline_utc,...}
    "last_session": None,
    "open_predictions": [],      # awaiting labels
    "matured": [],               # settled predictions with labels
    "drift_active": False,
    "last_alert_event": None,    # event counter value of the last retrain request
    "event_counter": 0,
    "events_since_retrain": 0,
    "retrain_pending_reason": None,
    "blocked_attempts": 0,
    "outbox": {},                # "<session>::<evidence_id>" -> {payload,status,receipt,attempts,error}
    "seq": {},
    "warmup_done": [],
    "finished_at": None,
    "evidence_deadline_utc": None,
    "latest_prediction": None,
    "last_event_id": None,
    "last_receipt_id": None,
    "last_action": None,
    "drift_detected": False,
}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(name))[:120] or "x"


class Store:
    def __init__(self, evidence_dir: str | os.PathLike):
        self.root = Path(evidence_dir)
        self.state_dir = self.root / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.state_path = self.state_dir / "state.json"
        self.history_path = self.state_dir / "history.csv"
        self.state: dict[str, Any] = self._load_state()
        self._history: pd.DataFrame | None = None

    # --- state -----------------------------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        state = json.loads(json.dumps(DEFAULT_STATE))
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except (OSError, ValueError):
                pass  # unreadable state: start clean (the JSONL logs remain)
        return state

    def save(self) -> None:
        with self.lock:
            _atomic_write(self.state_path, json.dumps(self.state, sort_keys=True, default=str))

    def next_seq(self, key: str) -> int:
        with self.lock:
            n = int(self.state["seq"].get(key, 0)) + 1
            self.state["seq"][key] = n
            self.save()
            return n

    # --- JSONL -----------------------------------------------------------------------------
    def append_jsonl(self, name: str, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str, allow_nan=False) + "\n"
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with open(self.root / name, "a", encoding="utf-8", newline="") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def read_jsonl(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    # --- per-event records -----------------------------------------------------------------
    def get_event(self, key: str) -> dict | None:
        with self.lock:
            return self.state["events"].get(key)

    def put_event(self, key: str, record: dict) -> None:
        with self.lock:
            self.state["events"][key] = record
            self.save()

    def update_event(self, key: str, **fields: Any) -> dict:
        with self.lock:
            rec = self.state["events"][key]
            rec.update(fields)
            self.save()
            return rec

    # --- evidence outbox -------------------------------------------------------------------
    def enqueue_evidence(self, key: str, payload: dict) -> bool:
        """Persist a payload before any send. Idempotent: an existing key is never replaced."""
        with self.lock:
            if key in self.state["outbox"]:
                return False
            self.state["outbox"][key] = {"payload": payload, "status": "pending", "receipt": None,
                                         "attempts": 0, "error": None}
            self.save()
            return True

    def outbox_pending(self) -> list[tuple[str, dict]]:
        with self.lock:
            return [(k, v) for k, v in self.state["outbox"].items() if v["status"] == "pending"]

    def update_outbox(self, key: str, **fields: Any) -> None:
        with self.lock:
            self.state["outbox"][key].update(fields)
            self.save()

    # --- history ---------------------------------------------------------------------------
    def history(self) -> pd.DataFrame:
        with self.lock:
            if self._history is None:
                if self.history_path.exists():
                    try:
                        df = pd.read_csv(self.history_path, dtype={"date": str})
                        self._history = df[REQUIRED_COLUMNS].reset_index(drop=True)
                    except (OSError, ValueError, KeyError):
                        self._history = pd.DataFrame(columns=REQUIRED_COLUMNS)
                else:
                    self._history = pd.DataFrame(columns=REQUIRED_COLUMNS)
            return self._history.copy()

    def set_history(self, df: pd.DataFrame) -> None:
        with self.lock:
            df = df[REQUIRED_COLUMNS].reset_index(drop=True)
            _atomic_write(self.history_path, df.to_csv(index=False))
            self._history = df

    def merge_history(self, fresh_valid: pd.DataFrame, max_date: str | None = None) -> pd.DataFrame:
        """Merge a validated snapshot (authoritative for its covered dates); optionally drop rows after max_date."""
        with self.lock:
            merged = merge_history(self.history(), fresh_valid[REQUIRED_COLUMNS])
            if max_date is not None:
                merged = merged[merged["date"] <= max_date].reset_index(drop=True)
            self.set_history(merged)
            return merged.copy()

    # --- raw snapshots ---------------------------------------------------------------------
    def save_snapshot(self, session_id: str, name: str, body: Any) -> Path:
        """Write the exact received body once; an existing file is never overwritten."""
        path = self.root / "snapshots" / _safe_name(session_id) / f"{_safe_name(name)}.json"
        with self.lock:
            if not path.exists():
                _atomic_write(path, json.dumps(body, ensure_ascii=False, indent=1, default=str))
        return path
