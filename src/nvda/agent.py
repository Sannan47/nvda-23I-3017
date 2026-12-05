"""Autonomous NVDA agent: listener, decision pipeline, idempotent submission, evidence outbox, retraining.

Agent states (``/agent/status`` field ``state``):
  STARTING          process up, loading state / model
  TRAINING_INITIAL  no promoted model found; training the first model from the development CSV
  WAITING           replay phase WAITING (warm-up done) or between events
  PROCESSING        an OPEN event is being fetched / validated / decided
  SUBMITTED         the current event has an accepted receipt
  CLOSED            replay phase CLOSED (only identical-payload receipt recovery happens)
  FINISHED          replay finished; prediction polling stopped, evidence delivery continues until the cutoff
  OFFLINE_IDLE      offline mode: one local decision written, never contacts the network
  ERROR             authentication/configuration failure (keeps polling with back-off, process stays alive)

Last-action strings (``last_action``) are ``<ACTION>:<OUTCOME>`` using the spec action enum
(FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT,
SUBMIT, ABSTAIN, ERROR).

Design rules: payloads are persisted before the first send and never regenerated; an accepted event is
never re-decided; polling never waits for training (retraining runs in its own thread); evidence
delivery runs in its own thread and never delays a prediction.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from nvda import metrics as M
from nvda import policy
from nvda.client import (
    AuthError,
    ClientError,
    ConflictError,
    ContractError,
    MarketClient,
    TransientError,
    call_with_retries,
)
from nvda.config import Settings
from nvda.data import REQUIRED_COLUMNS, canonical_sha256, file_sha256, load_bars_csv, validate_bars
from nvda.store import Store

log = logging.getLogger("nvda.agent")

EVIDENCE_ACTIONS = {"DRIFT_CHECK", "VALIDATE", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
                    "REJECT", "ABSTAIN", "ERROR"}
MAX_DETAILS_BYTES = 50_000
FINISHED_EVIDENCE_GRACE = timedelta(minutes=15)


def utcnow() -> datetime:
    return datetime.now(UTC)


def _fmt(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))  # py3.11+ parses a trailing Z
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _clean(obj: Any) -> Any:
    """Make an object strictly JSON-serialisable (numpy -> python, NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except (ValueError, AttributeError):
            return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def _shrink(obj: Any, n_list: int, n_str: int) -> Any:
    if isinstance(obj, dict):
        return {k: _shrink(v, n_list, n_str) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shrink(v, n_list, n_str) for v in obj[:n_list]]
    if isinstance(obj, str) and len(obj) > n_str:
        return obj[:n_str] + "...[truncated]"
    return obj


def fit_details(details: dict) -> dict:
    details = _clean(details)
    if len(json.dumps(details)) <= MAX_DETAILS_BYTES:
        return details
    for n_list, n_str in ((20, 500), (5, 200)):
        small = _shrink(details, n_list, n_str)
        small["truncated"] = True
        if len(json.dumps(small)) <= MAX_DETAILS_BYTES:
            return small
    return {"truncated": True, "keys": list(details)[:50]}


def _records(df: pd.DataFrame) -> list[dict]:
    return [{"date": str(r.date), "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in df.itertuples()]


class Agent:
    def __init__(self, settings: Settings, store: Store, registry, client: MarketClient | None = None,
                 trainer: Callable | None = None, drift_fn: Callable | None = None,
                 clock: Callable[[], datetime] = utcnow, sleep: Callable[[float], None] = time.sleep,
                 sync_retrain: bool = False):
        self.settings = settings
        self.store = store
        self.registry = registry
        self.client = client
        self._trainer = trainer
        self._drift_fn = drift_fn
        self.clock = clock
        self._sleep = sleep
        self.sync_retrain = sync_retrain
        self._model_lock = threading.RLock()
        self.model = None
        self.record: dict | None = None
        self.state_label = "STARTING"
        self.startup_done = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._retrain_running = False
        self._retrain_thread: threading.Thread | None = None
        self._next_try: dict[str, float] = {}
        self._force_wait: float | None = None
        self._last_error_ts = 0.0
        self._sid = settings.session_id or ("offline" if not settings.is_replay else "")
        self._baseline_info: dict | None = None
        self._outbox_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _key(self, session_id: str, ident: str | None) -> str:
        return f"{session_id}::{ident}"

    @property
    def model_version(self) -> str | None:
        with self._model_lock:
            return self.record["version"] if self.record else None

    def _snapshot_model(self):
        with self._model_lock:
            return self.model, (dict(self.record) if self.record else None)

    def _ts(self) -> str:
        return _fmt(self.clock())

    def log_event(self, action: str, outcome: str, event_id: str | None, details: dict | None = None,
                  model_version: Any = "__serving__", enqueue: bool = True) -> str | None:
        """Append to agent_events.jsonl and (replay only) enqueue central evidence. Returns evidence_id."""
        details = fit_details(details or {})
        if model_version == "__serving__":
            model_version = self.model_version
        sid = self._sid or "unknown"
        evidence_id = None
        want_evidence = (self.client is not None and enqueue and action in EVIDENCE_ACTIONS
                         and not (action == "VALIDATE" and outcome == "OK"))
        if want_evidence:
            n = self.store.next_seq(f"ev:{sid}:{event_id}:{action}")
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{n:02d}"[:128]
        record = {"timestamp_utc": self._ts(), "roll_no": self.settings.roll_no, "session_id": sid,
                  "event_id": event_id, "action": action, "outcome": outcome, "model_version": model_version,
                  "details": details}
        if evidence_id:
            record["evidence_id"] = evidence_id
        self.store.append_jsonl("agent_events.jsonl", record)
        with self.store.lock:
            self.store.state["last_action"] = f"{action}:{outcome}"
            self.store.save()
        if evidence_id:
            payload = {"schema_version": policy.SCHEMA_VERSION, "roll_no": self.settings.roll_no,
                       "session_id": sid, "event_id": event_id, "evidence_id": evidence_id,
                       "timestamp_utc": record["timestamp_utc"], "action": action, "outcome": outcome,
                       "model_version": model_version, "details": details}
            self.store.enqueue_evidence(self._key(sid, evidence_id), payload)
        return evidence_id

    def _set_model(self, model, record) -> None:
        with self._model_lock:
            self.model, self.record = model, record
        if record:
            M.set_model_info(record["version"], record["sha256"])

    def _ensure_client(self) -> None:
        if self.settings.is_replay and self.client is None:
            s = self.settings
            self.client = MarketClient(s.market_api_url, s.market_api_token, s.http_timeout_seconds)

    def _trainer_fn(self):
        if self._trainer is None:
            from nvda.train import run_training
            self._trainer = run_training
        return self._trainer

    def _drift(self, reference, current, matured) -> dict:
        try:
            if self._drift_fn is None:
                from nvda.drift import check_drift
                self._drift_fn = check_drift
            res = self._drift_fn(reference=reference, current=current, matured=matured)
            res = _clean(res)
            res.setdefault("detected", False)
            res.setdefault("sufficient", False)
            res.setdefault("reasons", [])
            return res
        except Exception as exc:
            log.exception("drift check failed")
            return {"detected": False, "sufficient": False, "data": {}, "performance": {},
                    "reasons": [f"drift check error: {type(exc).__name__}: {exc}"], "error": True}

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        st = self.store.state
        return {"roll_no": self.settings.roll_no, "last_event_id": st.get("last_event_id"),
                "state": self.state_label, "last_action": st.get("last_action"),
                "model_version": self.model_version or ("baseline" if self.startup_done.is_set() else None),
                "drift_detected": bool(st.get("drift_detected", False)),
                "last_receipt_id": st.get("last_receipt_id")}

    def ready(self) -> bool:
        return self.startup_done.is_set()

    def latest_prediction(self) -> dict | None:
        return self.store.state.get("latest_prediction")

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        t = threading.Thread(target=self._main, name="agent-main", daemon=True)
        self._threads.append(t)
        t.start()
        if self.settings.is_replay:
            o = threading.Thread(target=self._outbox_loop, name="agent-outbox", daemon=True)
            self._threads.append(o)
            o.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        if self._retrain_thread:
            self._retrain_thread.join(timeout=5)
        M.AGENT_UP.set(0)

    def join_retrain(self, timeout: float = 120) -> None:
        t = self._retrain_thread
        if t is not None:
            t.join(timeout)

    def _main(self) -> None:
        M.AGENT_UP.set(1)
        try:
            self.startup()
        except Exception as exc:
            log.exception("startup failed")
            self.state_label = "ERROR"
            self._safe_error("startup", exc)
            self.startup_done.set()  # baseline fallback keeps the service ready
        if not self.settings.is_replay:
            return
        while not self._stop.is_set():
            wait = self.settings.poll_seconds
            try:
                wait = self.tick()
            except AuthError as exc:
                self.state_label = "ERROR"
                self._safe_error("auth", exc, throttle=300)
                wait = 30
            except TransientError as exc:
                log.warning("transient polling error: %s", exc.message)
            except Exception as exc:
                log.exception("tick failed")
                self._safe_error("tick", exc, throttle=60)
            if self._force_wait:
                wait, self._force_wait = max(wait, self._force_wait), None
            self._stop.wait(max(0.05, float(wait)))

    def _safe_error(self, where: str, exc: Exception, throttle: float = 0) -> None:
        now = time.monotonic()
        if throttle and now - self._last_error_ts < throttle:
            return
        self._last_error_ts = now
        try:
            self.log_event("ERROR", type(exc).__name__, None,
                           {"where": where, "error": str(getattr(exc, "message", exc))[:500],
                            "http_status": getattr(exc, "status", None)})
        except Exception:
            log.exception("could not log error event")

    # ------------------------------------------------------------------ startup
    def startup(self) -> None:
        s = self.settings
        self._ensure_client()
        self.state_label = "STARTING"
        # events whose submission failed on authentication get another chance after a restart
        with self.store.lock:
            for rec in self.store.state["events"].values():
                if rec.get("status") == "auth_failed":
                    rec["status"] = "pending"
            self.store.save()
        valid, report = self._load_dev_csv()
        if len(valid) and (not s.is_replay or len(self.store.history()) == 0):
            self.store.set_history(valid)
        loaded = None
        try:
            loaded = self.registry.load_current()
        except Exception as exc:  # noqa: BLE001
            self._safe_error("load_current", exc)
        if loaded:
            self._set_model(*loaded)
            self.log_event("PROMOTE", "LOADED", None, {"version": loaded[1]["version"],
                           "sha256": loaded[1]["sha256"], "note": "serving model reloaded at startup"},
                           enqueue=False)
        else:
            self.state_label = "TRAINING_INITIAL"
            hist = self.store.history()
            if len(hist):
                trigger = {"kind": "initial", "source": str(s.dataset_path)}
                version = f"dev-csv@{hist['date'].iloc[-1]}"
                if s.is_replay and not self.sync_retrain:
                    # Replay: never block polling on training (an OPEN event released meanwhile would be
                    # MISSED). Train in the background; until a model is promoted, events are served by
                    # the documented baseline fallback.
                    self._retrain_running = True
                    self._retrain_thread = threading.Thread(
                        target=self._initial_worker, args=(hist, trigger, version),
                        name="agent-initial-train", daemon=True)
                    self._retrain_thread.start()
                else:
                    self._run_training_cycle(hist, trigger, None, version, enqueue_ok=True)
        self._baseline_record()  # make sure baseline.json exists for the fallback path
        if not s.is_replay:
            self._offline_decision(report)
            self.state_label = "OFFLINE_IDLE"
        else:
            self.state_label = "WAITING"
        self.startup_done.set()

    def _load_dev_csv(self):
        try:
            df = load_bars_csv(self.settings.dataset_path)
        except Exception as exc:  # noqa: BLE001
            self._safe_error("dataset", exc)
            return pd.DataFrame(columns=REQUIRED_COLUMNS), None
        report = validate_bars(_records(df) if len(df) else [])
        return report.valid, report

    # ------------------------------------------------------------------ baseline fallback
    def _baseline_record(self) -> dict:
        if self._baseline_info:
            return self._baseline_info
        spec = {"model": "baseline", "rule": "historical UP fraction over the latest labeled transitions",
                "window": policy.BASELINE_WINDOW, "clip": list(policy.BASELINE_CLIP),
                "label": "1 if close[t+1] > close[t] else 0"}
        text = json.dumps(spec, sort_keys=True, indent=1)
        path = Path(self.settings.model_dir) / "baseline.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(text, encoding="utf-8")
            sha = file_sha256(path)
        except OSError:
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._baseline_info = {"version": "baseline", "sha256": sha}
        return self._baseline_info

    # ------------------------------------------------------------------ decision
    def _decide(self, hist: pd.DataFrame, as_of: str, target_date: str | None, event_id: str | None,
                drift_detected: bool, data_sha: str | None, invalid_data: bool) -> tuple[dict, dict]:
        """Build the prediction envelope. Returns (envelope, context)."""
        from nvda.features import build_labels
        from nvda.model import baseline_probability, predict_proba_up

        hist = hist[hist["date"] <= as_of].reset_index(drop=True)
        model, rec = self._snapshot_model()
        ctx: dict[str, Any] = {"n_valid_rows": len(hist)}
        env = {"schema_version": policy.SCHEMA_VERSION, "roll_no": self.settings.roll_no,
               "session_id": self._sid, "event_id": event_id, "symbol": policy.SYMBOL, "as_of": as_of,
               "target_date": target_date, "status": "PREDICTED", "direction": None, "probability_up": None,
               "model_version": rec["version"] if rec else None,
               "model_sha256": rec["sha256"] if rec else None,
               "trained_through": min(rec["trained_through"], as_of) if rec and rec.get("trained_through") else None,
               "data_sha256": data_sha, "drift_detected": bool(drift_detected), "reason_code": "OK"}

        def abstain(code: str) -> tuple[dict, dict]:
            env.update({"status": "ABSTAINED", "direction": None, "probability_up": None, "reason_code": code})
            ctx["abstain_reason"] = code
            return env, ctx

        if invalid_data:
            return abstain("INVALID_DATA")
        if len(hist) < policy.MIN_HISTORY_ROWS:
            ctx["min_history_rows"] = policy.MIN_HISTORY_ROWS
            return abstain("INSUFFICIENT_DATA")
        p = None
        if model is not None and rec is not None:
            if rec.get("trained_through") and rec["trained_through"] > as_of:
                ctx["model_unavailable"] = (f"serving model trained_through {rec['trained_through']} "
                                            f"is after as_of {as_of}; using baseline")
            else:
                try:
                    p = predict_proba_up(model, hist)
                    ctx["source"] = "model"
                except Exception as exc:  # noqa: BLE001
                    ctx["model_unavailable"] = f"{type(exc).__name__}: {exc}"[:300]
        else:
            ctx["model_unavailable"] = "no loadable promoted model"
        if p is None:
            labels = build_labels(hist).dropna()
            p = float(baseline_probability(labels))
            base = self._baseline_record()
            env.update({"model_version": base["version"], "model_sha256": base["sha256"],
                        "trained_through": as_of})
            ctx["source"] = "baseline"
        if not math.isfinite(p):
            return abstain("MODEL_UNAVAILABLE")
        p = round(float(min(1.0, max(0.0, p))), 6)
        env.update({"probability_up": p, "direction": "UP" if p > 0.5 else "DOWN"})
        ctx["probability_up"] = p
        return env, ctx

    # ------------------------------------------------------------------ offline
    def _offline_decision(self, report) -> None:
        hist = self.store.history()
        if len(hist) == 0:
            self.log_event("ERROR", "NO_DATA", None, {"reason": "offline dataset empty or unreadable"})
            return
        as_of = hist["date"].iloc[-1]
        if report is not None:
            self.log_event("VALIDATE", "OK" if report.ok else "FAILED", None, report.summary())
        _, rec = self._snapshot_model()
        ref = hist[hist["date"] <= rec["trained_through"]] if rec and rec.get("trained_through") else hist
        drift = self._drift(ref, hist, [])
        self._record_drift(None, drift)
        data_sha = canonical_sha256(_records(hist.tail(self.settings.bars_limit)))
        env, ctx = self._decide(hist, as_of, None, None, drift["detected"], data_sha, False)
        env["session_id"] = self._sid
        self.log_event("PREDICT", env["status"], None, {**ctx, "mode": "offline"})
        self.store.append_jsonl("offline_predictions.jsonl",
                                {"timestamp_utc": self._ts(), "roll_no": self.settings.roll_no, "payload": env})
        with self.store.lock:
            self.store.state["latest_prediction"] = env
            self.store.state["last_event_id"] = None
            self.store.save()

    # ------------------------------------------------------------------ drift bookkeeping
    def _record_drift(self, event_id: str | None, drift: dict) -> str | None:
        detected = bool(drift.get("detected"))
        M.DRIFT_DETECTED.set(1 if detected else 0)
        for group in ("data", "performance"):
            for name, item in (drift.get(group) or {}).items():
                if isinstance(item, dict) and isinstance(item.get("value"), (int, float)):
                    M.DRIFT_STATISTIC.labels(name=str(name)).set(float(item["value"]))
        with self.store.lock:
            self.store.state["drift_detected"] = detected
            self.store.save()
        outcome = "DETECTED" if detected else ("CLEAR" if drift.get("sufficient") else "INSUFFICIENT")
        details = {"detected": detected, "sufficient": drift.get("sufficient"), "reasons": drift.get("reasons", []),
                   "statistics": drift.get("data", {}), "performance": drift.get("performance", {}),
                   "result": outcome}
        return self.log_event("DRIFT_CHECK", outcome, event_id, details)

    # ------------------------------------------------------------------ replay tick
    def tick(self) -> float:
        """One poll of the instructor API; returns the number of seconds to wait."""
        s = self.settings
        session = self.client.get_session()
        sid = session.get("session_id") or s.session_id
        self._sid = sid
        poll = float(session.get("poll_seconds") or s.poll_seconds)
        phase = session.get("phase")
        with self.store.lock:
            self.store.state["last_session"] = {k: session.get(k) for k in
                                                ("session_id", "phase", "as_of", "next_session", "event_id",
                                                 "deadline_utc", "poll_seconds", "evidence_deadline_utc")}
            if session.get("evidence_deadline_utc"):
                self.store.state["evidence_deadline_utc"] = session["evidence_deadline_utc"]
            self.store.save()
        if phase == "WAITING":
            self._warmup(session)
            self.state_label = "WAITING"
        elif phase == "OPEN":
            self._on_open(session)
        elif phase == "CLOSED":
            self._recover_pending(session)
            self.state_label = "CLOSED"
        elif phase == "FINISHED":
            self._on_finished(session)
            self.state_label = "FINISHED"
            return max(poll, 15.0)
        return poll

    def _warmup(self, session: dict) -> None:
        sid = self._sid
        key = f"{sid}::warmup"
        with self.store.lock:
            if key in self.store.state["warmup_done"]:
                return
        try:
            body = self.client.get_bars(self.settings.bars_limit)
        except TransientError:
            return
        bars = body.get("bars") or []
        last = max((b.get("date") for b in bars if isinstance(b, dict) and isinstance(b.get("date"), str)),
                   default=None)
        self.store.save_snapshot(sid, f"warmup-{body.get('as_of') or last}", body)
        report = validate_bars(bars)
        self.store.merge_history(report.valid)
        with self.store.lock:
            self.store.state["warmup_done"].append(key)
            self.store.save()
        self.log_event("FETCH", "WARMUP", None, {"n_bars": len(bars), "latest_date": last}, enqueue=False)
        if not report.ok:
            M.DATA_VALIDATION_FAILURES_TOTAL.inc(self._n_failures(report))
            self.log_event("VALIDATE", "FAILED", None, self._validation_details(report, "warmup"))

    def _on_open(self, session: dict) -> None:
        sid, event_id = self._sid, session.get("event_id")
        if not event_id:
            return
        key = self._key(sid, event_id)
        rec = self.store.get_event(key)
        if rec is None:
            self.state_label = "PROCESSING"
            self.process_event(session)
            rec = self.store.get_event(key)
        elif rec["status"] == "pending":
            self.state_label = "PROCESSING"
            self._submit(key, _parse_utc(session.get("deadline_utc")))
            rec = self.store.get_event(key)
        if rec and rec["status"] == "accepted":
            self.state_label = "SUBMITTED"

    def _recover_pending(self, session: dict | None, max_tries: int = 3) -> None:
        """After close: one identical retry per pending payload to recover a lost receipt (never a new decision)."""
        with self.store.lock:
            keys = [k for k, r in self.store.state["events"].items()
                    if r.get("status") == "pending" and r.get("recovery_attempts", 0) < max_tries]
        for key in keys:
            rec = self.store.get_event(key)
            self.store.update_event(key, recovery_attempts=rec.get("recovery_attempts", 0) + 1)
            self._submit(key, None, max_attempts=1)

    def _on_finished(self, session: dict) -> None:
        sid = self._sid
        with self.store.lock:
            done = self.store.state.get("finished_at")
        self._recover_pending(session)
        if done:
            return
        try:
            body = self.client.get_bars(self.settings.bars_limit)
        except TransientError:
            return
        bars = body.get("bars") or []
        as_of = session.get("as_of") or body.get("as_of")
        self.store.save_snapshot(sid, f"final-{as_of}", body)
        report = validate_bars(bars)
        hist = self.store.merge_history(report.valid)
        settled = self._settle(hist)
        with self.store.lock:
            self.store.state["finished_at"] = _fmt(self.clock())
            self.store.save()
        self.log_event("FETCH", "FINAL", None, {"n_bars": len(bars), "as_of": as_of,
                                                "labels_settled": settled}, enqueue=False)
        if not report.ok:
            M.DATA_VALIDATION_FAILURES_TOTAL.inc(self._n_failures(report))
            self.log_event("VALIDATE", "FAILED", None, self._validation_details(report, "final"))

    # ------------------------------------------------------------------ event processing
    @staticmethod
    def _n_failures(report) -> int:
        dup_only = set(report.duplicate_dates) - {i.get("date") for i in report.invalid}
        return max(1, len(report.invalid) + len(dup_only))

    @staticmethod
    def _validation_details(report, context: str) -> dict:
        d = report.summary()
        d["invalid"] = report.invalid[:20]
        d["context"] = context
        return d

    def _settle(self, hist: pd.DataFrame) -> int:
        close = dict(zip(hist["date"], hist["close"], strict=False))
        settled = 0
        with self.store.lock:
            still = []
            for item in self.store.state["open_predictions"]:
                a, t = item["as_of"], item["target_date"]
                if a in close and t in close:
                    self.store.state["matured"].append({**item, "label": int(close[t] > close[a])})
                    settled += 1
                else:
                    still.append(item)
            self.store.state["open_predictions"] = still
            self.store.state["matured"] = self.store.state["matured"][-300:]
            self.store.save()
        return settled

    def process_event(self, session: dict) -> dict | None:
        """FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT -> persist -> SUBMIT for a new OPEN event."""
        t0 = time.monotonic()
        s = self.settings
        sid, event_id, as_of = self._sid, session["event_id"], session.get("as_of")
        key = self._key(sid, event_id)
        deadline = _parse_utc(session.get("deadline_utc"))
        # (a) FETCH + identity verification
        try:
            body = self.client.get_bars(s.bars_limit)
        except TransientError as exc:
            log.warning("fetch failed (%s); will re-poll", exc.message)
            return None
        if (body.get("session_id") != session.get("session_id") or body.get("event_id") != event_id
                or body.get("as_of") != as_of):
            self.log_event("FETCH", "MISMATCH", event_id,
                           {"session": {"event_id": event_id, "as_of": as_of},
                            "bars": {"event_id": body.get("event_id"), "as_of": body.get("as_of")},
                            "action": "discarded; re-polling"}, enqueue=False)
            return None
        bars = body.get("bars") or []
        snap = self.store.save_snapshot(sid, event_id, body)
        data_sha = canonical_sha256(bars)
        self.log_event("FETCH", "OK", event_id, {"n_bars": len(bars), "data_sha256": data_sha,
                                                 "snapshot": str(snap), "as_of": as_of}, enqueue=False)
        # (b) VALIDATE
        report = validate_bars(bars)
        if not report.ok:
            M.DATA_VALIDATION_FAILURES_TOTAL.inc(self._n_failures(report))
            self.log_event("VALIDATE", "FAILED", event_id, self._validation_details(report, "event"))
        else:
            self.log_event("VALIDATE", "OK", event_id, report.summary())
        hist = self.store.merge_history(report.valid, max_date=as_of)
        asof_ok = bool((report.valid["date"] == as_of).any()) if len(report.valid) else False
        # (c) settle matured labels
        settled = self._settle(hist)
        with self.store.lock:
            st = self.store.state
            st["event_counter"] += 1
            st["events_since_retrain"] += 1
            matured = [{"probability_up": m["probability_up"], "label": m["label"],
                        "baseline_p": m.get("baseline_p")} for m in st["matured"]]
            self.store.save()
        # (d) DRIFT_CHECK
        _, rec = self._snapshot_model()
        ref = hist[hist["date"] <= rec["trained_through"]] if rec and rec.get("trained_through") else hist
        cur = hist[hist["date"] <= as_of]
        drift = self._drift(ref, cur, matured)
        drift_ev = self._record_drift(event_id, drift)
        self._maybe_retrain(event_id, as_of, drift, drift_ev)
        # (e) PREDICT
        target = session.get("next_session")
        if not target:
            self.log_event("ERROR", "NO_NEXT_SESSION", event_id, {"reason": "session has no next_session"})
            return None
        env, ctx = self._decide(hist, as_of, target, event_id, drift["detected"], data_sha, not asof_ok)
        env["session_id"] = sid
        self.log_event("PREDICT", env["status"], event_id, {**ctx, "labels_settled": settled,
                                                             "reason_code": env["reason_code"]},
                       model_version=env["model_version"], enqueue=False)
        if env["status"] == "ABSTAINED":
            self.log_event("ABSTAIN", env["reason_code"], event_id,
                           {**ctx, "invalid_summary": report.summary()}, model_version=env["model_version"])
        # (f) persist then SUBMIT
        self.store.put_event(key, {"payload": env, "status": "pending", "receipt": None, "attempts": 0,
                                   "error": None, "deadline_utc": session.get("deadline_utc"),
                                   "event_id": event_id, "recovery_attempts": 0,
                                   "baseline_p": ctx.get("baseline_p")})
        with self.store.lock:
            self.store.state["latest_prediction"] = env
            self.store.state["last_event_id"] = event_id
            if env["status"] == "PREDICTED":
                self.store.state["open_predictions"].append({
                    "event_id": event_id, "as_of": as_of, "target_date": target,
                    "probability_up": env["probability_up"], "baseline_p": self._baseline_p(hist),
                    "model_version": env["model_version"]})
            self.store.save()
        M.LAST_EVENT_TIMESTAMP_SECONDS.set(time.time())
        self._submit(key, deadline)
        M.PREDICTION_LATENCY_SECONDS.observe(time.monotonic() - t0)
        return env

    @staticmethod
    def _baseline_p(hist: pd.DataFrame) -> float | None:
        try:
            from nvda.features import build_labels
            from nvda.model import baseline_probability
            return float(baseline_probability(build_labels(hist).dropna()))
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------ submission
    def _submit(self, key: str, deadline: datetime | None, max_attempts: int = 5) -> None:
        rec = self.store.get_event(key)
        payload = rec["payload"]
        event_id = payload.get("event_id")

        def attempt():
            cur = self.store.get_event(key)
            n = cur["attempts"] + 1
            self.store.update_event(key, attempts=n)
            base = {"timestamp_utc": self._ts(), "roll_no": self.settings.roll_no,
                    "session_id": payload["session_id"], "event_id": event_id, "attempt_no": n,
                    "payload": payload}
            try:
                status, body, err = self.client.post_prediction(payload)
            except ClientError as exc:
                M.SUBMISSION_FAILURES_TOTAL.inc()
                self.store.append_jsonl("predictions.jsonl", {**base, "http_status": exc.status,
                                                              "receipt": None, "error": exc.message})
                raise
            self.store.append_jsonl("predictions.jsonl", {**base, "http_status": status,
                                                          "receipt": body, "error": err})
            return status, body

        try:
            status, body = call_with_retries(attempt, deadline, max_attempts=max_attempts, sleep=self._sleep,
                                             now=self.clock)
        except TransientError as exc:
            self.store.update_event(key, error=exc.message)
            self.log_event("SUBMIT", "TRANSIENT_FAILURE", event_id, {"error": exc.message, "status": exc.status},
                           enqueue=False)
            return
        except AuthError as exc:
            self.store.update_event(key, status="auth_failed", error=exc.message)
            self.state_label = "ERROR"
            self._force_wait = 30
            self.log_event("ERROR", "AUTH_ERROR", event_id, {"where": "submit", "error": exc.message,
                                                             "http_status": exc.status})
            M.EVENTS_PROCESSED_TOTAL.labels(outcome="failed").inc()
            return
        except ClientError as exc:
            kind = type(exc).__name__
            self.store.update_event(key, status="rejected", error=exc.message)
            self.log_event("ERROR" if not isinstance(exc, ConflictError) else "SUBMIT", kind.upper(), event_id,
                           {"where": "submit", "error": exc.message, "http_status": exc.status,
                            "body": exc.body, "note": "not retried"}, enqueue=True)
            M.EVENTS_PROCESSED_TOTAL.labels(outcome="failed").inc()
            if isinstance(exc, ContractError):
                log.error("contract error submitting %s: %s", event_id, exc.message)
            return
        if not isinstance(body, dict) or not body.get("receipt_id"):
            self.store.update_event(key, error="response without receipt_id")
            return
        self.store.update_event(key, status="accepted", receipt=body, error=None)
        with self.store.lock:
            self.store.state["last_receipt_id"] = body["receipt_id"]
            self.store.save()
        M.PREDICTIONS_TOTAL.labels(status=payload["status"]).inc()
        outcome = ("invalid_data" if payload.get("reason_code") == "INVALID_DATA" else
                   "abstained" if payload["status"] == "ABSTAINED" else "submitted")
        M.EVENTS_PROCESSED_TOTAL.labels(outcome=outcome).inc()
        self.log_event("SUBMIT", "ACCEPTED", event_id, {"http_status": status, "receipt_id": body["receipt_id"],
                                                        "attempts": self.store.get_event(key)["attempts"]},
                       enqueue=False)

    # ------------------------------------------------------------------ retraining
    def _maybe_retrain(self, event_id: str, as_of: str, drift: dict, drift_ev: str | None) -> None:
        detected = bool(drift.get("detected"))
        with self.store.lock:
            st = self.store.state
            reason = None
            if detected and not st["drift_active"]:
                reason = "new actionable drift alert"
            elif detected and st["events_since_retrain"] >= policy.RETRAIN_COOLDOWN_EVENTS:
                reason = "persisting drift alert after cooldown"
            if reason is None and st["retrain_pending_reason"]:
                reason = f"resuming blocked retraining ({st['retrain_pending_reason']})"
            st["drift_active"] = detected
            if reason and self._retrain_running:
                st["retrain_pending_reason"] = reason  # picked up by a later event once the running job ends
                reason = None
            self.store.save()
        if not reason:
            return
        trigger = {"kind": "drift", "reason": reason, "trigger_evidence_id": drift_ev, "event_id": event_id,
                   "as_of": as_of, "drift_reasons": drift.get("reasons", [])}
        with self.store.lock:
            self.store.state["retrain_pending_reason"] = None
            self.store.state["events_since_retrain"] = 0
            self.store.state["last_alert_event"] = self.store.state["event_counter"]
            self.store.save()
        req_ev = self.log_event("RETRAIN_REQUESTED", "REQUESTED", event_id,
                                {"trigger_evidence_id": drift_ev, "reason": reason, "as_of": as_of,
                                 "drift_reasons": drift.get("reasons", [])})
        trigger["request_evidence_id"] = req_ev
        df = self.store.history()
        df = df[df["date"] <= as_of].reset_index(drop=True)
        self._retrain_running = True
        if self.sync_retrain:
            self._retrain_worker(df, trigger, event_id, as_of)
        else:
            self._retrain_thread = threading.Thread(target=self._retrain_worker, name="agent-retrain",
                                                    args=(df, trigger, event_id, as_of), daemon=True)
            self._retrain_thread.start()

    def _initial_worker(self, df: pd.DataFrame, trigger: dict, data_version: str) -> None:
        try:
            self._run_training_cycle(df, trigger, None, data_version, enqueue_ok=True)
        except Exception as exc:
            log.exception("initial training crashed")
            M.MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self.log_event("TRAIN", "FAILED", None, {"error": f"{type(exc).__name__}: {exc}"[:500]})
        finally:
            self._retrain_running = False

    def _retrain_worker(self, df: pd.DataFrame, trigger: dict, event_id: str, as_of: str) -> None:
        try:
            self._run_training_cycle(df, trigger, event_id, f"replay-{as_of}", enqueue_ok=True)
        except Exception as exc:
            log.exception("retraining crashed")
            M.MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self.log_event("TRAIN", "FAILED", event_id, {"error": f"{type(exc).__name__}: {exc}"[:500]})
        finally:
            self._retrain_running = False

    def _run_training_cycle(self, df: pd.DataFrame, trigger: dict, event_id: str | None, data_version: str,
                            enqueue_ok: bool = True) -> dict:
        """TRAIN -> QUALITY_CHECK -> PROMOTE/REJECT with full evidence; hot-swaps the serving model."""
        data_sha = canonical_sha256(_records(df)) or "unavailable"
        incumbent, inc_rec = self._snapshot_model()
        self.log_event("TRAIN", "STARTED", event_id,
                       {"trigger": _clean(trigger), "data_version": data_version, "n_rows": len(df),
                        "label_cutoff": df["date"].iloc[-1] if len(df) else None,
                        "incumbent": inc_rec["version"] if inc_rec else None}, enqueue=False)
        try:
            res = self._trainer_fn()(df, self.registry, trigger, data_version, data_sha, incumbent=incumbent)
        except Exception as exc:  # noqa: BLE001
            res = {"outcome": "failed", "reason": f"{type(exc).__name__}: {exc}"[:500]}
        outcome = res.get("outcome")
        common = {"trigger": _clean(trigger), "trigger_evidence_id": trigger.get("trigger_evidence_id"),
                  "data_version": data_version, "data_sha256": data_sha,
                  "label_cutoff": res.get("trained_through"), "mlflow_run_id": res.get("mlflow_run_id"),
                  "reason": res.get("reason")}
        if outcome == "blocked":
            M.RETRAIN_BLOCKED_TOTAL.inc()
            with self.store.lock:
                self.store.state["blocked_attempts"] += 1
                if trigger.get("kind") != "initial":
                    self.store.state["retrain_pending_reason"] = res.get("reason") or "blocked"
                self.store.save()
            self.log_event("TRAIN", "BLOCKED", event_id, {**common, "note": "will resume automatically"})
            return res
        if outcome == "failed" or outcome not in ("promoted", "rejected"):
            M.MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self.log_event("TRAIN", "FAILED", event_id, common)
            return res
        metrics = {k: v for k, v in (res.get("metrics") or {}).items()}
        self.log_event("TRAIN", "OK", event_id, {**common, "candidate_version": res.get("version"),
                                                 "candidate_sha256": res.get("sha256"), "metrics": metrics},
                       model_version=res.get("version"))
        passed = outcome == "promoted"
        self.log_event("QUALITY_CHECK", "PASSED" if passed else "FAILED", event_id,
                       {"gate": res.get("gate"), "candidate_version": res.get("version"),
                        "incumbent_version": inc_rec["version"] if inc_rec else None,
                        "candidate_metrics": {k: v for k, v in metrics.items() if not k.startswith("incumbent_")},
                        "incumbent_metrics": {k: v for k, v in metrics.items() if k.startswith("incumbent_")},
                        "passed": passed, "trigger_evidence_id": trigger.get("trigger_evidence_id")},
                       model_version=res.get("version"))
        if passed:
            M.MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
            loaded = None
            try:
                loaded = self.registry.load_current()
            except Exception:
                log.exception("load after promote failed")
            if loaded:
                self._set_model(*loaded)
            serving = loaded[1] if loaded else None
            self.log_event("PROMOTE", "PROMOTED", event_id, {
                "old_version": inc_rec["version"] if inc_rec else None,
                "old_sha256": inc_rec["sha256"] if inc_rec else None,
                "new_version": res.get("version"), "new_sha256": res.get("sha256"),
                "serving": {"version": serving["version"] if serving else None,
                            "sha256": serving["sha256"] if serving else None,
                            "verified": bool(serving and serving["version"] == res.get("version")
                                             and serving["sha256"] == res.get("sha256"))},
                "trained_through": res.get("trained_through"), "reason": res.get("reason")},
                model_version=res.get("version"))
        else:
            M.MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
            self.log_event("REJECT", "REJECTED", event_id, {
                "candidate_version": res.get("version"), "candidate_sha256": res.get("sha256"),
                "reason": res.get("reason"), "gate": res.get("gate"),
                "serving": {"version": inc_rec["version"] if inc_rec else None,
                            "sha256": inc_rec["sha256"] if inc_rec else None, "note": "incumbent retained"}},
                model_version=inc_rec["version"] if inc_rec else None)
        return res

    # ------------------------------------------------------------------ evidence outbox
    def _outbox_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.deliver_outbox_once()
            except Exception:
                log.exception("outbox delivery error")
            self._stop.wait(1.0)

    def _evidence_cutoff(self) -> datetime | None:
        st = self.store.state
        cutoff = _parse_utc(st.get("evidence_deadline_utc"))
        if cutoff:
            return cutoff
        fin = _parse_utc(st.get("finished_at"))
        return fin + FINISHED_EVIDENCE_GRACE if fin else None

    def deliver_outbox_once(self) -> int:
        """Try every pending evidence item once. Returns the number accepted this pass."""
        if self.client is None:
            return 0
        if not self._outbox_lock.acquire(blocking=False):
            return 0
        try:
            accepted = 0
            cutoff = self._evidence_cutoff()
            for key, item in self.store.outbox_pending():
                now = self.clock()
                if cutoff and now > cutoff:
                    self.store.update_outbox(key, status="expired", error="evidence cutoff passed")
                    continue
                if self._next_try.get(key, 0) > time.monotonic():
                    continue
                payload = item["payload"]
                base = {"timestamp_utc": self._ts(), "roll_no": self.settings.roll_no,
                        "session_id": payload["session_id"], "event_id": payload["event_id"],
                        "evidence_id": payload["evidence_id"], "payload": payload}
                n = item["attempts"] + 1
                try:
                    status, body, err = self.client.post_agent_event(payload)
                except TransientError as exc:
                    self._deliver_fail(key, base, n, exc, "pending",
                                       max(exc.retry_after or 0, min(30, 2 ** min(n, 5))))
                    continue
                except AuthError as exc:
                    self._deliver_fail(key, base, n, exc, "pending", 30)
                    continue
                except ClientError as exc:
                    self._deliver_fail(key, base, n, exc, "rejected", 0)
                    continue
                if not isinstance(body, dict) or not body.get("receipt_id"):
                    self.store.update_outbox(key, attempts=n, error="response without receipt_id")
                    self._next_try[key] = time.monotonic() + 5
                    continue
                self.store.update_outbox(key, status="accepted", receipt=body, attempts=n, error=None)
                self.store.append_jsonl("agent_receipts.jsonl", {**base, "http_status": status,
                                                                 "receipt": body, "error": err})
                accepted += 1
            return accepted
        finally:
            self._outbox_lock.release()

    def _deliver_fail(self, key: str, base: dict, n: int, exc: ClientError, status: str, delay: float) -> None:
        M.EVIDENCE_DELIVERY_FAILURES_TOTAL.inc()
        self.store.update_outbox(key, attempts=n, status=status, error=exc.message)
        self.store.append_jsonl("agent_receipts.jsonl", {**base, "http_status": exc.status, "receipt": None,
                                                         "error": exc.message})
        if delay:
            self._next_try[key] = time.monotonic() + delay
