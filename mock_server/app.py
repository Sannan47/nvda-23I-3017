"""Mock of the instructor market API (contract v1 + v2 agent-events) for development and tests.

Run: python -m uvicorn mock_server.app:app --port 9000
NEVER point a graded replay at this; it exists only as a local stand-in.

Environment: MOCK_DATASET, MOCK_START_DATE, MOCK_EVENTS (10), MOCK_EVENT_WINDOW (90 s),
MOCK_EVENT_SECONDS (0 = manual /mock/advance), MOCK_TOKEN (dev-token), MOCK_SESSION_ID (mock-01),
MOCK_ROLL_NO (unset = accept any roll number, first one seen is then enforced), MOCK_POLL_SECONDS (5),
MOCK_EVIDENCE_SECONDS (600), MOCK_SCENARIO (JSON for the scenario knobs).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ABSTAIN_REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
PRED_KEYS = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
             "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
             "drift_detected", "reason_code"]
EVID_KEYS = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
             "outcome", "model_version", "details"]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_EVIDENCE_BYTES = 64 * 1024
MALFORMED_KINDS = ["null_close", "negative_volume", "high_below_low", "duplicate_date"]
DEFAULT_SCENARIO = {"malformed": [], "repair_next": True, "drift_from_event": None, "return_scale": 1.0,
                    "volume_scale": 1.0, "fail_rate_503": 0.0, "rate_limit_every": 0}


def _fmt(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_bars(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        alt = Path("_assignment/all_stocks_5yr.csv")
        if alt.exists():
            p = alt
    df = pd.read_csv(p)
    if "Name" in df.columns:
        df = df[df["Name"] == "NVDA"]
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in df.itertuples()]


def err(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status_code=status, headers=headers)


class MockState:
    def __init__(self, dataset: str | None = None, start_date: str | None = None, events: int | None = None,
                 window: float | None = None, token: str | None = None, session_id: str | None = None,
                 roll_no: str | None = None, poll_seconds: int | None = None, scenario: dict | None = None,
                 evidence_seconds: float | None = None):
        env = os.environ
        self.dataset = dataset or env.get("MOCK_DATASET") or "data/nvda.csv"
        self.real = load_bars(self.dataset)
        self.n_events = int(events if events is not None else env.get("MOCK_EVENTS", 10))
        if len(self.real) < self.n_events + 3:
            raise ValueError("dataset too short for requested events")
        start = start_date or env.get("MOCK_START_DATE")
        dates = [b["date"] for b in self.real]
        if start:
            if start not in dates:
                raise ValueError(f"MOCK_START_DATE {start} not in dataset")
            self.start_idx = dates.index(start)
        else:
            self.start_idx = len(self.real) - self.n_events - 2
        if self.start_idx + self.n_events + 1 >= len(self.real):
            raise ValueError("not enough rows after start date for requested events")
        self.window = float(window if window is not None else env.get("MOCK_EVENT_WINDOW", 90))
        self.token = token or env.get("MOCK_TOKEN", "dev-token")
        self.session_id = session_id or env.get("MOCK_SESSION_ID", "mock-01")
        self.roll_no = roll_no if roll_no is not None else env.get("MOCK_ROLL_NO")
        self.poll_seconds = int(poll_seconds if poll_seconds is not None else env.get("MOCK_POLL_SECONDS", 5))
        self.evidence_seconds = float(evidence_seconds if evidence_seconds is not None
                                      else env.get("MOCK_EVIDENCE_SECONDS", 600))
        self.lock = threading.RLock()
        self.scenario = dict(DEFAULT_SCENARIO)
        sc = scenario if scenario is not None else (json.loads(env["MOCK_SCENARIO"]) if env.get("MOCK_SCENARIO") else {})
        self.set_scenario(sc)
        self.reset()

    # -- scenario / lifecycle -------------------------------------------------------------------
    def set_scenario(self, sc: dict) -> dict:
        unknown = set(sc) - set(DEFAULT_SCENARIO)
        if unknown:
            raise ValueError(f"unknown scenario keys: {sorted(unknown)}")
        with self.lock:
            self.scenario.update(sc)
            self.scenario["malformed"] = [int(x) for x in self.scenario["malformed"]]
            self._requests = getattr(self, "_requests", 0)
            return dict(self.scenario)

    def reset(self) -> None:
        with self.lock:
            self.events_released = 0
            self.finished = False
            self.finished_at: datetime | None = None
            self.deadline: datetime | None = None
            self.served = [dict(b) for b in self.real[: self.start_idx + 1]]  # bars visible so far
            self.corruptions: dict[int, str] = {}
            self.predictions: dict[tuple, dict] = {}
            self.prediction_log: list[dict] = []
            self.evidence: dict[tuple, dict] = {}
            self.evidence_log: list[dict] = []
            self._requests = 0

    @property
    def visible_idx(self) -> int:
        return len(self.served) - 1

    def phase(self) -> str:
        if self.finished:
            return "FINISHED"
        if self.events_released == 0:
            return "WAITING"
        return "OPEN" if datetime.now(UTC) < self.deadline else "CLOSED"

    def event_id(self) -> str | None:
        if self.finished or self.events_released == 0:
            return None
        return f"evt-{self.events_released:04d}"

    def as_of(self) -> str | None:
        return self.served[-1]["date"] if self.events_released else None

    def next_session(self) -> str | None:
        if self.finished or self.events_released == 0:
            return None
        i = self.visible_idx + 1
        return self.real[i]["date"] if i < len(self.real) else None

    def _drifted(self, i: int, prev_close: float) -> dict:
        sc = self.scenario
        cur, prev = self.real[i], self.real[i - 1]
        ret = cur["close"] / prev["close"] - 1.0
        new_close = prev_close * (1.0 + ret * float(sc["return_scale"]))
        f = new_close / cur["close"]
        return {"date": cur["date"], "open": round(cur["open"] * f, 4), "high": round(cur["high"] * f, 4),
                "low": round(cur["low"] * f, 4), "close": round(new_close, 4),
                "volume": round(cur["volume"] * float(sc["volume_scale"]))}

    def advance(self) -> dict:
        with self.lock:
            if self.finished:
                raise RuntimeError("session already FINISHED")
            sc = self.scenario
            i = self.visible_idx + 1
            if i >= len(self.real):
                raise RuntimeError("dataset exhausted")
            if sc["repair_next"]:
                self.corruptions.clear()
            drift_from = sc["drift_from_event"]
            ev_no = self.events_released + 1
            if self.events_released >= self.n_events:  # final target-day bar becomes visible, no new event
                bar = dict(self.real[i])
                if drift_from is not None and ev_no >= int(drift_from):
                    bar = self._drifted(i, self.served[-1]["close"])
                self.served.append(bar)
                self.finished = True
                self.finished_at = datetime.now(UTC)
                self.deadline = None
                return self.session()
            bar = dict(self.real[i])
            if drift_from is not None and ev_no >= int(drift_from):
                bar = self._drifted(i, self.served[-1]["close"])
            self.served.append(bar)
            self.events_released = ev_no
            if ev_no in sc["malformed"]:
                self.corruptions[i] = MALFORMED_KINDS[sc["malformed"].index(ev_no) % len(MALFORMED_KINDS)]
            self.deadline = datetime.now(UTC) + timedelta(seconds=self.window)
            return self.session()

    def close_now(self) -> None:
        with self.lock:
            if self.events_released and not self.finished:
                self.deadline = datetime.now(UTC) - timedelta(seconds=1)

    # -- views ----------------------------------------------------------------------------------
    def session(self) -> dict:
        with self.lock:
            return {
                "session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase(),
                "as_of": self.as_of() if not self.finished else self.served[-1]["date"],
                "next_session": self.next_session(), "event_id": self.event_id(),
                "deadline_utc": _fmt(self.deadline) if self.deadline and not self.finished else None,
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": _fmt(self.finished_at + timedelta(seconds=self.evidence_seconds))
                if self.finished_at else None,
            }

    def bars(self, limit: int) -> list[dict]:
        with self.lock:
            out = [dict(b) for b in self.served]
            for idx, kind in sorted(self.corruptions.items(), reverse=True):
                pos = idx  # served[] index == dataset index
                if pos >= len(out):
                    continue
                if kind == "null_close":
                    out[pos]["close"] = None
                elif kind == "negative_volume":
                    out[pos]["volume"] = -abs(out[pos]["volume"]) - 1
                elif kind == "high_below_low":
                    out[pos]["high"], out[pos]["low"] = out[pos]["low"] - 1.0, out[pos]["high"] + 1.0
                elif kind == "duplicate_date":
                    dup = dict(out[pos])
                    dup["close"] = round(dup["close"] * 1.01, 4) if dup["close"] else 1.0
                    out.insert(pos + 1, dup)
            return out[-limit:]

    def state(self) -> dict:
        with self.lock:
            return {**self.session(), "events_released": self.events_released, "n_events": self.n_events,
                    "scenario": dict(self.scenario), "corruptions": {self.real[k]["date"]: v
                                                                   for k, v in self.corruptions.items()},
                    "n_predictions": len(self.predictions), "n_evidence": len(self.evidence),
                    "dataset": self.dataset, "requests": self._requests}


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_prediction(p: dict, st: MockState, ev_as_of: str | None, ev_target: str | None) -> str | None:
    """Return an error message (422) or None."""
    missing = [k for k in PRED_KEYS if k not in p]
    if missing:
        return f"missing keys: {missing}"
    if p["schema_version"] != "1.0":
        return "schema_version must be '1.0'"
    for k in ("roll_no", "session_id", "event_id", "symbol"):
        if not isinstance(p[k], str) or not p[k]:
            return f"{k} must be a non-empty string"
    if p["symbol"] != "NVDA":
        return "symbol must be NVDA"
    for k in ("as_of", "target_date", "trained_through"):
        v = p[k]
        if v is None and k == "trained_through" and p["status"] == "ABSTAINED":
            continue
        if not isinstance(v, str) or not DATE_RE.match(v):
            return f"{k} must be YYYY-MM-DD"
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            return f"{k} is not a valid date"
    if p["target_date"] <= p["as_of"]:
        return "target_date must be after as_of"
    if p["trained_through"] is not None and p["trained_through"] > p["as_of"]:
        return "trained_through must not exceed as_of"
    if ev_as_of is not None and p["as_of"] != ev_as_of:
        return f"as_of does not match event ({ev_as_of})"
    if ev_target is not None and p["target_date"] != ev_target:
        return f"target_date does not match next_session ({ev_target})"
    if not isinstance(p["drift_detected"], bool):
        return "drift_detected must be boolean"
    if not isinstance(p["reason_code"], str) or not p["reason_code"]:
        return "reason_code must be a non-empty string"
    for k in ("model_version",):
        if p[k] is not None and not isinstance(p[k], str):
            return f"{k} must be string or null"
    for k in ("model_sha256", "data_sha256"):
        if p[k] is not None and (not isinstance(p[k], str) or not HEX64.match(p[k])):
            return f"{k} must be 64 lowercase hex chars or null"
    if p["status"] == "PREDICTED":
        pu = p["probability_up"]
        if not _is_num(pu) or not 0.0 <= pu <= 1.0:
            return "probability_up must be a finite number in [0,1]"
        if p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
            return "direction inconsistent with probability_up (UP iff > 0.5)"
        if p["model_sha256"] is None or p["data_sha256"] is None or p["model_version"] is None:
            return "PREDICTED requires model_version, model_sha256 and data_sha256"
        if p["trained_through"] is None:
            return "PREDICTED requires trained_through"
    elif p["status"] == "ABSTAINED":
        if p["direction"] is not None or p["probability_up"] is not None:
            return "ABSTAINED requires null direction and probability_up"
        if p["reason_code"] not in ABSTAIN_REASONS:
            return f"reason_code must be one of {sorted(ABSTAIN_REASONS)}"
        if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
            return "data_sha256 may be null only for INVALID_DATA"
    else:
        return "status must be PREDICTED or ABSTAINED"
    return None


def validate_evidence(e: dict, st: MockState) -> str | None:
    missing = [k for k in EVID_KEYS if k not in e]
    if missing:
        return f"missing keys: {missing}"
    if e["schema_version"] != "1.0":
        return "schema_version must be '1.0'"
    if not isinstance(e["roll_no"], str) or not e["roll_no"]:
        return "roll_no must be a non-empty string"
    if not isinstance(e["session_id"], str) or not e["session_id"]:
        return "session_id must be a non-empty string"
    if not isinstance(e["evidence_id"], str) or not e["evidence_id"] or len(e["evidence_id"]) > 128:
        return "evidence_id must be a non-empty string of at most 128 characters"
    ts = e["timestamp_utc"]
    if not isinstance(ts, str) or not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$", ts):
        return "timestamp_utc must be RFC3339 UTC (…Z)"
    try:
        datetime.fromisoformat(ts)
    except ValueError:
        return "timestamp_utc is not a valid timestamp"
    if e["action"] not in ACTIONS:
        return f"action must be one of {sorted(ACTIONS)}"
    if not isinstance(e["outcome"], str) or not e["outcome"]:
        return "outcome must be a non-empty string"
    if e["model_version"] is not None and not isinstance(e["model_version"], str):
        return "model_version must be string or null"
    if e["event_id"] is not None and not isinstance(e["event_id"], str):
        return "event_id must be string or null"
    if not isinstance(e["details"], dict):
        return "details must be a JSON object"
    return None


def create_app(**kwargs) -> FastAPI:
    st = MockState(**kwargs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        every = float(os.environ.get("MOCK_EVENT_SECONDS") or 0)
        if every > 0:
            async def loop():
                while True:
                    await asyncio.sleep(every)
                    try:
                        st.advance()
                    except RuntimeError:
                        return
            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="NVDA instructor API mock", lifespan=lifespan)
    app.state.mock = st

    def guard(request: Request) -> JSONResponse | None:
        """Auth + injected failures for /v1 endpoints."""
        if request.headers.get("authorization", "") != f"Bearer {st.token}":
            return err(401, "UNAUTHORIZED", "invalid or missing bearer token")
        with st.lock:
            st._requests += 1
            n = st._requests
        rl = int(st.scenario["rate_limit_every"] or 0)
        if rl > 0 and n % rl == 0:
            return err(429, "RATE_LIMITED", "too many requests", {"Retry-After": "1"})
        if st.scenario["fail_rate_503"] and random.random() < float(st.scenario["fail_rate_503"]):
            return err(503, "UNAVAILABLE", "temporarily unavailable")
        return None

    @app.get("/v1/session")
    def get_session(request: Request):
        if (r := guard(request)):
            return r
        return st.session()

    @app.get("/v1/bars")
    def get_bars(request: Request, limit: str = "750"):
        if (r := guard(request)):
            return r
        try:
            lim = int(limit)
        except ValueError:
            return err(422, "INVALID_LIMIT", "limit must be an integer")
        if not 1 <= lim <= 1500:
            return err(422, "INVALID_LIMIT", "limit must be between 1 and 1500")
        with st.lock:
            return {"session_id": st.session_id, "event_id": st.event_id(), "as_of": st.as_of(),
                    "bars": st.bars(lim)}

    async def read_json(request: Request, limit: int | None = None):
        raw = await request.body()
        if limit is not None and len(raw) > limit:
            return None, err(413, "PAYLOAD_TOO_LARGE", f"body exceeds {limit} bytes")
        try:
            obj = json.loads(raw)
        except ValueError:
            return None, err(422, "INVALID_JSON", "body is not valid JSON")
        if not isinstance(obj, dict):
            return None, err(422, "INVALID_PAYLOAD", "body must be a JSON object")
        return obj, None

    def check_identity(obj: dict) -> JSONResponse | None:
        if obj.get("session_id") != st.session_id:
            return err(403, "IDENTITY_MISMATCH", "session_id does not match credentials")
        with st.lock:
            if st.roll_no is None:
                st.roll_no = obj.get("roll_no")
            if obj.get("roll_no") != st.roll_no:
                return err(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
        return None

    @app.post("/v1/predictions")
    async def post_prediction(request: Request):
        if (r := guard(request)):
            return r
        p, e = await read_json(request)
        if e:
            return e
        with st.lock:
            ev_as_of = st.as_of()
            ev_target = st.next_session()
            cur_event = st.event_id()
            phase = st.phase()
        # Schema validation first (types/enums); event-specific consistency below
        bad = validate_prediction(p, st, None, None)
        if bad:
            return err(422, "INVALID_PAYLOAD", bad)
        if (r := check_identity(p)):
            return r
        key = (p["session_id"], p["roll_no"], p["event_id"])
        now = datetime.now(UTC)
        with st.lock:
            existing = st.predictions.get(key)
            if existing is not None:
                st.prediction_log.append({"t": _fmt(now), "key": key, "result": "duplicate"})
                if existing["payload"] == p:
                    return JSONResponse(existing["receipt"], status_code=200)
                return err(409, "CONFLICT", "a different prediction was already accepted for this event")
            if p["event_id"] != cur_event or phase != "OPEN":
                return err(409, "STALE_EVENT", f"event {p['event_id']} is not open (phase={phase}, "
                                               f"current={cur_event})")
            bad = validate_prediction(p, st, ev_as_of, ev_target)
            if bad:
                return err(422, "INVALID_PAYLOAD", bad)
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _fmt(now), "status": "ACCEPTED"}
            st.predictions[key] = {"payload": p, "receipt": receipt, "accepted_at": _fmt(now)}
            st.prediction_log.append({"t": _fmt(now), "key": key, "result": "accepted"})
        return JSONResponse(receipt, status_code=201)

    @app.post("/v1/agent-events")
    async def post_agent_event(request: Request):
        if (r := guard(request)):
            return r
        ev, e = await read_json(request, MAX_EVIDENCE_BYTES)
        if e:
            return e
        bad = validate_evidence(ev, st)
        if bad:
            return err(422, "INVALID_PAYLOAD", bad)
        if (r := check_identity(ev)):
            return r
        now = datetime.now(UTC)
        with st.lock:
            if st.finished_at and now > st.finished_at + timedelta(seconds=st.evidence_seconds):
                return err(409, "EVIDENCE_CUTOFF", "evidence cutoff has passed")
            if ev["event_id"] is not None:
                released = {f"evt-{n:04d}" for n in range(1, st.events_released + 1)}
                if ev["event_id"] not in released:
                    return err(409, "UNKNOWN_EVENT", "event_id has not been released")
            key = (ev["session_id"], ev["roll_no"], ev["evidence_id"])
            existing = st.evidence.get(key)
            if existing is not None:
                if existing["payload"] == ev:
                    return JSONResponse(existing["receipt"], status_code=200)
                return err(409, "CONFLICT", "evidence_id already used with a different payload")
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _fmt(now), "status": "ACCEPTED"}
            st.evidence[key] = {"payload": ev, "receipt": receipt}
            st.evidence_log.append(ev)
        return JSONResponse(receipt, status_code=201)

    # -- mock control / inspection (no auth) ----------------------------------------------------
    @app.post("/mock/advance")
    def mock_advance():
        try:
            return st.advance()
        except RuntimeError as exc:
            return err(409, "NOT_ADVANCEABLE", str(exc))

    @app.post("/mock/close")
    def mock_close():
        st.close_now()
        return st.session()

    @app.post("/mock/reset")
    def mock_reset():
        st.reset()
        return st.state()

    @app.get("/mock/scenario")
    def mock_get_scenario():
        return st.scenario

    @app.post("/mock/scenario")
    async def mock_scenario(request: Request):
        obj, e = await read_json(request)
        if e:
            return e
        try:
            return st.set_scenario(obj)
        except (ValueError, TypeError) as exc:
            return err(422, "INVALID_SCENARIO", str(exc))

    @app.get("/mock/submissions")
    def mock_submissions():
        with st.lock:
            return {"count": len(st.predictions),
                    "submissions": [{**v, "key": list(k)} for k, v in st.predictions.items()],
                    "log": st.prediction_log}

    @app.get("/mock/evidence")
    def mock_evidence():
        with st.lock:
            return {"count": len(st.evidence), "evidence": [v["payload"] for v in st.evidence.values()],
                    "receipts": [v["receipt"] for v in st.evidence.values()]}

    @app.get("/mock/state")
    def mock_state():
        return st.state()

    return app


def __getattr__(name: str):  # lazy `app` so importing the module never needs the dataset
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
