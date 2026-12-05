"""MarketClient against the mock server (in-process) plus retry helper behaviour."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from mock_server.app import create_app
from nvda.client import (
    AuthError,
    ConflictError,
    ContractError,
    MarketClient,
    TransientError,
    call_with_retries,
)
from tests.test_mock_server import evidence, make_csv, payload


class ASGIBridge(httpx.BaseTransport):
    def __init__(self, tc: TestClient):
        self.tc = tc

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self.tc.request(request.method, request.url.raw_path.decode(), content=request.content,
                            headers=dict(request.headers))
        return httpx.Response(r.status_code, headers=r.headers, content=r.content)


@pytest.fixture
def api(tmp_path):
    csv = tmp_path / "d.csv"
    dates = make_csv(csv)
    app = create_app(dataset=str(csv), events=3, start_date=dates[30])
    tc = TestClient(app)
    client = MarketClient("http://mock", "dev-token", transport=ASGIBridge(tc))
    return client, tc, app.state.mock


def test_session_and_bars(api):
    client, tc, _ = api
    assert client.get_session()["phase"] == "WAITING"
    tc.post("/mock/advance")
    s = client.get_session()
    b = client.get_bars(5)
    assert s["phase"] == "OPEN" and b["event_id"] == s["event_id"] and len(b["bars"]) == 5


def test_auth_error_and_token_not_leaked(tmp_path):
    csv = tmp_path / "d.csv"
    make_csv(csv)
    tc = TestClient(create_app(dataset=str(csv), events=2))
    c = MarketClient("http://mock", "SECRET-TOKEN-XYZ", transport=ASGIBridge(tc))
    with pytest.raises(AuthError) as ei:
        c.get_session()
    assert ei.value.status == 401 and "SECRET-TOKEN-XYZ" not in str(ei.value) and "SECRET" not in repr(c)


def test_prediction_idempotency_and_errors(api):
    client, tc, _ = api
    tc.post("/mock/advance")
    s = client.get_session()
    p = payload(s)
    st1, b1, e1 = client.post_prediction(p)
    assert (st1, e1) == (201, None) and b1["status"] == "ACCEPTED"
    st2, b2, _ = client.post_prediction(p)
    assert st2 == 200 and b2 == b1
    with pytest.raises(ConflictError):
        client.post_prediction(payload(s, probability_up=0.7))
    s_bad = payload(s, event_id="evt-0002", direction="DOWN")
    with pytest.raises(ContractError) as ei:
        client.post_prediction(s_bad)
    assert ei.value.status == 422 and ei.value.body["error_code"]
    with pytest.raises(AuthError):
        client.post_prediction(payload(s, session_id="other"))


def test_agent_event(api):
    client, tc, _ = api
    tc.post("/mock/advance")
    s = client.get_session()
    st1, b1, _ = client.post_agent_event(evidence(s))
    st2, b2, _ = client.post_agent_event(evidence(s))
    assert (st1, st2) == (201, 200) and b1 == b2


def test_rate_limit_retry_after_honoured(api):
    client, tc, _ = api
    tc.post("/mock/scenario", json={"rate_limit_every": 2})
    client.get_session()
    with pytest.raises(TransientError) as ei:
        client.get_session()
    assert ei.value.status == 429 and ei.value.retry_after == 1.0
    sleeps = []
    tc.post("/mock/scenario", json={"rate_limit_every": 1})
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] == 3:
            tc.post("/mock/scenario", json={"rate_limit_every": 0})
        return client.get_session()
    out = call_with_retries(fn, sleep=sleeps.append)
    assert out["phase"] == "WAITING" and sleeps and all(s >= 1.0 for s in sleeps)


def test_503_retried_then_success():
    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] < 3:
            raise TransientError("boom", 503)
        return "ok"
    sleeps = []
    assert call_with_retries(fn, sleep=sleeps.append) == "ok" and len(sleeps) == 2


def test_non_transient_not_retried():
    n = {"i": 0}

    def fn():
        n["i"] += 1
        raise ConflictError("c", 409)
    with pytest.raises(ConflictError):
        call_with_retries(fn, sleep=lambda s: None)
    assert n["i"] == 1


def test_deadline_respected_and_max_attempts():
    n = {"i": 0}

    def fn():
        n["i"] += 1
        raise TransientError("slow", 503, retry_after=5)
    sleeps = []
    with pytest.raises(TransientError):
        call_with_retries(fn, deadline_utc=datetime.now(UTC) + timedelta(seconds=2), sleep=sleeps.append)
    assert n["i"] == 1 and sleeps == []
    n["i"] = 0
    with pytest.raises(TransientError):
        call_with_retries(fn, max_attempts=3, sleep=lambda s: None)
    assert n["i"] == 3


def test_network_error_is_transient():
    def handler(request):
        raise httpx.ConnectError("refused")
    c = MarketClient("http://x", "t", transport=httpx.MockTransport(handler))
    with pytest.raises(TransientError) as ei:
        c.get_session()
    assert ei.value.status is None
    c2 = MarketClient("http://x", "t", transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>")))
    with pytest.raises(TransientError):
        c2.get_session()


def test_request_headers():
    seen = {}

    def handler(request):
        seen[request.method] = dict(request.headers)
        return httpx.Response(200, json={"status": "ACCEPTED"})
    c = MarketClient("http://x/", "tok", transport=httpx.MockTransport(handler))
    c.get_session()
    c.post_prediction({"a": 1})
    assert seen["GET"]["authorization"] == "Bearer tok"
    assert seen["POST"]["authorization"] == "Bearer tok" and seen["POST"]["content-type"] == "application/json"
