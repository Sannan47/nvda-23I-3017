"""Setup page: runtime connection (MARKET_API_URL / TOKEN / SESSION_ID) without editing .env."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nvda import connection
from nvda.api import create_app
from nvda.config import Settings, get_settings

TOKEN = "tok-secret-123"


def offline_settings(tmp_path: Path) -> Settings:
    return Settings(roll_no="23I-3017", data_mode="offline", dataset_path=tmp_path / "d.csv", market_api_url="",
                    market_api_token="", session_id="", poll_seconds=5, bars_limit=750, evidence_path=tmp_path / "ev",
                    model_dir=tmp_path / "m", mlflow_tracking_uri="", http_timeout_seconds=5, log_level="INFO")


class FakeAgent:
    def __init__(self, settings):
        self.settings = settings
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def status(self):
        return {"state": "WAITING" if self.settings.is_replay else "OFFLINE_IDLE", "model_version": "nvda-v1"}

    def ready(self):
        return True

    def latest_prediction(self):
        return None


@pytest.mark.parametrize("link,url,tok,sid", [
    ("https://srv.example/", "https://srv.example", "", ""),
    ("https://srv.example/v1/session", "https://srv.example", "", ""),
    ("srv.example/api/v1?token=abc&session_id=demo-01", "https://srv.example/api", "abc", "demo-01"),
    ("http://10.0.0.5:9000/?TOKEN=x&session=s9", "http://10.0.0.5:9000", "x", "s9"),
])
def test_parse_link(link, url, tok, sid):
    c = connection.parse_link(link)
    assert (c["market_api_url"], c["market_api_token"], c["session_id"]) == (url, tok, sid)


def test_explicit_fields_override_link_query():
    c = connection.parse_link("https://h/?token=a&session_id=b", token="T", session_id="S")
    assert c["market_api_token"] == "T" and c["session_id"] == "S"


def test_bad_link_rejected():
    with pytest.raises(connection.ConnectionError_):
        connection.parse_link("")
    with pytest.raises(connection.ConnectionError_):
        connection.parse_link("ftp://h/")


def test_saved_connection_applies_on_restart(tmp_path, monkeypatch):
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ROLL_NO", "23I-3017")
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "ev"))
    assert get_settings().data_mode == "offline"
    connection.save(tmp_path / "ev", {"market_api_url": "https://h", "market_api_token": TOKEN, "session_id": "s1"})
    s = get_settings()
    assert (s.data_mode, s.market_api_url, s.market_api_token, s.session_id) == ("replay", "https://h", TOKEN, "s1")
    # complete replay credentials in the environment win over the saved file
    monkeypatch.setenv("DATA_MODE", "replay")
    monkeypatch.setenv("MARKET_API_URL", "https://env")
    monkeypatch.setenv("MARKET_API_TOKEN", "envtok")
    monkeypatch.setenv("SESSION_ID", "envsid")
    assert get_settings().market_api_url == "https://env"


def make(tmp_path, probe):
    first = FakeAgent(offline_settings(tmp_path))
    built = []

    def factory(s):
        a = FakeAgent(s)
        built.append(a)
        return a

    app = create_app(agent=first, agent_factory=factory, probe=probe)
    return app, first, built


def test_connect_switches_to_replay_and_never_echoes_token(tmp_path):
    seen = []

    def probe(s):
        seen.append(s)
        return {"session_id": "demo-01", "phase": "WAITING"}

    app, first, built = make(tmp_path, probe)
    with TestClient(app) as c:
        assert "<form" in c.get("/").text.lower() or "connect" in c.get("/").text.lower()
        r = c.post("/connect", json={"link": "https://srv.example/v1", "token": TOKEN})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["session_id"] == "demo-01" and body["data_mode"] == "replay"
        assert TOKEN not in r.text and TOKEN not in c.get("/connection").text
        assert first.stopped and built and built[-1].started and built[-1].settings.is_replay
        assert seen[0].market_api_token == TOKEN and seen[0].market_api_url == "https://srv.example"
        saved = json.loads(connection.connection_path(tmp_path / "ev").read_text())
        assert saved["market_api_token"] == TOKEN and saved["session_id"] == "demo-01"
        info = c.get("/connection").json()
        assert info["data_mode"] == "replay" and info["token_set"] is True
        # changing an active connection requires the current token
        r2 = c.post("/connect", json={"link": "https://evil.example", "token": "other"})
        assert r2.status_code == 403
        r3 = c.post("/connect", json={"link": "https://srv.example", "token": "new-tok", "current_token": TOKEN})
        assert r3.status_code == 200


def test_failed_server_check_saves_nothing(tmp_path):
    class Boom(Exception):
        status = 401
        message = "invalid credentials"

    def probe(s):
        raise Boom()

    app, first, built = make(tmp_path, probe)
    with TestClient(app) as c:
        r = c.post("/connect", json={"link": "https://srv.example", "token": "bad", "session_id": "s"})
        assert r.status_code == 400 and "401" in r.json()["detail"]
        assert not connection.connection_path(tmp_path / "ev").exists()
        assert not built and not first.stopped


def test_session_mismatch_and_missing_token(tmp_path):
    app, _, _ = make(tmp_path, lambda s: {"session_id": "real-01"})
    with TestClient(app) as c:
        assert c.post("/connect", json={"link": "https://h", "token": "t", "session_id": "other"}).status_code == 409
        assert c.post("/connect", json={"link": "https://h"}).status_code == 422
