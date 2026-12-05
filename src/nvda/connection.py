"""Runtime connection settings entered through the app's setup page (GET /).

The instructor may change the API URL, token and session without source changes. Instead of editing `.env`,
they can paste the server link into the form served at `/`. The values are verified against the server
(`GET /v1/session`) and persisted to `<EVIDENCE_PATH>/state/connection.json` (file mode 600, on the private
evidence volume, never committed and never echoed back by the API). On the next start, `config.get_settings()`
applies the saved connection when the environment does not already carry complete replay credentials.

Only connection settings live here. Drift/quality-gate criteria stay frozen in source (policy.py, drift.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

FILE_NAME = "connection.json"
_TOKEN_KEYS = ("token", "api_token", "market_api_token", "access_token", "key")
_SESSION_KEYS = ("session_id", "session", "sid")


class ConnectionError_(ValueError):
    """Invalid connection input (bad URL, missing token/session)."""


def connection_path(evidence_path: Path | str) -> Path:
    return Path(evidence_path) / "state" / FILE_NAME


def parse_link(link: str, token: str = "", session_id: str = "") -> dict:
    """Split a pasted server link into base URL (no ``/v1``), token and session id.

    Accepts e.g. ``https://host/``, ``https://host/v1/session``, or
    ``https://host/v1?token=abc&session_id=demo-01``. Explicit ``token`` / ``session_id`` arguments win over
    values found in the link's query string.
    """
    link = (link or "").strip()
    if not link:
        raise ConnectionError_("server link is required")
    if "://" not in link:
        link = "https://" + link
    parts = urlsplit(link)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ConnectionError_("server link must be an http(s) URL")
    query = {k.lower(): v[0] for k, v in parse_qs(parts.query).items() if v}
    path = parts.path.rstrip("/")
    idx = path.find("/v1")
    if idx >= 0:
        path = path[:idx]
    base = urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")
    tok = (token or "").strip() or next((query[k] for k in _TOKEN_KEYS if query.get(k)), "")
    sid = (session_id or "").strip() or next((query[k] for k in _SESSION_KEYS if query.get(k)), "")
    return {"market_api_url": base, "market_api_token": tok, "session_id": sid}


def load(evidence_path: Path | str) -> dict | None:
    p = connection_path(evidence_path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if all(data.get(k) for k in ("market_api_url", "market_api_token", "session_id")):
        return data
    return None


def save(evidence_path: Path | str, conn: dict) -> Path:
    p = connection_path(evidence_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(conn, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)
    return p


def public_view(conn: dict | None) -> dict:
    """What the API may show: never the token."""
    if not conn:
        return {"configured": False}
    return {"configured": True, "market_api_url": conn.get("market_api_url"), "session_id": conn.get("session_id"),
            "token_set": bool(conn.get("market_api_token")), "saved_at": conn.get("saved_at")}
