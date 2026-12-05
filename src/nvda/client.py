"""HTTP client for the instructor market API (session, bars, predictions, agent events).

Contract: success returns parsed data; every failure raises a classified exception that carries
``status`` (int or None for transport errors), ``body`` (dict or None) and a safe message. The
bearer token is never included in exceptions, reprs or logs.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx


class ClientError(Exception):
    """Base class for API failures. ``status`` is None for transport-level failures."""

    def __init__(self, message: str, status: int | None = None, body: dict | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.body = body


class AuthError(ClientError):
    """401/403: bad credentials or identity mismatch. Configuration problem; do not retry."""


class ContractError(ClientError):
    """422 (or other 4xx contract violation such as 413): payload invalid; do not retry."""


class ConflictError(ClientError):
    """409: closed/stale event or conflicting duplicate; do not blindly retry."""


class TransientError(ClientError):
    """429/5xx/network failure. May be retried within the deadline."""

    def __init__(self, message: str, status: int | None = None, body: dict | None = None,
                 retry_after: float | None = None):
        super().__init__(message, status, body)
        self.retry_after = retry_after


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._token = token or ""
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def __repr__(self) -> str:  # never expose the token
        return f"MarketClient(base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    def _headers(self, post: bool) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if post:
            headers["Content-Type"] = "application/json"
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> tuple[int, dict]:
        try:
            resp = self._http.request(method, path, headers=self._headers(method == "POST"), **kwargs)
        except httpx.HTTPError as exc:
            raise TransientError(f"network error: {type(exc).__name__}", None, None) from None
        try:
            body = resp.json()
            if not isinstance(body, dict):
                body = {"value": body}
        except ValueError:
            body = None
        status = resp.status_code
        if 200 <= status < 300:
            if body is None:
                raise TransientError(f"non-JSON {status} response", status, None)
            return status, body
        msg = f"{method} {path} -> HTTP {status}"
        if body and body.get("error_code"):
            msg += f" {body.get('error_code')}: {body.get('message')}"
        if status in (401, 403):
            raise AuthError(msg, status, body)
        if status == 409:
            raise ConflictError(msg, status, body)
        if status == 429 or status >= 500:
            raise TransientError(msg, status, body, _parse_retry_after(resp.headers.get("Retry-After")))
        if status in (400, 413, 422):
            raise ContractError(msg, status, body)
        raise ClientError(msg, status, body)

    def get_session(self) -> dict:
        return self._request("GET", "/v1/session")[1]

    def get_bars(self, limit: int = 750) -> dict:
        return self._request("GET", "/v1/bars", params={"limit": int(limit)})[1]

    def post_prediction(self, payload: dict) -> tuple[int | None, dict | None, str | None]:
        status, body = self._request("POST", "/v1/predictions", json=payload)
        return status, body, None

    def post_agent_event(self, payload: dict) -> tuple[int | None, dict | None, str | None]:
        status, body = self._request("POST", "/v1/agent-events", json=payload)
        return status, body, None


def call_with_retries(fn: Callable[[], Any], deadline_utc: datetime | None = None, max_attempts: int = 5,
                      base_delay: float = 0.5, max_delay: float = 8.0,
                      sleep: Callable[[float], None] = time.sleep,
                      now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Any:
    """Call ``fn`` retrying only TransientError, honouring Retry-After and the deadline.

    Non-transient errors propagate immediately. If the next wait would pass the deadline the last
    TransientError is raised without sleeping.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except TransientError as exc:
            if attempt >= max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            if exc.retry_after is not None:
                delay = max(delay, exc.retry_after)
            if deadline_utc is not None:
                if deadline_utc.tzinfo is None:
                    deadline_utc = deadline_utc.replace(tzinfo=UTC)
                if (deadline_utc - now()).total_seconds() <= delay:
                    raise
            sleep(delay)
