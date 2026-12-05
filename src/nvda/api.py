"""FastAPI service: health, readiness, latest prediction, Prometheus metrics, agent status.

The lifespan builds settings, store, registry and agent, and starts the agent thread. In replay mode
without credentials startup fails loudly with a ConfigError (non-zero exit).
"""
from __future__ import annotations

import logging
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

from fastapi import Body, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse

from nvda import connection, metrics
from nvda.config import ConfigError, get_settings

log = logging.getLogger("nvda.api")


def _setup_logging(level: str) -> None:
    logging.basicConfig(stream=sys.stdout, level=getattr(logging, level, logging.INFO), force=True,
                        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
    # httpx logs full request URLs at INFO; keep it quiet (no token is in URLs, but stay safe)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _default_agent_factory(settings):
    from nvda.agent import Agent
    from nvda.registry import ModelRegistry
    from nvda.store import Store

    return Agent(settings, Store(settings.evidence_path), ModelRegistry(settings.model_dir))


def _default_probe(settings) -> dict:
    """Verify URL + token against the server: one authenticated GET /v1/session (raises on failure)."""
    from nvda.client import MarketClient

    return MarketClient(settings.market_api_url, settings.market_api_token, settings.http_timeout_seconds).get_session()


def create_app(agent=None, agent_factory=None, probe=None) -> FastAPI:
    """``agent`` may be injected (tests); otherwise it is built from the environment on startup.

    ``agent_factory(settings)`` builds a replacement agent when a connection is set through the setup page;
    ``probe(settings)`` verifies the connection (``GET /v1/session``). Both are injectable for tests.
    """
    agent_factory = agent_factory or _default_agent_factory
    probe = probe or _default_probe
    swap_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ag = agent
        if ag is None:
            try:
                settings = get_settings()
            except ConfigError as exc:
                logging.basicConfig(stream=sys.stdout, level=logging.ERROR)
                log.error("ConfigError: %s", exc)
                raise
            _setup_logging(settings.log_level)
            ag = agent_factory(settings)
            ag.start()
            log.info("agent started mode=%s roll_no=%s", settings.data_mode, settings.roll_no)
        app.state.agent = ag
        try:
            yield
        finally:
            if agent is None:
                app.state.agent.stop()

    app = FastAPI(title="NVDA market intelligence", lifespan=lifespan)

    @app.get("/health")
    def health():
        ag = app.state.agent
        return {"status": "ok", "roll_no": ag.settings.roll_no}

    @app.get("/ready")
    def ready(response: Response):
        ag = app.state.agent
        st = ag.status()
        ok = ag.ready()
        if not ok:
            response.status_code = 503
        return {"ready": ok, "model_version": st["model_version"]}

    @app.get("/prediction/latest")
    def prediction_latest():
        latest = app.state.agent.latest_prediction()
        if latest is None:
            raise HTTPException(status_code=404, detail="no prediction attempted yet")
        return latest

    @app.get("/metrics")
    def metrics_endpoint():
        body, content_type = metrics.render()
        return Response(content=body, headers={"Content-Type": content_type})

    @app.get("/agent/status")
    def agent_status():
        return app.state.agent.status()

    # ------------------------------------------------------------------ setup page (connection only)
    @app.get("/", response_class=HTMLResponse)
    def setup_page():
        return HTMLResponse(SETUP_HTML)

    @app.get("/connection")
    def connection_info():
        s = app.state.agent.settings
        return {"data_mode": s.data_mode, "roll_no": s.roll_no,
                "market_api_url": s.market_api_url or None, "session_id": s.session_id or None,
                "token_set": bool(s.market_api_token), "state": app.state.agent.status().get("state")}

    @app.post("/connect")
    def connect(payload: dict = Body(...)):  # noqa: B008 - FastAPI idiom
        """Set MARKET_API_URL / MARKET_API_TOKEN / SESSION_ID at runtime and switch to replay mode.

        The link is verified with an authenticated GET /v1/session before anything is saved. Once replay is
        active, changing the connection requires the token currently in use (``current_token``).
        """
        with swap_lock:
            cur = app.state.agent.settings
            if (cur.is_replay and cur.market_api_token
                    and str(payload.get("current_token") or "") != cur.market_api_token):
                raise HTTPException(status_code=403, detail="replay is already configured; enter the token "
                                                            "currently in use to change it")
            try:
                conn = connection.parse_link(str(payload.get("link") or ""), str(payload.get("token") or ""),
                                             str(payload.get("session_id") or ""))
            except connection.ConnectionError_ as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if not conn["market_api_token"]:
                raise HTTPException(status_code=422, detail="token is required (field or ?token= in the link)")
            trial = replace(cur, data_mode="replay", market_api_url=conn["market_api_url"],
                            market_api_token=conn["market_api_token"], session_id=conn["session_id"] or "probe")
            try:
                session = probe(trial)
            except Exception as exc:
                status = getattr(exc, "status", None)
                msg = getattr(exc, "message", None) or type(exc).__name__
                raise HTTPException(status_code=400, detail=f"server check failed (HTTP {status}): {msg}") from exc
            server_sid = (session or {}).get("session_id")
            if not conn["session_id"]:
                conn["session_id"] = server_sid or ""
            if not conn["session_id"]:
                raise HTTPException(status_code=422, detail="session id is required")
            if server_sid and server_sid != conn["session_id"]:
                raise HTTPException(status_code=409, detail=f"server reports session {server_sid!r}, "
                                                            f"not {conn['session_id']!r}")
            new = replace(trial, session_id=conn["session_id"]).validate()
            conn["saved_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            connection.save(new.evidence_path, conn)
            old = app.state.agent
            if agent is None or agent_factory is not _default_agent_factory:
                old.stop()
                ag = agent_factory(new)
                ag.start()
                app.state.agent = ag
            log.info("connection set via setup page: url=%s session=%s (replay)", new.market_api_url,
                     new.session_id)
            return {"ok": True, "data_mode": "replay", "market_api_url": new.market_api_url,
                    "session_id": new.session_id, "server_phase": (session or {}).get("phase")}

    return app


SETUP_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA agent - connection setup</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#f4f5f7;margin:0;display:flex;
  min-height:100vh;align-items:center;justify-content:center;color:#1d2330}
 .card{background:#fff;border-radius:12px;box-shadow:0 6px 24px rgba(0,0,0,.08);padding:28px 30px;width:min(520px,92vw)}
 h1{font-size:20px;margin:0 0 4px} p.sub{margin:0 0 18px;color:#5b6475;font-size:14px}
 label{display:block;font-size:13px;font-weight:600;margin:14px 0 6px}
 input{width:100%;box-sizing:border-box;padding:10px 12px;border:1px solid #c9ced8;border-radius:8px;font-size:14px}
 button{margin-top:20px;width:100%;padding:11px;border:0;border-radius:8px;background:#1f6feb;color:#fff;
  font-size:15px;font-weight:600;cursor:pointer} button:disabled{opacity:.6}
 .status{font-size:13px;background:#f0f2f5;border-radius:8px;padding:10px 12px;margin-bottom:6px}
 .msg{margin-top:14px;font-size:14px} .ok{color:#137333} .err{color:#b3261e} .hint{font-size:12px;color:#6b7280}
 .hidden{display:none}
</style></head><body><div class="card">
<h1>NVDA market agent &middot; connection</h1>
<p class="sub">Paste the instructor server link. The app verifies it (authenticated <code>GET /v1/session</code>),
saves it and starts replay polling automatically. No restart needed.</p>
<div class="status" id="status">Loading current status&hellip;</div>
<label for="link">Server link (MARKET_API_URL)</label>
<input id="link" placeholder="https://server.example/  (may include ?token=...&amp;session_id=...)">
<label for="token">Token (MARKET_API_TOKEN)</label>
<input id="token" type="password" placeholder="leave empty if the link contains ?token=" autocomplete="off">
<label for="sid">Session ID (SESSION_ID)</label>
<input id="sid" placeholder="leave empty to use the server's current session">
<div id="curbox" class="hidden"><label for="cur">Current token (required to change an active connection)</label>
<input id="cur" type="password" autocomplete="off"></div>
<button id="go">Connect</button>
<div class="msg" id="msg"></div>
<p class="hint">Only connection settings can be changed here; drift and quality-gate criteria are frozen in the
source. The token is stored on the server's private volume and is never displayed.</p>
</div>
<script>
async function refresh(){
  const r = await fetch('connection'); const c = await r.json();
  document.getElementById('status').innerHTML = 'Roll no <b>'+c.roll_no+'</b> &middot; mode <b>'+c.data_mode+
    '</b> &middot; agent <b>'+(c.state||'?')+'</b>'+(c.market_api_url?'<br>server '+c.market_api_url+
    ' &middot; session '+(c.session_id||'-'):'');
  document.getElementById('curbox').classList.toggle('hidden', !(c.data_mode==='replay' && c.token_set));
}
document.getElementById('go').onclick = async () => {
  const b = document.getElementById('go'), m = document.getElementById('msg'); b.disabled = true;
  m.className='msg'; m.textContent='Checking server...';
  try {
    const r = await fetch('connect', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({
      link: document.getElementById('link').value, token: document.getElementById('token').value,
      session_id: document.getElementById('sid').value, current_token: document.getElementById('cur').value})});
    const j = await r.json();
    if (r.ok) { m.className='msg ok'; m.textContent='Connected: replay polling started for session '+j.session_id+
      ' (server phase '+(j.server_phase||'?')+').'; document.getElementById('token').value=''; }
    else { m.className='msg err'; m.textContent='Not saved: '+(j.detail||r.status); }
  } catch(e) { m.className='msg err'; m.textContent='Request failed: '+e; }
  b.disabled = false; refresh();
};
refresh(); setInterval(refresh, 5000);
</script></body></html>
"""


app = create_app()
