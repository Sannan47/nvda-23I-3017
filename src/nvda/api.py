"""FastAPI service: health, readiness, latest prediction, Prometheus metrics, agent status.

The lifespan builds settings, store, registry and agent, and starts the agent thread. In replay mode
without credentials startup fails loudly with a ConfigError (non-zero exit).
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response

from nvda import metrics
from nvda.config import ConfigError, get_settings

log = logging.getLogger("nvda.api")


def _setup_logging(level: str) -> None:
    logging.basicConfig(stream=sys.stdout, level=getattr(logging, level, logging.INFO), force=True,
                        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
    # httpx logs full request URLs at INFO; keep it quiet (no token is in URLs, but stay safe)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_app(agent=None) -> FastAPI:
    """``agent`` may be injected (tests); otherwise it is built from the environment on startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ag = agent
        if ag is None:
            from nvda.agent import Agent
            from nvda.registry import ModelRegistry
            from nvda.store import Store

            try:
                settings = get_settings()
            except ConfigError as exc:
                logging.basicConfig(stream=sys.stdout, level=logging.ERROR)
                log.error("ConfigError: %s", exc)
                raise
            _setup_logging(settings.log_level)
            ag = Agent(settings, Store(settings.evidence_path), ModelRegistry(settings.model_dir))
            ag.start()
            log.info("agent started mode=%s roll_no=%s", settings.data_mode, settings.roll_no)
        app.state.agent = ag
        try:
            yield
        finally:
            if agent is None:
                ag.stop()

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

    return app


app = create_app()
