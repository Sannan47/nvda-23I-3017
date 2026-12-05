"""Temporary minimal app (/health + /metrics) used to verify the stack before nvda.api exists."""
from __future__ import annotations

import os

from fastapi import FastAPI, Response

from nvda import metrics

app = FastAPI(title="nvda-stub")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "roll_no": os.environ.get("ROLL_NO", "")}


@app.get("/metrics")
def metrics_endpoint() -> Response:
    body, ctype = metrics.render()
    return Response(content=body, media_type=ctype)
