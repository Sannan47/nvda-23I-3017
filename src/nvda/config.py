"""Runtime configuration from environment variables (connection settings only).

Decision criteria (drift / quality gate) are frozen in source (policy.py, drift.py) and are
deliberately NOT read from the environment, so runtime settings cannot override them during replay.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str  # "offline" | "replay"
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    model_dir: Path
    mlflow_tracking_uri: str
    http_timeout_seconds: float
    log_level: str

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    def validate(self) -> Settings:
        if self.data_mode not in {"offline", "replay"}:
            raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {self.data_mode!r}")
        if not self.roll_no:
            raise ConfigError("ROLL_NO is required")
        if not 1 <= self.bars_limit <= 1500:
            raise ConfigError(f"BARS_LIMIT must be within 1..1500, got {self.bars_limit}")
        if self.poll_seconds <= 0:
            raise ConfigError(f"POLL_SECONDS must be positive, got {self.poll_seconds}")
        if self.is_replay:
            missing = [
                name
                for name, value in (
                    ("MARKET_API_URL", self.market_api_url),
                    ("MARKET_API_TOKEN", self.market_api_token),
                    ("SESSION_ID", self.session_id),
                )
                if not value
            ]
            if missing:
                raise ConfigError(f"DATA_MODE=replay requires {', '.join(missing)}")
        return self


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def get_settings() -> Settings:
    """Read settings from the environment at call time (not cached) and validate them.

    If the environment does not carry complete replay credentials but a connection was saved through the
    setup page (`<EVIDENCE_PATH>/state/connection.json`, see nvda.connection), that connection is applied and
    the service runs in replay mode. Complete replay credentials in the environment always win.
    """
    from dataclasses import replace

    from nvda import connection

    s = _env_settings()
    env_complete = s.data_mode == "replay" and s.market_api_url and s.market_api_token and s.session_id
    saved = None if env_complete else connection.load(s.evidence_path)
    if saved:
        s = replace(s, data_mode="replay", market_api_url=saved["market_api_url"].rstrip("/"),
                    market_api_token=saved["market_api_token"], session_id=saved["session_id"])
    return s.validate()


def _env_settings() -> Settings:
    return Settings(
        roll_no=_env("ROLL_NO"),
        data_mode=_env("DATA_MODE", "offline").lower(),
        dataset_path=Path(_env("DATASET_PATH", "data/nvda.csv")),
        market_api_url=_env("MARKET_API_URL").rstrip("/"),
        market_api_token=_env("MARKET_API_TOKEN"),
        session_id=_env("SESSION_ID"),
        poll_seconds=float(_env("POLL_SECONDS", "5") or 5),
        bars_limit=int(_env("BARS_LIMIT", "750") or 750),
        evidence_path=Path(_env("EVIDENCE_PATH", "evidence")),
        model_dir=Path(_env("MODEL_DIR", "models")),
        mlflow_tracking_uri=_env("MLFLOW_TRACKING_URI", ""),
        http_timeout_seconds=float(_env("HTTP_TIMEOUT_SECONDS", "10") or 10),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
    )
