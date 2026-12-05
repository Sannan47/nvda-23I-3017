"""Versioned, hash-verified model registry with promotion, rejection, rollback and fallback."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import joblib

from nvda.policy import MODEL_VERSION_PREFIX


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class ModelRegistry:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "registry.json"

    # --- state -----------------------------------------------------------------------------
    def _state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"current": None, "promoted": [], "versions": {}, "events": []}

    def _save(self, state: dict) -> None:
        _atomic_write_json(self.state_path, state)

    def _next_version(self, state: dict) -> str:
        nums = [int(v[len(MODEL_VERSION_PREFIX):]) for v in state["versions"]
                if v.startswith(MODEL_VERSION_PREFIX) and v[len(MODEL_VERSION_PREFIX):].isdigit()]
        for d in self.root.glob(f"{MODEL_VERSION_PREFIX}*"):
            suffix = d.name[len(MODEL_VERSION_PREFIX):]
            if d.is_dir() and suffix.isdigit():
                nums.append(int(suffix))
        return f"{MODEL_VERSION_PREFIX}{max(nums, default=0) + 1}"

    # --- operations ------------------------------------------------------------------------
    def save_candidate(self, model, meta: dict) -> dict:
        state = self._state()
        version = self._next_version(state)
        vdir = self.root / version
        vdir.mkdir(parents=True, exist_ok=True)
        model_path = vdir / "model.joblib"
        joblib.dump(model, model_path)
        record = dict(meta)
        record.update({
            "version": version,
            "path": str(model_path),
            "sha256": _sha256_file(model_path),
            "status": "candidate",
            "created_utc": _now(),
        })
        for key in ("trained_through", "data_sha256", "metrics", "mlflow_run_id"):
            record.setdefault(key, None)
        _atomic_write_json(vdir / "metadata.json", record)
        state["versions"][version] = record
        self._save(state)
        return record

    def _set_status(self, version: str, status: str, reason: str) -> dict:
        state = self._state()
        if version not in state["versions"]:
            raise KeyError(f"unknown model version {version}")
        rec = state["versions"][version]
        rec["status"] = status
        rec["reason"] = reason
        rec[f"{status}_utc"] = _now()
        state["events"].append({"ts": _now(), "action": status, "version": version, "reason": reason})
        return state, rec

    def promote(self, version: str, reason: str) -> dict:
        state, rec = self._set_status(version, "promoted", reason)
        if version in state["promoted"]:
            state["promoted"].remove(version)
        state["promoted"].append(version)
        state["current"] = version
        self._save(state)
        _atomic_write_json(self.root / version / "metadata.json", rec)
        return rec

    def reject(self, version: str, reason: str) -> dict:
        state, rec = self._set_status(version, "rejected", reason)
        self._save(state)
        _atomic_write_json(self.root / version / "metadata.json", rec)
        return rec

    def current(self) -> dict | None:
        state = self._state()
        cur = state.get("current")
        return state["versions"].get(cur) if cur else None

    def history(self) -> list[dict]:
        state = self._state()
        return sorted(state["versions"].values(), key=lambda r: int(r["version"][len(MODEL_VERSION_PREFIX):]))

    def _verify_and_load(self, record: dict):
        path = Path(record["path"])
        if not path.is_absolute() and not path.exists():
            path = self.root / record["version"] / "model.joblib"
        if _sha256_file(path) != record["sha256"]:
            raise ValueError(f"sha256 mismatch for {record['version']}")
        return joblib.load(path)

    def load_current(self):
        """Return (model, record) for the serving version; fall back to earlier promoted versions
        if the current file is missing/corrupt (recording the fallback). None if nothing loads."""
        state = self._state()
        order = []
        if state.get("current"):
            order.append(state["current"])
        order += [v for v in reversed(state.get("promoted", [])) if v not in order]
        for i, version in enumerate(order):
            rec = state["versions"].get(version)
            if rec is None:
                continue
            try:
                model = self._verify_and_load(rec)
            except Exception as exc:  # noqa: BLE001 - any load failure triggers fallback
                state["events"].append({"ts": _now(), "action": "load_failed", "version": version,
                                        "reason": f"{type(exc).__name__}: {exc}"})
                rec["status"] = "corrupt"
                continue
            if i > 0:
                state["events"].append({"ts": _now(), "action": "fallback", "version": version,
                                        "reason": f"fell back from {order[0]}"})
                state["current"] = version
            self._save(state)
            return model, rec
        self._save(state)
        return None

    def rollback(self, reason: str) -> dict | None:
        """Demote the current version and serve the previous promoted one (None if there is none)."""
        state = self._state()
        cur = state.get("current")
        if not cur:
            return None
        prev = [v for v in state["promoted"] if v != cur]
        rec_cur = state["versions"][cur]
        rec_cur["status"] = "rolled_back"
        rec_cur["reason"] = reason
        state["promoted"] = [v for v in state["promoted"] if v != cur]
        state["events"].append({"ts": _now(), "action": "rollback", "version": cur, "reason": reason})
        state["current"] = prev[-1] if prev else None
        self._save(state)
        return state["versions"][state["current"]] if state["current"] else None
