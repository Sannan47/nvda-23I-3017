"""Dataset ingestion, validation, canonical hashing and history merging.

Validation rules follow the assignment spec (section 4): valid ISO date, finite positive OHLC,
high >= max(open, close, low), low <= min(open, close, high), volume a non-negative integer.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]


def _parse_date(value: Any) -> str | None:
    """Return a canonical YYYY-MM-DD string, or None if not a valid ISO date."""
    if isinstance(value, _date) and not isinstance(value, bool):
        return value.isoformat()
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        return _date.fromisoformat(value).isoformat() if value[4] == "-" and value[7] == "-" else None
    except ValueError:
        return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _row_reasons(row: dict) -> tuple[list[str], dict | None]:
    reasons: list[str] = []
    for col in REQUIRED_COLUMNS:
        if col not in row or row[col] is None or (isinstance(row[col], float) and math.isnan(row[col])):
            reasons.append(f"missing_{col}")
    d = _parse_date(row.get("date")) if "missing_date" not in reasons else None
    if "missing_date" not in reasons and d is None:
        reasons.append("invalid_date")
    px: dict[str, float] = {}
    for col in PRICE_COLUMNS:
        if f"missing_{col}" in reasons:
            continue
        v = _number(row[col])
        if v is None:
            reasons.append(f"non_finite_{col}")
        elif v <= 0:
            reasons.append(f"non_positive_{col}")
        else:
            px[col] = v
    vol: int | None = None
    if "missing_volume" not in reasons:
        v = _number(row["volume"])
        if v is None:
            reasons.append("invalid_volume")
        elif v < 0:
            reasons.append("negative_volume")
        elif v != int(v):
            reasons.append("fractional_volume")
        else:
            vol = int(v)
    if len(px) == 4:
        if px["high"] < max(px["open"], px["close"], px["low"]):
            reasons.append("high_below_open_close_or_low")
        if px["low"] > min(px["open"], px["close"], px["high"]):
            reasons.append("low_above_open_close_or_high")
    if reasons:
        return reasons, None
    return [], {"date": d, **px, "volume": vol}


@dataclass
class ValidationReport:
    valid: pd.DataFrame
    invalid: list[dict] = field(default_factory=list)
    duplicate_dates: list[str] = field(default_factory=list)
    n_received: int = 0
    latest_date: str | None = None
    latest_valid: bool = False

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.duplicate_dates

    def summary(self) -> dict:
        return {
            "n_received": self.n_received,
            "n_valid": len(self.valid),
            "n_invalid": len(self.invalid),
            "duplicate_dates": list(self.duplicate_dates),
            "latest_date": self.latest_date,
            "latest_valid": self.latest_valid,
            "ok": self.ok,
        }


def _raw_key(row: dict) -> str:
    return json.dumps({k: row.get(k) for k in REQUIRED_COLUMNS}, sort_keys=True, default=str)


def validate_bars(bars: list[dict]) -> ValidationReport:
    """Validate received bars. Never mutates input; unsafe rows are excluded, not repaired."""
    bars = list(bars or [])
    checked: list[tuple[int, dict, str | None, list[str], dict | None]] = []
    for i, raw in enumerate(bars):
        row = raw if isinstance(raw, dict) else {}
        reasons, clean = _row_reasons(row)
        if not isinstance(raw, dict):
            reasons = ["not_an_object"]
        d = _parse_date(row.get("date")) if row.get("date") is not None else None
        checked.append((i, row, d, reasons, clean))

    parsed_dates = [d for _, _, d, _, _ in checked if d is not None]
    latest = max(parsed_dates) if parsed_dates else None

    by_date: dict[str, list[int]] = {}
    for idx, (_, _, d, _, _) in enumerate(checked):
        if d is not None:
            by_date.setdefault(d, []).append(idx)

    invalid: list[dict] = []
    duplicate_dates: list[str] = []
    dropped: set[int] = set()
    for d, idxs in sorted(by_date.items()):
        if len(idxs) < 2:
            continue
        duplicate_dates.append(d)
        keys = {_raw_key(checked[k][1]) for k in idxs}
        if len(keys) > 1:  # conflicting duplicate: drop every row of that date
            for k in idxs:
                dropped.add(k)
                invalid.append(
                    {"index": checked[k][0], "date": d,
                     "reasons": ["conflicting_duplicate_date", *checked[k][3]]}
                )
        else:  # identical duplicates: keep first, collapse the rest
            for k in idxs[1:]:
                dropped.add(k)

    valid_rows: list[dict] = []
    for idx, (i, _row, d, reasons, clean) in enumerate(checked):
        if idx in dropped:
            continue
        if reasons or clean is None:
            invalid.append({"index": i, "date": d, "reasons": reasons})
        else:
            valid_rows.append(clean)
    invalid.sort(key=lambda r: r["index"])

    if valid_rows:
        valid = pd.DataFrame(valid_rows, columns=REQUIRED_COLUMNS).sort_values("date", kind="stable")
        valid["volume"] = valid["volume"].astype("int64")
        valid = valid.reset_index(drop=True)
    else:
        valid = pd.DataFrame({c: pd.Series(dtype="object" if c == "date" else "float64") for c in REQUIRED_COLUMNS})
    latest_valid = bool(latest is not None and (valid["date"] == latest).any())
    return ValidationReport(
        valid=valid, invalid=invalid, duplicate_dates=duplicate_dates,
        n_received=len(bars), latest_date=latest, latest_valid=latest_valid,
    )


def canonical_sha256(bars: list[dict]) -> str | None:
    """SHA-256 of the spec's canonical JSON (sorted by date, sorted keys, compact, no NaN)."""
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except (TypeError, ValueError, AttributeError):
        return None


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bars_csv(path: str | Path, symbol: str = "NVDA") -> pd.DataFrame:
    """Load the development CSV: filter by Name (if present), keep 6 columns, normalise dates."""
    df = pd.read_csv(path)
    if "Name" in df.columns:
        df = df[df["Name"] == symbol]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} is missing required columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def merge_history(stored: pd.DataFrame, fresh_valid: pd.DataFrame) -> pd.DataFrame:
    """Fresh snapshot is authoritative for its [min, max] date range; older/newer stored rows are kept."""
    if fresh_valid is None or len(fresh_valid) == 0:
        return stored.sort_values("date").reset_index(drop=True) if len(stored) else stored.copy()
    if stored is None or len(stored) == 0:
        return fresh_valid.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    lo, hi = fresh_valid["date"].min(), fresh_valid["date"].max()
    keep = stored[(stored["date"] < lo) | (stored["date"] > hi)]
    merged = pd.concat([keep, fresh_valid], ignore_index=True)
    merged = merged.drop_duplicates("date", keep="last").sort_values("date", kind="stable")
    return merged.reset_index(drop=True)
