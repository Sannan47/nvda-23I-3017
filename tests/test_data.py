import hashlib
import json

import pandas as pd
import pytest

from nvda.data import (
    REQUIRED_COLUMNS,
    canonical_sha256,
    file_sha256,
    load_bars_csv,
    merge_history,
    validate_bars,
)


def bar(d="2025-03-06", o=120.0, h=124.0, lo=119.0, c=123.0, v=210000000):
    return {"date": d, "open": o, "high": h, "low": lo, "close": c, "volume": v}


def test_valid_rows_pass():
    r = validate_bars([bar("2025-03-06"), bar("2025-03-07")])
    assert r.ok and len(r.valid) == 2 and r.latest_valid and r.latest_date == "2025-03-07"
    assert list(r.valid.columns) == REQUIRED_COLUMNS


@pytest.mark.parametrize(
    "mutation",
    [
        {"close": None},
        {"volume": -1},
        {"volume": 1.5},
        {"volume": True},
        {"high": 100.0},  # high < low/open/close
        {"low": 121.0, "open": 120.0},  # low above open
        {"open": 130.0},  # open above high
        {"close": 0.0},
        {"open": -1.0},
        {"date": "2025-13-45"},
        {"date": "not-a-date"},
        {"close": float("nan")},
        {"close": float("inf")},
        {"high": float("inf")},
        {"volume": float("nan")},
    ],
)
def test_each_rule_rejects(mutation):
    b = bar()
    b.update(mutation)
    r = validate_bars([bar("2025-03-05"), b])
    assert len(r.valid) == 1
    assert len(r.invalid) == 1 and r.invalid[0]["index"] == 1 and r.invalid[0]["reasons"]
    assert not r.ok


def test_missing_field_invalid():
    b = bar()
    del b["close"]
    r = validate_bars([b])
    assert r.valid.empty and "missing_close" in r.invalid[0]["reasons"]


def test_integer_valued_float_volume_ok():
    r = validate_bars([bar(v=2.0e8)])
    assert r.ok and int(r.valid.volume.iloc[0]) == 200000000


def test_identical_duplicates_collapse():
    r = validate_bars([bar("2025-03-06"), bar("2025-03-06")])
    assert len(r.valid) == 1 and r.duplicate_dates == ["2025-03-06"] and not r.ok and not r.invalid


def test_conflicting_duplicates_drop_all():
    r = validate_bars([bar("2025-03-05"), bar("2025-03-06"), bar("2025-03-06", c=122.0)])
    assert list(r.valid.date) == ["2025-03-05"]
    assert r.duplicate_dates == ["2025-03-06"]
    assert len(r.invalid) == 2
    assert r.latest_date == "2025-03-06" and not r.latest_valid


def test_sorting_normalised_not_error():
    r = validate_bars([bar("2025-03-07"), bar("2025-03-06")])
    assert r.ok and list(r.valid.date) == ["2025-03-06", "2025-03-07"]


def test_latest_invalid_flag():
    r = validate_bars([bar("2025-03-05"), bar("2025-03-06", c=None)])
    assert not r.latest_valid and r.latest_date == "2025-03-06" and r.n_received == 2


def test_empty_input():
    r = validate_bars([])
    assert r.valid.empty and r.latest_date is None and not r.latest_valid and r.ok


def test_canonical_hash_matches_spec_reference():
    bars = [bar("2025-03-07", 123.0, 126.0, 122.0, 125.0, 230000000), bar("2025-03-06")]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert canonical_sha256(bars) == hashlib.sha256(ref.encode("utf-8")).hexdigest()
    assert canonical_sha256(list(reversed(bars))) == canonical_sha256(bars)
    shuffled_keys = [dict(reversed(list(b.items()))) for b in bars]
    assert canonical_sha256(shuffled_keys) == canonical_sha256(bars)


def test_canonical_hash_none_on_nan():
    assert canonical_sha256([bar(c=float("nan"))]) is None


def test_merge_history_replaces_covered_and_keeps_older():
    stored = pd.DataFrame([bar("2025-03-03"), bar("2025-03-04"), bar("2025-03-05", c=100.0)])
    fresh = pd.DataFrame([bar("2025-03-05", c=121.0), bar("2025-03-06")])
    m = merge_history(stored, fresh)
    assert list(m.date) == ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"]
    assert m.loc[m.date == "2025-03-05", "close"].iloc[0] == 121.0
    assert m.date.is_unique


def test_merge_history_keeps_dates_outside_range_and_gap_inside_replaced():
    stored = pd.DataFrame([bar("2025-03-03"), bar("2025-03-05"), bar("2025-03-10")])
    fresh = pd.DataFrame([bar("2025-03-04"), bar("2025-03-06")])
    m = merge_history(stored, fresh)
    # 03-05 lies inside the fresh range but is absent from it: snapshot is authoritative, dropped
    assert list(m.date) == ["2025-03-03", "2025-03-04", "2025-03-06", "2025-03-10"]


def test_merge_history_empty_cases():
    s = pd.DataFrame([bar("2025-03-03")])
    assert list(merge_history(s, s.iloc[0:0]).date) == ["2025-03-03"]
    assert list(merge_history(s.iloc[0:0], s).date) == ["2025-03-03"]


def test_load_bars_csv_filters_by_name(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "date,open,high,low,close,volume,Name\n"
        "2025-03-07,1,2,1,2,10,NVDA\n2025-03-06,1,2,1,2,10,NVDA\n2025-03-06,5,6,5,6,10,AAPL\n"
    )
    d = load_bars_csv(p)
    assert list(d.columns) == REQUIRED_COLUMNS
    assert list(d.date) == ["2025-03-06", "2025-03-07"]
    assert len(load_bars_csv(p, "AAPL")) == 1


def test_load_bars_csv_without_name_and_file_sha(tmp_path):
    p = tmp_path / "y.csv"
    p.write_text("date,open,high,low,close,volume\n2025-03-06,1,2,1,2,10\n")
    assert len(load_bars_csv(p)) == 1
    assert file_sha256(p) == hashlib.sha256(p.read_bytes()).hexdigest()
