from pathlib import Path

import pytest

from nvda.features import make_training_set
from nvda.model import fit_model, predict_proba_up
from nvda.registry import ModelRegistry
from tests.test_features import synth


@pytest.fixture()
def model_and_df():
    df = synth(400)
    X, y, _ = make_training_set(df)
    return fit_model(X, y), df


def test_save_promote_current_and_sha(tmp_path, model_and_df):
    model, df = model_and_df
    reg = ModelRegistry(tmp_path)
    assert reg.current() is None and reg.load_current() is None
    rec = reg.save_candidate(model, {"trained_through": "2020-01-01", "data_sha256": "a" * 64, "metrics": {}})
    assert rec["version"] == "nvda-v1" and rec["status"] == "candidate" and len(rec["sha256"]) == 64
    assert (tmp_path / "nvda-v1" / "metadata.json").exists()
    reg.promote("nvda-v1", "ok")
    assert reg.current()["version"] == "nvda-v1"
    loaded, r = reg.load_current()
    assert 0 < predict_proba_up(loaded, df) < 1 and r["version"] == "nvda-v1"


def test_reject_does_not_change_current(tmp_path, model_and_df):
    model, _ = model_and_df
    reg = ModelRegistry(tmp_path)
    reg.save_candidate(model, {})
    reg.promote("nvda-v1", "ok")
    reg.save_candidate(model, {})
    rec = reg.reject("nvda-v2", "bad")
    assert rec["status"] == "rejected" and reg.current()["version"] == "nvda-v1"
    assert [h["version"] for h in reg.history()] == ["nvda-v1", "nvda-v2"]


def test_rollback(tmp_path, model_and_df):
    model, _ = model_and_df
    reg = ModelRegistry(tmp_path)
    for _ in range(2):
        v = reg.save_candidate(model, {})["version"]
        reg.promote(v, "ok")
    assert reg.current()["version"] == "nvda-v2"
    assert reg.rollback("regression")["version"] == "nvda-v1"
    assert reg.current()["version"] == "nvda-v1"
    assert reg.rollback("again") is None


def test_corrupted_model_falls_back_to_previous(tmp_path, model_and_df):
    model, _ = model_and_df
    reg = ModelRegistry(tmp_path)
    for _ in range(2):
        v = reg.save_candidate(model, {})["version"]
        reg.promote(v, "ok")
    p = Path(tmp_path) / "nvda-v2" / "model.joblib"
    p.write_bytes(p.read_bytes() + b"corrupt")
    loaded, rec = reg.load_current()
    assert rec["version"] == "nvda-v1" and loaded is not None
    assert reg.current()["version"] == "nvda-v1"
    assert any(e["action"] == "fallback" for e in reg._state()["events"])


def test_all_corrupt_returns_none(tmp_path, model_and_df):
    model, _ = model_and_df
    reg = ModelRegistry(tmp_path)
    reg.save_candidate(model, {})
    reg.promote("nvda-v1", "ok")
    p = Path(tmp_path) / "nvda-v1" / "model.joblib"
    p.write_bytes(b"junk")
    assert reg.load_current() is None
