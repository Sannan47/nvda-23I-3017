"""Training pipeline: TRAIN -> QUALITY_CHECK -> PROMOTE / REJECT / BLOCKED, with MLflow tracking."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from nvda import policy
from nvda.features import make_training_set
from nvda.model import (
    DEFAULT_PARAMS,
    fit_model,
    holdout_scores,
    quality_gate,
    score_fitted,
    select_family,
    walk_forward_evaluate,
)
from nvda.registry import ModelRegistry

EXPERIMENT = "nvda-direction"


def _trained_through(df: pd.DataFrame, dates: pd.Series) -> str:
    """Latest date of any observation used in fitting, including the label's next-day close."""
    last_labeled = dates.index[-1]
    pos = df.index.get_loc(last_labeled)
    return str(df["date"].iloc[pos + 1])


def _count_new_labels(df: pd.DataFrame, trained_through: str | None) -> int:
    if not trained_through:
        return len(df)
    _, _, dates = make_training_set(df)
    # a label at date d is "new" if its next-day close (the following date) is after the cutoff
    return int((dates.astype(str) >= trained_through).sum())


def _result(outcome, reason, **kw) -> dict:
    base = {"outcome": outcome, "version": None, "sha256": None, "gate": {}, "metrics": {},
            "mlflow_run_id": None, "trained_through": None, "reason": reason}
    base.update(kw)
    return base


def _mlflow_setup():
    import mlflow
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def run_training(df, registry: ModelRegistry, trigger: dict, data_version: str, data_sha256: str,
                 incumbent=None, params: dict | None = None) -> dict:
    """``incumbent`` is an optional fitted model (the serving one); its record is read from the registry."""
    df = df.reset_index(drop=True)
    try:
        X, y, dates = make_training_set(df)
        inc_rec = registry.current() if incumbent is not None or registry.current() else None
        if len(X) < policy.MIN_TRAIN_LABELED_ROWS:
            return _result("blocked", f"only {len(X)} labeled rows; need {policy.MIN_TRAIN_LABELED_ROWS}")
        if inc_rec is not None:
            new = _count_new_labels(df, inc_rec.get("trained_through"))
            if new < policy.MIN_NEW_LABELS_FOR_RETRAIN:
                return _result("blocked", f"only {new} new labels after {inc_rec.get('trained_through')}; "
                               f"need {policy.MIN_NEW_LABELS_FOR_RETRAIN}",
                               trained_through=inc_rec.get("trained_through"))
        params = {**DEFAULT_PARAMS, **(params or {})}
        trained_through = _trained_through(df, dates)
        model = fit_model(X, y, params)
        wf = walk_forward_evaluate(df, params)
        cand_hold = holdout_scores(lambda Xt, yt: fit_model(Xt, yt, params), df)
        inc_model = incumbent
        if inc_model is None and inc_rec is not None:
            loaded = registry.load_current()
            inc_model = loaded[0] if loaded else None
        inc_hold = score_fitted(inc_model, df) if inc_model is not None else None
        passed, gate = quality_gate(cand_hold, inc_hold)
        metrics = {f"wf_{k}": v for k, v in wf.items() if isinstance(v, (int, float))}
        metrics.update({f"holdout_{k}": v for k, v in cand_hold.items()})
        if inc_hold:
            metrics.update({f"incumbent_holdout_{k}": v for k, v in inc_hold.items()})

        mlflow = None
        mlflow_error = None
        try:
            mlflow = _mlflow_setup()
        except Exception as exc:  # noqa: BLE001 - tracking must not break training
            mlflow_error = f"{type(exc).__name__}: {exc}"[:300]
        run_ctx = mlflow.start_run(run_name=f"train-{trigger.get('kind', 'manual')}") if mlflow else None
        run_id = run_ctx.info.run_id if run_ctx else None
        try:
            meta = {"trained_through": trained_through, "data_sha256": data_sha256, "data_version": data_version,
                    "metrics": metrics, "mlflow_run_id": run_id, "params": params, "trigger": trigger,
                    "n_train_rows": len(X), "feature_columns": list(X.columns)}
            rec = registry.save_candidate(model, meta)
            if passed:
                registry.promote(rec["version"], "quality gate passed")
                outcome, reason = "promoted", "quality gate passed"
            else:
                reason = "quality gate failed: " + ", ".join(gate["failed_checks"])
                registry.reject(rec["version"], reason)
                outcome = "rejected"
            if mlflow:
                _log_mlflow(mlflow, model, rec, params, metrics, gate, trigger, data_version, data_sha256,
                            trained_through, passed, outcome, X)
        finally:
            if mlflow:
                mlflow.end_run()
        return _result(outcome, reason, version=rec["version"], sha256=rec["sha256"], gate=gate,
                       metrics=metrics, mlflow_run_id=run_id, trained_through=trained_through,
                       mlflow_error=mlflow_error)
    except Exception as exc:  # noqa: BLE001
        return _result("failed", f"{type(exc).__name__}: {exc}")


def _log_mlflow(mlflow, model, rec, params, metrics, gate, trigger, data_version, data_sha256,
                trained_through, passed, outcome, X):
    flat = {k: str(v) for k, v in params.items()}
    mlflow.log_params({**flat, "n_train_rows": len(X), "model_version": rec["version"]})
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    mlflow.set_tags({"data_version": data_version, "data_sha256": data_sha256, "trained_through": trained_through,
                     "trigger": json.dumps(trigger, sort_keys=True, default=str)[:5000],
                     "gate_passed": str(passed).lower(), "outcome": outcome,
                     "model_version": rec["version"], "model_sha256": rec["sha256"]})
    with tempfile.TemporaryDirectory() as tmp:
        gp = Path(tmp) / "gate.json"
        gp.write_text(json.dumps(gate, indent=2, default=str), encoding="utf-8")
        mlflow.log_artifact(str(gp))
        mlflow.log_artifact(str(Path(rec["path"]).parent / "metadata.json"))
    try:
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
    except Exception as exc:  # noqa: BLE001
        mlflow.set_tag("log_model_error", f"{type(exc).__name__}: {exc}"[:500])


def main(argv=None) -> int:
    from nvda.data import canonical_sha256, file_sha256, load_bars_csv

    ap = argparse.ArgumentParser(description="Initial NVDA model training")
    ap.add_argument("--data", default="data/nvda.csv")
    ap.add_argument("--models", default="models")
    ap.add_argument("--evidence", default="evidence")
    ap.add_argument("--data-version", default=None)
    args = ap.parse_args(argv)

    df = load_bars_csv(args.data)
    data_sha = file_sha256(args.data)
    canon = canonical_sha256(df.to_dict("records")) or data_sha
    data_version = args.data_version or f"nvda.csv@{data_sha[:12]}"
    evidence = Path(args.evidence)
    evidence.mkdir(parents=True, exist_ok=True)

    selection = select_family(df)
    best = min(selection, key=lambda k: selection[k]["brier"])
    (evidence / "model_selection.json").write_text(json.dumps({
        "protocol": "expanding-window walk-forward, 5 folds x 60 rows, strictly chronological; "
                    "baseline = rolling UP-rate of last 60 labels clipped [0.05,0.95]",
        "default_params": DEFAULT_PARAMS, "best_by_brier": best, "candidates": selection,
    }, indent=2), encoding="utf-8")

    registry = ModelRegistry(args.models)
    res = run_training(df, registry, {"kind": "initial", "source": args.data}, data_version, canon)
    print(f"outcome={res['outcome']} version={res['version']} reason={res['reason']}")
    for name, s in selection.items():
        print(f"  {name:28s} brier={s['brier']:.4f} baseline={s['baseline_brier']:.4f} skill={s['brier_skill']:+.4f}")
    if res["outcome"] in {"promoted", "rejected"}:
        m = res["metrics"]
        print(f"walk-forward brier={m['wf_brier']:.4f} vs baseline={m['wf_baseline_brier']:.4f} "
              f"skill={m['wf_brier_skill']:+.4f}")
        rec = registry.current() or registry.history()[-1]
        (evidence / "model_manifest.json").write_text(json.dumps({
            "path": rec["path"], "version": rec["version"], "sha256": rec["sha256"],
            "trained_through": rec["trained_through"], "data_sha256": data_sha, "canonical_data_sha256": canon,
            "data_version": data_version, "mlflow_run_id": rec["mlflow_run_id"], "metrics": res["metrics"],
            "outcome": res["outcome"], "gate": res["gate"],
        }, indent=2, default=str), encoding="utf-8")
    if res["outcome"] == "blocked":
        print("training skipped by policy (not an error): the registry already holds a model and there are "
              "not enough new labels; the serving model is unchanged")
    elif res["outcome"] == "rejected":
        print("candidate rejected by the quality gate (not an error); the serving model is unchanged")
    # only an unexpected training failure is an error; blocked/rejected are policy outcomes
    return 1 if res["outcome"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
