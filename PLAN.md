# PLAN: NVDA Market Intelligence (roll 23I-3017)

**Deadline:** 14:15 · **Started:** 10:19 · **Last update:** 10:40 · **Rubric verified:** 0/100
**Repo:** github.com/Sannan47/nvda-23I-3017 (public) · **Project root:** `C:\Study\MLOPS\exam` · **Image:** ghcr.io/sannan47/nvda-23i-3017

This file is the initial plan and its evolution (statuses and the "Plan changes" log at the bottom). Decisions and rationale: DECISIONS.md.

## Goal
A self-operating service that, for every released NVDA trading session, fetches the visible bars, validates them, checks drift, predicts P(next close > close), submits an idempotent receipt-backed decision to the instructor API, retrains automatically on actionable drift (quality-gated promotion with fallback), and exposes health/metrics/agent status, all started by `docker compose up --build -d`.

## Architecture (one Python package `src/nvda`, one app container + support services)
```
            ┌──────────── app container (FastAPI :8000 + agent thread) ─────────────┐
 instructor │ client.py ──► agent.py (state machine + tools) ──► store.py (sqlite)  │
 API / mock │   FETCH → VALIDATE(data.py) → DRIFT_CHECK(drift.py) → PREDICT(model)   │
 (:9000)    │   → SUBMIT(client) → [RETRAIN_REQUESTED → TRAIN(train.py) →            │
            │      QUALITY_CHECK(policy gate) → PROMOTE/REJECT(registry.py)]         │
            │ api.py: /health /ready /prediction/latest /metrics /agent/status      │
            └──────┬───────────────────────────┬──────────────────────────┬─────────┘
                   │ runs/artifacts            │ scrape /metrics          │ evidence/*.jsonl, snapshots,
                   ▼                           ▼                          ▼ models (named volumes)
              mlflow :5000          prometheus :9090 → alertmanager :9093 → Slack
                                        └──► grafana :3000 (provisioned dashboard)
```
Offline mode: CSV only, never contacts the instructor API (trains/loads model, serves endpoints).
Replay mode: the listener starts automatically and polls `GET /v1/session` at `poll_seconds`.

## Rubric map
| # | Requirement | Marks | Tasks | Status |
|---|---|---|---|---|
| P1 | Initial plan in git (3), decisions/risks (3), incremental dev (2), challenge.md (2) | 10 | T0, T10, Opus | ⬜ |
| D1 | Ingestion/normalisation (3), validation (4), DVC 2 snapshots + hashes, reproducible (3) | 10 | T1 | ⬜ |
| M1 | Leakage-safe chronological design (5), model selection + OOS eval (4), valid predictions/replay skill (6) | 15 | T2, T5 | ⬜ |
| L1 | MLflow real runs + lineage (4), reloadable versioned model (3), promotion/rollback gate (3) | 10 | T2, T7 | ⬜ |
| O1 | Compose boot/network/persistence (6), GH Actions tests+build (5), image publish (2), secrets hygiene (2) | 15 | T4, T8 | ⬜ |
| A1 | Autonomous event/tool decisions + traces (6), authenticated idempotent submissions (5), evidence delivery + replay completion (4) | 15 | T3, T5 | ⬜ |
| N1 | Prometheus + Grafana queries (4), Alertmanager→Slack (3), drift detection + auto trigger (4), auto retrain/gate/deploy/fallback (4) | 15 | T4, T6, T5, T8 | ⬜ |
| T  | Tests: data quality, leakage, contract, duplicates, promotion/fallback (4); suite passes on fresh build (1) | 5 | all | ⬜ |
| AI | prompts.jsonl: decomposed prompts, constraints, iteration, verification, reflection | 5 | Opus | ⬜ |
| B  | Bonus: Kubernetes deployment (3) + scaling (2) | +5 | T9 | ⬜ |

## Waves
- **Wave 0 (Opus):** skeleton, config.py, policy.py, PLAN.md, public repo. ✅ when pushed.
- **Wave 1 (parallel):** T1 data+DVC · T2 model/registry/train+MLflow · T3 mock instructor API + client · T4 infra (metrics, Docker, Compose, monitoring, CI)
- **Wave 2 (parallel):** T5 agent+store+API service · T6 drift · T7 MLflow/DVC lineage runs + manifest
- **Wave 3:** T8 end-to-end replay demo vs mock (compose, scenarios, Slack alert) · T10 docs (README, DECISIONS, submission.json) · T9 K8s bonus
- **Final (Opus):** fresh-build test, CI green, GHCR image, final SHA (by 13:45 latest)

Status legend: ⬜ todo · 🔄 in progress · 🔧 fix-up n · ✅ verified · ❌ cut (reason)

## Shared facts (every card)
- Project root `C:\Study\MLOPS\exam` (git repo; **Opus commits and pushes, agents never run git**). `_assignment/` is read-only input (spec: `_assignment/README.md`, the authoritative contract).
- Python package lives in `src/nvda/` (import as `nvda.*`; pytest has `pythonpath=["src","."]`). Run tools from the project root as `python -m pytest`, `python -m ruff check .`. Host Python already has every package; do not pip install.
- Owned by Opus, read-only for agents: `src/nvda/config.py` (Settings via `get_settings()`), `src/nvda/policy.py` (frozen thresholds), `requirements*.txt`, `pyproject.toml`, `.gitignore`, `.env.example`, `PLAN.md`.
- Runtime layout (container paths, configurable): dataset `/data/nvda.csv`, models `MODEL_DIR=/models`, evidence `EVIDENCE_PATH=/evidence`. Locally: `data/nvda.csv`, `models/`, `evidence/`.
- Roll number `23I-3017` only via `ROLL_NO` env (never hardcode in src/). Never log or print tokens.
- Dates are `YYYY-MM-DD` strings throughout; bars are dicts `{date, open, high, low, close, volume}`.
- Label: y_t = 1 if close_{t+1} > close_t else 0 (ties = 0). The last visible row has no label.
- Container requirements pin fastapi==0.116.1 (avoids the FastAPI/OpenTelemetry 500 bug on newer versions).

## Interfaces (contracts between cards; implement exactly these names)
**`nvda.data` (T1)**
- `REQUIRED_COLUMNS = ["date","open","high","low","close","volume"]`
- `load_bars_csv(path, symbol="NVDA") -> pd.DataFrame`: if a `Name` column exists keep only `Name == symbol`; keep REQUIRED_COLUMNS; date → `YYYY-MM-DD` str; sorted ascending; reset index.
- `validate_bars(bars: list[dict]) -> ValidationReport` (dataclass): `valid: pd.DataFrame` (rows passing all rules, duplicate dates resolved by dropping ALL rows of a conflicting duplicate date, identical duplicates collapsed), `invalid: list[dict]` (`{"index","date","reasons":[...]}`), `duplicate_dates: list[str]`, `n_received: int`, `latest_date: str|None` (max date received), `latest_valid: bool` (the latest received date survived validation), `ok` property (no invalid rows and no duplicates). Rules exactly per spec table: valid ISO date; finite positive open/high/low/close; high ≥ max(open, close, low); low ≤ min(open, close, high); volume non-negative integer (int-valued floats like 2.0e8 OK; 1.5 invalid; bool invalid); missing/null fields invalid; non-chronological order is normalised by sorting (not an error).
- `canonical_sha256(bars: list[dict]) -> str|None`: `sorted(bars, key=date)` (stable) then `json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` UTF-8 sha256 hex; returns None if serialisation fails.
- `merge_history(stored: pd.DataFrame, fresh_valid: pd.DataFrame) -> pd.DataFrame`: fresh snapshot is authoritative for every date it covers (replaces stored rows for those dates, also removes stored dates that the snapshot's covered date range now omits? NO: keep stored dates outside the snapshot's [min,max] range only); result sorted, unique dates.
- `file_sha256(path) -> str`.

**`nvda.features` (T2)**: `FEATURE_COLUMNS: list[str]`; `build_features(df) -> pd.DataFrame` (same index; row t uses only rows ≤ t); `build_labels(df) -> pd.Series` (NaN for the last row); `make_training_set(df) -> (X, y, dates)` (drops rows with NaN features or labels).

**`nvda.model` (T2)**: `baseline_probability(y: pd.Series) -> float` (UP fraction of the last `policy.BASELINE_WINDOW` labels, clipped to BASELINE_CLIP, 0.5 if empty); `brier(y, p) -> float`; `fit_model(X, y, params=None) -> sklearn estimator`; `predict_proba_up(model, df) -> float` (for the LAST row of df, clipped to PROB_CLIP); `walk_forward_evaluate(df, params=None, n_folds=5, test_size=60) -> dict` (brier, baseline_brier, brier_skill, accuracy, balanced_accuracy, roc_auc, log_loss, coverage, n_test); `quality_gate(candidate_holdout: dict, incumbent_holdout: dict|None) -> tuple[bool, dict]` using `policy.GATE_*`; `holdout_scores(model_factory, df) -> dict` (fit on all labeled rows before the last GATE_HOLDOUT_ROWS, score those rows; returns brier, baseline_brier, prob_std, calibration_gap, n).

**`nvda.registry` (T2)**: `ModelRegistry(root)` with `save_candidate(model, meta: dict) -> dict` (assigns `nvda-v{N}`, writes `root/<version>/model.joblib` + `metadata.json` incl. `sha256` of the joblib file, `trained_through`, `data_sha256`, `metrics`, `mlflow_run_id`, `status:"candidate"`), `promote(version, reason) -> dict`, `reject(version, reason) -> dict`, `current() -> dict|None` (serving record), `load_current() -> (model, record)` (verifies sha256; on failure falls back to the previous promoted version and records it), `rollback(reason) -> dict|None`, `history() -> list[dict]`. State file `root/registry.json` (atomic writes).

**`nvda.train` (T2)**: `run_training(df, registry, trigger: dict, data_version: str, data_sha256: str, incumbent=None) -> dict` performs TRAIN → QUALITY_CHECK → PROMOTE/REJECT/BLOCKED, logs an MLflow run when `MLFLOW_TRACKING_URI` is set (else local `mlruns/` file store), returns `{"outcome": "promoted"|"rejected"|"blocked"|"failed", "version", "sha256", "gate": {...}, "metrics": {...}, "mlflow_run_id", "trained_through", "reason"}`. CLI: `python -m nvda.train --data data/nvda.csv --models models --evidence evidence` (initial training; writes `evidence/model_manifest.json`).

**`nvda.drift` (T6)**: `DRIFT_POLICY: dict` (frozen); `check_drift(reference: pd.DataFrame, current: pd.DataFrame, matured: list[dict]) -> dict` → `{"detected": bool, "sufficient": bool, "data": {...per-statistic value/threshold/window...}, "performance": {...}, "reasons": [...]}`. `matured` items: `{"probability_up": float, "label": int}`.

**`nvda.client` (T3)**: `MarketClient(base_url, token, timeout=10)`: `get_session() -> dict`, `get_bars(limit) -> dict`, `post_prediction(payload) -> (status:int|None, body:dict|None, error:str|None)`, `post_agent_event(payload) -> same`. Classifies errors: `AuthError` (401/403), `ContractError` (422), `ConflictError` (409), `TransientError` (429/5xx/network, has `retry_after`). `call_with_retries(fn, deadline_utc: datetime|None, max_attempts=5)` retries only TransientError with backoff honouring Retry-After and the deadline. Never logs the token.

**`nvda.metrics` (T4)**: prometheus_client objects with EXACT names: `nvda_predictions_total{status}` Counter, `nvda_data_validation_failures_total` Counter, `nvda_drift_detected` Gauge, `nvda_model_retrains_total{outcome}` Counter (promoted|rejected|failed), `nvda_prediction_latency_seconds` Histogram, `nvda_submission_failures_total` Counter; extras: `nvda_model_info{version,sha256}` Gauge=1, `nvda_drift_statistic{name}` Gauge, `nvda_events_processed_total{outcome}` Counter, `nvda_agent_up` Gauge, `nvda_last_event_timestamp_seconds` Gauge, `nvda_retrain_blocked_total` Counter, `nvda_evidence_delivery_failures_total` Counter. Pre-initialise label values so series exist before the first event. `render() -> (bytes, content_type)`.

**`nvda.store` + `nvda.agent` + `nvda.api` (T5)**: described in T5.

---

## Task cards

### T1: Data ingestion, validation, DVC snapshots · Status: ⬜ · Rubric: D1, T · Depends on: T0
**Owns:** `src/nvda/data.py`, `scripts/prepare_data.py`, `data/` (DVC-tracked), `.dvc/`, `.dvcignore`, `dvc-storage/`, `data/*.dvc`, `tests/test_data.py`, `evidence/data_versions.json`
**Context:** Spec section 4 (dataset fields/validation) and "Prediction submission example" (canonical hash) in `_assignment/README.md`. Input CSV `_assignment/all_stocks_5yr.csv` has ALL S&P 500 stocks plus a `Name` column; NVDA = 1,259 rows 2013-02-08..2018-02-07. DVC 3.67 via `python -m dvc`. Rubric wants: "Version an initial training snapshot and a changed snapshot; record hashes and make data retrieval reproducible via accessible DVC storage or packaged cache."
**Steps:**
1. Implement `nvda.data` exactly per Interfaces.
2. `scripts/prepare_data.py --source _assignment/all_stocks_5yr.csv --out data/nvda.csv [--until YYYY-MM-DD]`: filter NVDA, normalise, validate (fail loudly if invalid), write CSV with exactly the 6 columns.
3. DVC (do NOT run git; Opus commits): `python -m dvc init` (if `.dvc/` absent), local remote `dvc-storage/` as default (`python -m dvc remote add -d localstore dvc-storage`). Snapshot 1 "initial training snapshot": `data/nvda.csv` through **2016-12-30**; `dvc add data/nvda.csv`; `dvc push`; copy the resulting `data/nvda.csv.dvc` to `evidence/dvc/nvda.csv.v1.dvc`. Snapshot 2 "changed snapshot": regenerate full range through 2018-02-07; `dvc add`; `dvc push`. Write `evidence/data_versions.json` with both versions: rows, first/last date, md5 (from .dvc), sha256 (file), canonical_sha256 of bars, description. Ensure `.gitignore` lines DVC adds go to `data/.gitignore` (not the root one).
4. `tests/test_data.py`: valid rows pass; each rule fails (null close, negative volume, fractional volume, high<low, open outside [low,high], non-positive price, bad date, NaN/inf); duplicate identical vs conflicting; sorting; canonical hash equals the spec reference `json.dumps` on a known input and is order-insensitive; `merge_history` replaces covered dates and preserves older ones; `load_bars_csv` filters by Name.
**Acceptance (Opus re-runs from project root):**
- `python -m pytest -q tests/test_data.py` → all passed
- `python -m ruff check src/nvda/data.py scripts tests/test_data.py` → All checks passed!
- `python -m dvc status` → up to date; `python -m dvc push` → everything up to date; `ls dvc-storage` non-empty; `cat data/nvda.csv.dvc` (2018 snapshot), `evidence/dvc/nvda.csv.v1.dvc` (2016 snapshot), different md5
- `python -c "from nvda.data import load_bars_csv; d=load_bars_csv('data/nvda.csv'); print(len(d), d.date.iloc[0], d.date.iloc[-1])"` (with PYTHONPATH=src) → `1259 2013-02-08 2018-02-07`
**Leave running:** nothing
**Verification log:** —

### T2: Features, model, registry, training + MLflow · Status: ⬜ · Rubric: M1, L1, T · Depends on: T0 (uses `nvda.data.load_bars_csv` from T1 for the CLI only; tests must use synthetic DataFrames)
**Owns:** `src/nvda/features.py`, `src/nvda/model.py`, `src/nvda/registry.py`, `src/nvda/train.py`, `tests/test_features.py`, `tests/test_model.py`, `tests/test_registry.py`
**Context:** Spec section 4 ("Prediction task"), the rubric line on replay skill: "baseline probability is the historical UP fraction over up to 60 valid canonical visible labeled transitions, clipped to [0.05,0.95] ... Score 2 × clamp(1 − model mean Brier / baseline mean Brier, 0, 1)". Daily direction is close to a coin flip, so **Brier vs that baseline is the metric that matters**: favour well-calibrated, strongly regularised probabilities over accuracy. Policy constants: `src/nvda/policy.py`. MLflow 3.18 on host: use `mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")`; tracking URI from env `MLFLOW_TRACKING_URI` else `file:./mlruns`. Experiment name `nvda-direction`.
**Steps:**
1. `features.py`: causal features only (computed from rows ≤ t): log returns (1,2,5,10), rolling volatility (5,20), high-low range / close, close vs SMA(5,20) ratio, volume log-ratio vs 20-day mean, gap open vs prev close, day-of-week is NOT allowed (keep price/volume only). No centred windows, no `shift(-k)` in features; labels via `shift(-1)` only in `build_labels`.
2. `model.py`: candidate families evaluated by walk-forward (expanding window, 5 folds × 60 test rows, strictly chronological): (a) baseline UP-rate, (b) LogisticRegression (StandardScaler, L2, C≈0.05–0.1), (c) HistGradientBoostingClassifier (shallow) **with** probability shrinkage toward the baseline. Choose the default family by walk-forward Brier (justify in the report; write the comparison to `evidence/model_selection.json`). `predict_proba_up` clips to PROB_CLIP and must be finite. `quality_gate` implements policy.GATE_* exactly and returns a details dict with every measured value and threshold. `holdout_scores` per Interfaces.
3. `registry.py` per Interfaces (atomic JSON write via temp file + `os.replace`; sha256 verification on load; fallback to previous promoted version; if nothing loadable return None so the agent can use the baseline fallback).
4. `train.py` per Interfaces: `run_training` → if labeled rows < MIN_TRAIN_LABELED_ROWS or (incumbent exists and new labels after incumbent `trained_through` < MIN_NEW_LABELS_FOR_RETRAIN) → outcome `blocked` (no fit). Else fit candidate, compute holdout scores for candidate and incumbent (incumbent rescored on the same holdout), apply gate, save candidate, promote or reject, log MLflow run (params, metrics incl. walk-forward + holdout, tags: data_version, data_sha256, trained_through, trigger, gate_passed, outcome; artifacts: model, metadata.json, gate.json). CLI per Interfaces (initial training on the full CSV; writes `evidence/model_manifest.json` = path, version, sha256, trained_through, data_sha256, data_version, mlflow_run_id, metrics).
5. Tests: features at t identical whether or not future rows exist (leakage test); label correctness incl. ties → 0 and last row NaN; training cutoff never exceeds data; walk-forward test indices strictly after train indices; baseline clip/window; gate passes a good candidate and rejects a bad one (e.g. constant 0.9 predictor); registry promote/reject/current/rollback; corrupted model file (sha mismatch) → falls back to previous version; probabilities in [0,1].
**Acceptance (Opus re-runs):**
- `python -m pytest -q tests/test_features.py tests/test_model.py tests/test_registry.py` → all passed
- `python -m ruff check src/nvda/features.py src/nvda/model.py src/nvda/registry.py src/nvda/train.py tests/` → clean
- (after T1) `python -m nvda.train --data data/nvda.csv --models models --evidence evidence` (PYTHONPATH=src) → prints outcome promoted, version nvda-v1, walk-forward brier vs baseline; `evidence/model_manifest.json` + `evidence/model_selection.json` exist
**Leave running:** nothing
**Verification log:** —

### T3: Mock instructor API + market client · Status: ⬜ · Rubric: A1, T · Depends on: T0
**Owns:** `mock_server/` (app + Dockerfile), `src/nvda/client.py`, `tests/test_client.py`, `tests/test_mock_server.py`
**Context:** The whole "Shared integration contract (v1)", "Event release and listener protocol", "Prediction submission example", "Prediction logging and receipts" and "Central operational evidence contract (v2)" sections of `_assignment/README.md` are the spec. No real instructor API exists during development; the mock is our stand-in for tests and the end-to-end demo, and must NEVER be used in replay against the real server.
**Steps:**
1. `mock_server/app.py` (FastAPI, port 9000, run `python -m uvicorn mock_server.app:app --port 9000`): loads bars from `MOCK_DATASET` (default `data/nvda.csv`, NVDA filtered if a Name column exists) and replays: history visible through `MOCK_START_DATE` (WAITING), then each `POST /mock/advance` (or auto-advance every `MOCK_EVENT_SECONDS` if set > 0) releases the next bar as an OPEN event with `event_id` `evt-0001`…, `deadline_utc` = now + `MOCK_EVENT_WINDOW` (default 90 s), then CLOSED when the deadline passes, FINISHED after `MOCK_EVENTS` events (final bar visible, null event_id/next_session/deadline). `next_session` = the actual next date in the dataset. Auth: `Authorization: Bearer $MOCK_TOKEN` (default `dev-token`) else 401; session id `MOCK_SESSION_ID` (default `mock-01`). `GET /v1/bars?limit` returns last `limit` visible bars. Scenario knobs via env or `POST /mock/scenario` JSON: `malformed` (list of event numbers whose latest bar gets null close / negative volume / high<low / duplicate date), `repair_next` (repair that bar on the next release), `drift_from_event` with `return_scale`, `volume_scale` (synthetic shifted bars generated from the real ones), `fail_rate_503` (random transient failures), `rate_limit_every` (429 with Retry-After: 1). `POST /v1/predictions`: validate schema (schema_version, roll_no, session_id, event_id, symbol, as_of, target_date, status, direction, probability_up, model_version, model_sha256, trained_through, data_sha256, drift_detected, reason_code), status rules (PREDICTED: direction consistent with p>0.5, p in [0,1]; ABSTAINED: direction & probability null, reason_code in the enum), 201 + receipt for new, 200 + same receipt for identical retry, 409 for a conflicting payload or a closed/stale event, 422 for invalid, 403 for roll/session mismatch. `POST /v1/agent-events`: per v2 contract (required keys, action enum, evidence_id ≤128, 64 KiB limit → 413), idempotent by (session, roll, evidence_id). Inspection endpoints: `GET /mock/submissions`, `GET /mock/evidence`, `GET /mock/state`. `mock_server/Dockerfile` (python:3.12-slim, requirements.txt).
2. `src/nvda/client.py` per Interfaces (httpx; base_url without `/v1`; Bearer header on every request; JSON content type on POST; no token in exceptions/logs).
3. Tests: client against the mock via `fastapi.testclient.TestClient`-backed httpx transport (or httpx.MockTransport): auth failure → AuthError; 201 then identical retry → 200 same receipt; conflicting → ConflictError; 422 on bad payload; 429 Retry-After honoured; 503 retried then success; deadline respected (no retry after deadline); mock phase transitions WAITING→OPEN→CLOSED→FINISHED; malformed scenario delivers a bad bar; repair replaces it next event.
**Acceptance (Opus re-runs):**
- `python -m pytest -q tests/test_client.py tests/test_mock_server.py` → all passed
- `python -m ruff check mock_server src/nvda/client.py tests/test_client.py tests/test_mock_server.py` → clean
- Manual: start mock on :9101, `curl -H "Authorization: Bearer dev-token" localhost:9101/v1/session` → WAITING JSON; `curl -X POST localhost:9101/mock/advance` then session → OPEN with event_id evt-0001; stop it.
**Leave running:** nothing
**Verification log:** —

### T4: Metrics, Docker, Compose, monitoring stack, CI/CD · Status: ⬜ · Rubric: O1, N1 · Depends on: T0
**Owns:** `src/nvda/metrics.py`, `tests/test_metrics.py`, `Dockerfile`, `.dockerignore`, `compose.yaml`, `Makefile`, `monitoring/` (prometheus.yml, alert_rules.yml, alertmanager/, grafana/provisioning/..., grafana/dashboards/nvda.json, mlflow.Dockerfile), `.github/workflows/ci.yml`, `src/nvda/api_stub.py` (temporary, see step 3)
**Context:** Spec "Student-hosted endpoints", metric names, "Deployment and configuration", "Required runtime configuration" and the GitHub Actions row ("Automated tests and image build on push; publish a versioned image to GHCR or Docker Hub on successful main/release build. No registry secrets in source"). GHCR image name: `ghcr.io/${{ github.repository_owner }}/nvda-23i-3017` (lowercase), published with `GITHUB_TOKEN` (`permissions: packages: write`), tags `sha-<short>`, `1.0.<run_number>`, `latest` on main. Alertmanager must send to Slack using `SLACK_WEBHOOK_URL` from `.env` WITHOUT the URL ever appearing in committed files: use `slack_api_url_file` with a file written at container start by an entrypoint (`sh -c 'printf %s "$SLACK_WEBHOOK_URL" > /tmp/slack_url && exec /bin/alertmanager --config.file=...'`). If the URL is empty the stack must still start.
**Steps:**
1. `metrics.py` per Interfaces + test that `render()` contains every required metric name before any event.
2. `Dockerfile` (python:3.12-slim, `apt-get install make`, non-root user, pip install requirements.txt + pytest/ruff from requirements-dev.txt so `make test` works inside the deployment, copy `src/ tests/ mock_server/ scripts/ Makefile pyproject.toml data/nvda.csv` (CSV is the packaged dev dataset; also mounted read-only at /data in compose), `ENV PYTHONPATH=/app/src`, healthcheck on /health, `CMD ["python","-m","uvicorn","nvda.api:app","--host","0.0.0.0","--port","8000"]`).
3. Until T5 delivers `nvda.api`, create `src/nvda/api_stub.py` exposing `/health` + `/metrics` only, and verify the stack with `NVDA_APP_MODULE` override; final CMD targets `nvda.api:app` (T5 will create it).
4. `compose.yaml` (project `nvda`): `app` (build ., ports 8000:8000, env_file `.env` (required: false) + defaults, volumes: named `evidence:/evidence`, `models:/models`, `./data:/data:ro`; depends_on mlflow), `mlflow` (build monitoring/mlflow.Dockerfile: python:3.12-slim + mlflow==3.18.0; `mlflow server --backend-store-uri sqlite:////mlflow/mlflow.db --artifacts-destination /mlflow/artifacts --host 0.0.0.0 --port 5000 --allowed-hosts '*'` (check `mlflow server --help` for the 3.18 flag name for host checks); volume `mlflow:/mlflow`; port 5000), `prometheus` (prom/prometheus, scrape app:8000 every 5s, rules file, alertmanager target; volume), `alertmanager` (prom/alertmanager, slack receiver via file, port 9093), `grafana` (grafana/grafana, anonymous viewer, provisioned Prometheus datasource + dashboard; port 3000; volume), `mock` (build mock_server, port 9000, `profiles: ["mock"]` so it never starts unless asked). All config via env; no secrets in compose.
5. `alert_rules.yml`: NvdaDataValidationFailures (increase(nvda_data_validation_failures_total[10m]) > 0), NvdaDriftDetected (nvda_drift_detected == 1), NvdaSubmissionFailures, NvdaAgentDown (up{job="nvda-app"} == 0 for 1m), NvdaRetrainRejected. Labels severity; annotations summary/description.
6. Grafana dashboard JSON "NVDA Market Intelligence": panels for predictions by status, validation failures, drift gauge + drift statistics, retrains by outcome + blocked, latency p50/p95 (histogram_quantile), submission failures, model version (nvda_model_info), events processed, agent up, evidence delivery failures.
7. `Makefile`: `test` (python -m pytest -q), `lint`, `train` (python -m nvda.train --data $${DATASET_PATH:-data/nvda.csv} --models $${MODEL_DIR:-models} --evidence $${EVIDENCE_PATH:-evidence}), `up`, `down`, `replay-demo` (compose with mock profile).
8. `.github/workflows/ci.yml`: on push (all branches) + PR + tags `v*`: job `test` (py3.12, pip cache, `pip install -r requirements-dev.txt`, `ruff check .`, `pytest -q`), job `build` (needs test; docker/setup-buildx, build image; on main or tag: login to ghcr with GITHUB_TOKEN and push with docker/metadata-action tags). Validate YAML with PyYAML locally.
**Acceptance (Opus re-runs):**
- `python -m pytest -q tests/test_metrics.py` → passed; ruff clean on owned python files
- `docker compose config -q` → no error (with no .env present)
- `docker compose up -d --build mlflow prometheus alertmanager grafana` → all running; `curl localhost:9090/-/ready`, `curl localhost:9093/-/ready`, `curl localhost:3000/api/health`, `curl localhost:5000/health` → OK; Grafana dashboard provisioned (`curl -s localhost:3000/api/search?query=NVDA` non-empty); Prometheus rules loaded (`curl -s localhost:9090/api/v1/rules` contains NvdaDriftDetected). Then `docker compose down` (keep volumes).
- CI YAML parses; contains test + build + GHCR push gated on main.
**Leave running:** nothing (down without -v)
**Verification log:** —

### T5: Agent, persistent store, REST API service · Status: ⬜ (Wave 2)
### T6: Drift detection · Status: ⬜ (Wave 2)
### T7: MLflow/DVC lineage runs + manifest evidence · Status: ⬜ (Wave 2)
### T8: End-to-end replay demo vs mock + Slack alert evidence · Status: ⬜ (Wave 3)
### T9: Kubernetes bonus · Status: ⬜ (Wave 3, only if time)
### T10: Docs (README, DECISIONS, submission.json, challenge.md skeleton) · Status: ⬜ (Wave 3)

## Plan changes
- 10:40 Initial plan committed (Wave 0). CSV is multi-ticker → filter NVDA in `load_bars_csv`. No LLM in the agent (rule-based policy with real tool calls), per spec allowance. Never abstain for drift alone (abstention = Brier 1); baseline-probability fallback when no model is loadable.
