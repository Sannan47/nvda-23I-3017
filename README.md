# NVDA Market Intelligence (roll 23I-3017)

A self-operating service for NVDA daily-direction forecasting. For every released trading session it fetches the visible bars, validates them, checks drift, predicts P(next close > close), submits an idempotent receipt-backed decision to the instructor API, retrains on actionable drift behind a quality gate (with fallback), and exposes health, metrics and agent status. Everything starts with `docker compose up --build -d`.

Related documents: `PLAN.md` (initial plan and its evolution), `DECISIONS.md` (alternatives, risks, policy rationale), `challenge.md`, `prompts.jsonl`, `submission.json`.

## Architecture

```
            +------------- app container (FastAPI :8000 + agent threads) -------------+
 instructor | client.py -> agent.py (state machine + tools) -> store.py (JSONL+state)  |
 API / mock | FETCH > VALIDATE(data.py) > DRIFT_CHECK(drift.py) > PREDICT(model)       |
 (:9000)    | > SUBMIT(client) > [RETRAIN_REQUESTED > TRAIN(train.py) > QUALITY_CHECK  |
            |   > PROMOTE/REJECT(registry.py)]   (retraining: own thread)              |
            | evidence-outbox thread -> POST /v1/agent-events                          |
            | api.py: /health /ready /prediction/latest /metrics /agent/status         |
            +-----+--------------------------+-------------------------+---------------+
                  | runs/artifacts           | scrape /metrics (5 s)   | named volumes
                  v                          v                         v
             mlflow :5000      prometheus :9090 -> alertmanager :9093 -> Slack   /evidence, /models
                                   +--> grafana :3000 (provisioned dashboard)
```

Compose services (`compose.yaml`, project `nvda`): `app`, `mlflow`, `prometheus`, `alertmanager`, `grafana`, and `mock` (profile `mock`, only started on request). Named volumes: `evidence`, `models`, `mlflow`, `prometheus`, `alertmanager`, `grafana`. `docker compose down` (without `-v`) keeps them.

## Quick start

```
cp .env.example .env        # fill in values; .env is git-ignored
docker compose up --build -d
docker compose ps
```

Offline vs replay is a configuration-only switch (`DATA_MODE` in `.env`):

| Mode | Behaviour |
|---|---|
| `offline` (default) | Never contacts the instructor API and needs no credentials. Trains/loads the model from `DATASET_PATH`, writes one local decision for the latest CSV bar to `offline_predictions.jsonl`, serves all endpoints, state `OFFLINE_IDLE`. |
| `replay` | Requires `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` (missing values give a clear `ConfigError`, see `src/nvda/config.py`). The listener starts automatically and polls `GET /v1/session` every `poll_seconds` from the server (fallback `POLL_SECONDS`). |

Variables (see `.env.example`): `ROLL_NO`, `DATA_MODE`, `DATASET_PATH`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `POLL_SECONDS`, `BARS_LIMIT`, `EVIDENCE_PATH`, `MODEL_DIR`, `MLFLOW_TRACKING_URI`, `HTTP_TIMEOUT_SECONDS`, `LOG_LEVEL`, `SLACK_WEBHOOK_URL`. Drift and quality-gate thresholds are frozen in source (`src/nvda/policy.py`, `src/nvda/drift.py`) and deliberately not configurable.

## Endpoints (port 8000)

| Endpoint | Response |
|---|---|
| `GET /health` | `{status:"ok", roll_no}` |
| `GET /ready` | 200 `{ready, model_version}` when a model (or the baseline fallback) is serving, else 503 |
| `GET /prediction/latest` | last attempted prediction envelope, 404 before the first attempt |
| `GET /metrics` | Prometheus text |
| `GET /agent/status` | `{roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id}` |

Metrics: `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`, plus `nvda_model_info{version,sha256}`, `nvda_drift_statistic{name}`, `nvda_events_processed_total{outcome}`, `nvda_agent_up`, `nvda_last_event_timestamp_seconds`, `nvda_retrain_blocked_total`, `nvda_evidence_delivery_failures_total` (`src/nvda/metrics.py`, `tests/test_metrics.py`).

## Test and train

```
make test        # python -m pytest -q
make lint        # python -m ruff check .
make train       # python -m nvda.train --data $DATASET_PATH --models $MODEL_DIR --evidence $EVIDENCE_PATH
```
Inside the running deployment: `docker compose exec app make test` and `docker compose exec app make train` (the image includes pytest, ruff, make, tests and the packaged development CSV `data/nvda.csv`). `make train` retrains from the CSV and writes `model_manifest.json` into `EVIDENCE_PATH`.

## Replay demo with the mock instructor API

`mock_server/` is a stand-in used only for tests and demos (never against the real server).
```
make replay-demo      # docker compose --profile mock up --build -d
```
The scripted end-to-end demo used for the committed evidence is the `compose.demo.yaml` overlay (app in replay mode against `http://mock:9000` with `dev-token` / `mock-01`, trained on history through 2017-06-30; the mock shows warm-up history through 2017-08-31 and auto-releases 30 events, with a malformed bar at event 3 and a return x3 / volume x4 shift from event 6):
```
docker compose -p nvdademo -f compose.yaml -f compose.demo.yaml --profile mock up -d --build
curl localhost:8000/agent/status        # ... until state FINISHED (~5 min)
```
Results (`evidence/demo_run2/`): 30/30 events accepted (HTTP 201 receipts); 4 events served by the baseline fallback while the first model trained in the background; evt-0003 malformed latest bar → `VALIDATE FAILED` + `ABSTAINED INVALID_DATA`; drift at evt-0011 → `RETRAIN_REQUESTED` → `TRAIN` → `QUALITY_CHECK PASSED` → `PROMOTE nvda-v2` (serving the later events); persisting drift → `BLOCKED` (<20 new labels) with automatic re-requests; 69 central evidence receipts; MLflow runs `train-initial` and `train-drift` (`mlflow_runs.json`); Alertmanager → Slack notifications 2, failed 0 (`alertmanager_slack_metrics.txt`). `evidence/demo_run1/` is the earlier run that exposed a bug (events missed while the first model trained), fixed in commit 0d44b52. The candidate-rejection path is demonstrated by tests (`tests/test_agent.py::test_failing_gate_rejects_and_keeps_incumbent`, gate tests in `tests/test_model.py`).

The mock exposes `POST /mock/advance` (release next bar), `POST /mock/scenario` (malformed bars, drift shifts, 503/429 injection), `GET /mock/submissions`, `/mock/evidence`, `/mock/state`.

## Evidence layout (`EVIDENCE_PATH`, volume `evidence`)

| Path | Content |
|---|---|
| `predictions.jsonl` | one record per submission attempt (payload, HTTP status, receipt) |
| `agent_events.jsonl` | every decision/action event (FETCH, VALIDATE, DRIFT_CHECK, ...) |
| `agent_receipts.jsonl` | delivery results for central evidence events |
| `offline_predictions.jsonl` | offline-mode decision |
| `snapshots/<session>/<event>.json` | immutable raw API response bodies |
| `state/` | `state.json` (events, outbox, drift/retrain state), `history.csv` (valid bars) |

Committed evidence in the repository `evidence/`: `data_versions.json`, `dvc/nvda.csv.v1.dvc`, `model_manifest.json`, `model_selection.json`, `drift_calibration.json`.

## Agent states and actions

States (`/agent/status.state`): STARTING, TRAINING_INITIAL, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, OFFLINE_IDLE, ERROR (definitions in the `src/nvda/agent.py` docstring). `last_action` is `<ACTION>:<OUTCOME>` with ACTION in FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR. The agent is rule-based (no LLM); decisions and tool calls are traced in `agent_events.jsonl`.

## Data versioning (DVC)

Two snapshots are recorded in `evidence/data_versions.json`:

| Version | Rows | Range | DVC md5 |
|---|---|---|---|
| v1-initial (`evidence/dvc/nvda.csv.v1.dvc`) | 982 | 2013-02-08 .. 2016-12-30 | fff034de8dd6e988811681b7c199d596 |
| v2-full (`data/nvda.csv.dvc`) | 1259 | 2013-02-08 .. 2018-02-07 | 42b763422347afac23e5491c4f9b03a7 |

The local DVC remote `localstore` is the repository directory `dvc-storage/`. Restore the current snapshot with `python -m dvc pull` (or, without the DVC CLI, `python scripts/materialize_data.py`, which copies the md5-addressed object from `dvc-storage/` and verifies the md5; the Dockerfiles and CI use this). Restore v1 with `python scripts/materialize_data.py --dvc-file evidence/dvc/nvda.csv.v1.dvc` → `evidence/dvc/nvda.csv` (982 rows through 2016-12-30, md5 fff034de…; verified).

## Model lifecycle

`nvda.registry.ModelRegistry` keeps versions `nvda-vN` under `MODEL_DIR` with `model.joblib`, `metadata.json` (sha256, trained_through, data_sha256, metrics, MLflow run id) and `registry.json` (atomic writes). Loading verifies the sha256; on mismatch it falls back to the previous promoted version; if none is loadable the agent predicts with the baseline probability (`model_version: baseline`) rather than abstaining. Promotion is gated by `quality_gate` (thresholds in `policy.py`, see DECISIONS.md); a rejected candidate leaves the incumbent serving. Each training run is logged in MLflow experiment `nvda-direction` (metrics, tags `data_version`, `data_sha256`, `trained_through`, `trigger`, `gate_passed`, `outcome`, artifacts model/metadata/gate). Compose uses the MLflow server at `http://mlflow:5000`; without `MLFLOW_TRACKING_URI` the default is `sqlite:///mlflow.db`.

Current default model (`evidence/model_manifest.json`): `nvda-v1`, logistic regression C=0.05 with 50% shrinkage toward the 60-label baseline, trained through 2018-02-07, MLflow run `bfd9ec8568d8496db3ed6239fd20814e`, sha256 `8ab62544...926c`. Walk-forward (5 folds x 60 rows): Brier 0.2455 vs rolling baseline 0.2514, accuracy 0.563, balanced accuracy 0.498, ROC-AUC 0.511.

## Monitoring and alerts

Prometheus (`monitoring/prometheus.yml`) scrapes `app:8000/metrics` every 5 s. Rules in `monitoring/alert_rules.yml`: NvdaDataValidationFailures, NvdaDriftDetected, NvdaSubmissionFailures, NvdaAgentDown, NvdaRetrainRejected. Alertmanager routes to Slack; the webhook URL comes from `SLACK_WEBHOOK_URL` in `.env`, is written to `/tmp/slack_url` by the container entrypoint and read via `api_url_file`, so it never appears in committed files. Grafana (http://localhost:3000, anonymous viewer) provisions the "NVDA Market Intelligence" dashboard. Ports: Prometheus 9090, Alertmanager 9093, Grafana 3000, MLflow 5000. Verified: dashboard provisioned (`/api/search?query=NVDA`), 5 rules loaded, and real Slack delivery during the demo (`evidence/demo_run2/alertmanager_slack_metrics.txt`: notifications_total 2, failed 0).

## CI/CD

`.github/workflows/ci.yml`: on push, PR and `v*` tags runs `ruff check .` and `pytest -q` (job `test`); job `build` builds the image and, on `main` or `v*` tags, pushes it to GHCR with `GITHUB_TOKEN` as `ghcr.io/sannan47/nvda-23i-3017` tagged `sha-<short>`, `1.0.<run_number>`, `latest`. No registry secrets are stored in the repository. The first run on `main` (commit 03671d2) passed test + build + push; the image pulls anonymously (public package).

## Limitations

- Next-day direction is close to a coin flip: walk-forward ROC-AUC is about 0.51 and accuracy 0.563 is no better than the always-UP rate; the measurable edge is a small Brier improvement (0.2455 vs 0.2514 rolling baseline, about 2.4% skill) on 300 out-of-sample rows. Predictions carry uncertainty and are not investment advice; there is no guarantee of returns.
- Drift detection uses a 20-row window: 9.1% false alarms on unshifted NVDA history and 64-96% first-window detection depending on the shift type (volume x3 96%, volatility x2.5 79%, +1%/day drift 64%). Persisting shifts are re-checked on every event.
- Retraining needs at least 250 labeled rows and 20 new labels since the incumbent's cutoff; otherwise it is recorded as blocked and retried automatically.
- The development dataset ends 2018-02-07; replay data availability and shifts are controlled by the instructor.
- The graded deployment is Docker Compose. The replay agent is a singleton (one decision per event), so it must not be scaled horizontally in replay mode.

## Connection setup page (instructor)

Open the app root, for example **http://20.235.109.170:8000/**. A small form asks for the **server link** (MARKET_API_URL; it may carry `?token=...&session_id=...`), the **token** and the **session ID**. If the session ID is left empty, the server's current session is used.

On **Connect** the app does the following:
1. It strips any `/v1...` path from the link.
2. It verifies the link with an authenticated `GET /v1/session`. A wrong URL or token, or a session mismatch, is rejected and nothing is saved.
3. It saves the connection to `<EVIDENCE_PATH>/state/connection.json` (mode 600, private volume).
4. It switches the running agent to replay mode immediately. No `.env` edit and no restart are needed.

The saved connection is applied again on every restart. Complete replay credentials in `.env` still take precedence. Once replay is active, changing the connection requires the token currently in use. The token is never returned by any endpoint (`GET /connection` shows only url/session/`token_set`). Only connection settings can be changed; drift and gate criteria stay frozen in source. Code: `src/nvda/connection.py`, `src/nvda/api.py` (`/`, `/connection`, `/connect`); tests: `tests/test_connect.py`.

## Cloud deployment (Azure, kept running for at least one week)

The same Compose stack runs on an Azure for Students VM (`nvda-vm`, Standard_B2s_v2, Ubuntu 24.04, Central India), using the CI-published image via `compose.deploy.yaml` (`ghcr.io/sannan47/nvda-23i-3017:latest`). All containers use `restart: unless-stopped` and Docker is enabled at boot, so the stack survives VM restarts. Data and model state live in named volumes on the VM.

| Service | URL |
|---|---|
| App (health / ready / status / latest / metrics) | http://20.235.109.170:8000/health, `/ready`, `/agent/status`, `/prediction/latest`, `/metrics` |
| Grafana (anonymous viewer) | http://20.235.109.170:3000 |
| MLflow | http://20.235.109.170:5000 |
| Prometheus | http://20.235.109.170:9090 |
| Alertmanager | http://20.235.109.170:9093 |

Deploy/update on the VM: `git pull && docker compose -f compose.yaml -f compose.deploy.yaml pull app && docker compose -f compose.yaml -f compose.deploy.yaml up -d --no-build`. The private `.env` (Slack webhook; replay credentials when issued) is copied over SSH and never committed. Switching to replay is configuration only: set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` in the VM's `.env` and re-run `up -d`.
