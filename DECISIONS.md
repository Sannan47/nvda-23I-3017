# DECISIONS

Format per decision: alternatives, choice, rationale, risk. Numbers come from `evidence/*.json` and `src/nvda/policy.py` / `src/nvda/drift.py`.

## 1. Data
**Dataset filter.** The supplied CSV holds all S&P 500 tickers with a `Name` column. Alternatives: pre-split offline file, or filter at load. Choice: `load_bars_csv` keeps `Name == "NVDA"` when the column exists and the six required columns otherwise (1,259 rows, 2013-02-08..2018-02-07). Risk: a different file layout in replay; the API returns the six fields only, which also works.

**Validation rules** (`nvda.data.validate_bars`, spec table): ISO date; finite positive open/high/low/close; high >= max(open, close, low); low <= min(open, close, high); volume a non-negative integer (integer-valued floats accepted, 1.5 and bool rejected); missing/null fields invalid. Out-of-order rows are sorted, not rejected. *Duplicates:* identical duplicates collapse; conflicting duplicates drop all rows of that date (we cannot tell which is right). *Snapshot authority:* the API snapshot is authoritative for every date it covers (`merge_history`), older stored dates outside its range are kept, so a repaired bar replaces a malformed one on the next event. *Raw snapshots* are written once and never overwritten, so a later repair cannot erase the original evidence. Malformed data counts as a data-quality issue (`nvda_data_validation_failures_total`), not drift; `check_drift` only receives validated rows. If the as_of bar itself is invalid the agent submits ABSTAINED `INVALID_DATA`.

**Versioning.** Alternatives: git-tracked CSVs, DVC with a remote. Choice: DVC with a local remote packaged in the repo (`dvc-storage/`) so snapshots are retrievable without credentials. v1 982 rows (md5 fff034de...), v2 1259 rows (md5 42b76342...), both in `evidence/data_versions.json`. Risk: the remote is only as available as the repository.

## 2. Labels and features
Label y_t = 1 if close_{t+1} > close_t, ties = 0; the last visible row has no label. `trained_through` is the last date whose label was used and never exceeds the data. Features are trailing-window only (log returns 1/2/5/10, volatility 5/20, high-low range, close vs SMA5/SMA20, volume log-ratio vs 20-day mean, open gap); no day-of-week, no centred windows. Tests check that features at t are unchanged when future rows are removed (`tests/test_features.py`). Risk: price/volume only features carry little signal (see section 3).

## 3. Model selection
Protocol: expanding-window walk-forward, 5 folds x 60 test rows (300 out-of-sample rows), strictly chronological. Metric: Brier against the instructor's baseline (UP fraction of the last 60 labels, clipped [0.05, 0.95]) because daily direction is near a coin flip and replay skill is scored as Brier relative to that baseline.

| Candidate | Brier | Skill vs rolling baseline (0.2514) | ROC-AUC |
|---|---|---|---|
| baseline (rolling UP rate) | 0.2471 | 0.0174 | 0.495 |
| logistic C=0.05, shrink 1.0 | 0.2462 | 0.0208 | 0.530 |
| **logistic C=0.05, shrink 0.5 (chosen)** | **0.2455** | 0.0236 | 0.511 |
| logistic C=0.1, shrink 0.5 | 0.2455 | 0.0235 | 0.514 |
| logistic C=0.05, shrink 0.3 | 0.2458 | 0.0222 | 0.500 |
| HistGB, shrink 0.3 | 0.2469 | 0.0180 | 0.487 |
| HistGB, shrink 0.5 | 0.2471 | 0.0172 | 0.486 |

(`evidence/model_selection.json`.) Shrinkage toward the baseline probability reduces variance: strong regularisation plus 50% shrinkage minimised Brier. Alternatives rejected: gradient boosting (not better than the baseline, higher variance), unshrunk logistic (slightly worse Brier). Accuracy and AUC are reported (accuracy 0.563, balanced accuracy 0.498) but not optimised. Risk: the edge (about 0.006 Brier) is small relative to sampling noise; the chosen model could do no better than the baseline in replay.

**Probability clipping** `PROB_CLIP = (0.02, 0.98)`: a single confidently wrong prediction costs up to Brier 1; clipping bounds tail loss.

**Baseline fallback vs abstention.** With no loadable model the agent predicts with the baseline probability (`model_version: baseline`) instead of abstaining, because on clean scored events a missing/abstained forecast scores Brier 1 while the baseline scores about 0.25. Abstain only for `INVALID_DATA` (latest bar unusable) or `INSUFFICIENT_DATA` (< 60 valid rows). Drift alone never causes abstention (`drift_detected: true`, reason `OK`).

## 4. Quality gate (`policy.py`, all must pass)
| Constant | Value | Justification |
|---|---|---|
| `GATE_HOLDOUT_ROWS` | 60 | most recent labeled rows, strictly after the gate-training rows; same length as the baseline window |
| `GATE_MAX_BRIER_VS_BASELINE` | 0.010 | candidate Brier <= baseline + 0.010; allows noise on 60 rows but rejects clearly worse models |
| `GATE_MAX_BRIER_VS_INCUMBENT` | 0.005 | candidate vs incumbent rescored on the same holdout; prevents a regression after drift |
| `GATE_MIN_PROB_STD` | 0.002 | rejects degenerate constant outputs |
| `GATE_MAX_ABS_CALIBRATION_GAP` | 0.15 | abs(mean p - mean y) on the holdout |

Initial model: holdout Brier 0.2428 vs baseline 0.2498, prob std 0.0254, calibration gap 0.0083, gate passed (`evidence/model_manifest.json`). A rejected candidate leaves the incumbent serving; rollback restores the previous promoted version; corrupted model files (sha256 mismatch) fall back to the previous version, then to the baseline rule. Risk: with 60 holdout rows the gate is noisy; thresholds are deliberately loose on the baseline side and tight on regressions.

## 5. Retraining triggers
- A new drift alert triggers RETRAIN_REQUESTED; a persisting alert re-triggers only after `RETRAIN_COOLDOWN_EVENTS = 5` events (avoid retraining on every event).
- `MIN_TRAIN_LABELED_ROWS = 250` (about one trading year) to fit anything; `MIN_NEW_LABELS_FOR_RETRAIN = 20` new labels after the incumbent's cutoff, otherwise the attempt is BLOCKED (no fit), recorded (`nvda_retrain_blocked_total`), and retried automatically at every later event until it runs.
- Retraining runs in its own thread, at most one at a time, on history up to as_of; polling never waits for training. On promotion the agent hot-swaps the model and reports the loaded version and sha256.
Risk: after a sudden shift, fewer than 20 post-shift labels exist so retraining may be blocked for several events; the incumbent keeps serving meanwhile.

## 6. Drift detection
Data drift: reference = last 250 valid rows of the serving model's training window; current = last 20 valid rows. Performance drift on matured predictions (>= 15 needed, window 30). Thresholds frozen in `DRIFT_POLICY` and calibrated by `scripts/calibrate_drift.py` on 198 rolling NVDA windows (`evidence/drift_calibration.json`):

| Statistic | Threshold | False alarms (unshifted) | Detection |
|---|---|---|---|
| PSI of returns (10 bins) | 3.2 | 1.0% | 22.7% (vol x2.5), 9.6% (+1%/day) |
| volatility ratio | > 1.95 or < 1/1.95 | 5.6% | 68.7% (vol x2.5) |
| volume shift (ref std units) | 1.8 | 1.5% | 95.5% (volume x3) |
| mean-return t-stat | 2.5 | 4.0% | 60.6% (+1%/day) |
| **any data statistic** | | **9.1%** | **96.0% volume x3, 79.3% vol x2.5, 63.6% +1%/day** |
| Brier excess vs baseline | 0.05 | n/a | needs matured predictions |
| calibration gap | 0.25 | n/a | needs matured predictions |

Trade-off: a 20-row window gives power limited by sampling noise. Looser thresholds were evaluated (14% false alarms) and still did not reach 90% detection on all shifts, so we kept 9.1% false alarms. A false alarm only triggers a gated retrain (the gate protects the serving model), while a missed shift costs Brier, so a modest false-alarm rate is acceptable. Persisting shifts are re-checked on every event, so cumulative detection rises over later events. Risk: a slow +1%/day mean shift is detected only about 64% of the time in the first window.

## 7. Idempotency, receipts, restart
The prediction payload is persisted before the first send and never regenerated; retries resend the identical payload (201 first, 200 same receipt on retry). Transient errors (429/5xx/network) are retried with backoff honouring Retry-After and the event deadline; 409/422/401/403 are never blindly retried. An accepted event is never re-decided, including after restart (state in `state/state.json`). A CLOSED event with a pending payload gets one identical retry to recover the receipt. Alternative (re-derive the prediction on retry) rejected: it could produce a conflicting payload (409). Risk: state corruption; JSON state is written atomically (temp file + `os.replace`).

## 8. Evidence outbox
Each DRIFT_CHECK, VALIDATE failure, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, ABSTAIN and ERROR becomes an agent-event with a deterministic `evidence_id` (e.g. `evt-0007-drift-01`), persisted before sending, delivered by a separate thread so evidence never delays a prediction, with retries until the evidence deadline (or FINISHED + 15 min if absent). Details are truncated below 60 KiB (limit 64 KiB). Offline mode enqueues nothing.

## 9. Rule-based agent, not an LLM
The spec allows a deterministic agent. A rule-based state machine with real tool calls (fetch, validate, drift, predict, submit, train) is reproducible, testable and has no runtime dependency or latency risk during replay. Alternative: LLM tool-calling; rejected for non-determinism and external dependency during graded replay.

## 10. Infrastructure choices
- **MLflow:** version 3.18 refuses the plain file store, so the default tracking URI is `sqlite:///mlflow.db`; compose runs an MLflow server (`sqlite:////mlflow/mlflow.db`, artifacts under `/mlflow/artifacts`, volume `mlflow`).
- **DVC:** local remote packaged in the repository.
- **Secrets:** `.env` is git-ignored, `.env.example` has empty secrets; the Slack URL is written to `/tmp/slack_url` by the Alertmanager entrypoint at container start and read via `api_url_file`; tokens are never logged (client has no token in exceptions) and tests assert that evidence contains no token. The roll number comes from `ROLL_NO`.
- **Container pins:** `fastapi==0.116.1` and `uvicorn[standard]==0.35.0` avoid the FastAPI/OpenTelemetry 500 regression on newer versions.
- **Frozen policy:** decision thresholds are in source, not env, so runtime settings cannot change them during replay.

## 11. Risks
| Risk | Mitigation |
|---|---|
| Model no better than baseline | gate + baseline fallback + clipping; skill measured against the instructor's baseline rule |
| Malformed or repaired bars | validation, ABSTAINED INVALID_DATA, snapshot authority with immutable raw snapshots |
| Drift false alarms / misses | calibrated thresholds (section 6); gate protects serving model |
| API outage, 429, 5xx | bounded retries honouring Retry-After and the deadline; polling continues |
| Credentials wrong | AuthError logs ERROR event, backs off 30 s, process stays alive |
| Crash during an event | payload persisted first; restart resumes with identical payload |
| Slack webhook absent | stack starts with an empty URL; delivery needs the real URL at runtime |
| Duplicate / stale events | event id and as_of verified against session; mismatch discards and re-polls |

## 12. Debugging log
- Dev CSV is multi-ticker: added the `Name == NVDA` filter (PLAN 10:40).
- MLflow 3.18 refused the plain file store: default moved to sqlite (PLAN 10:51).
- Drift thresholds: PSI is biased high with 20 points in 10 bins, so its threshold sits at the unshifted 99th percentile (3.2) (PLAN 10:47).
- A serving model with `trained_through > as_of` falls back to baseline; this only happens in mock demos where the dev CSV extends past the replay as_of (PLAN 10:58).
- Full suite reached 121 passing tests and an independent 5-event replay against the mock gave 4 PREDICTED and 1 ABSTAINED INVALID_DATA with all receipts 201 (PLAN 10:58).
- **CRLF would corrupt DVC cache objects (found during T1 verification):** git on Windows warned it would rewrite LF→CRLF in `dvc-storage/files/md5/*`; DVC objects are addressed by md5, so a Windows checkout would break `dvc pull`. Fix: `.gitattributes` marks `dvc-storage/**` and `data/*.csv` binary and forces LF for container scripts/YAML; verified with `git show HEAD:<object> | md5sum` == object name (commit 5a3e5d8).
- **Client error model mismatch (T3 → T5):** the planned interface returned `(status, body, error)` tuples, but the client raises typed exceptions (`AuthError`, `ContractError`, `ConflictError`, `TransientError`) carrying `.status/.body/.message`. Kept the exception model (clearer retry semantics) and told the agent implementer to log each failed attempt from the exception fields; covered by tests in `tests/test_agent.py` (409/422/401 not retried blindly).
