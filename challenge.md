# Individualized engineering exercise (roll 23I-3017)

**Status:** the instructor announced during the lab that no individualized exercise would be issued. In its place,
this file records a self-directed diagnosis-and-verification exercise carried out on this repository during the
lab. It is the most significant defect found and fixed against our own work.

## Problem observed

In the first end-to-end Compose replay against the local mock (`compose.demo.yaml`, 30 auto-released events),
`evidence/demo_run1/predictions.jsonl` contained only **26 submissions for 30 events**. Events `evt-0001`..`evt-0004`
have no record at all. Against the real instructor server these would have been recorded as **MISSED** (Brier loss 1
each, plus lost coverage marks).

## Diagnosis

1. `/agent/status` polled every 20 s during the run showed `state: TRAINING_INITIAL` for ~40 s after start, and the
   first status with an event was already `evt-0007` (see the PLAN.md 11:58 entry).
2. `src/nvda/agent.py` `_main()` called `startup()` **before** entering the polling loop. `startup()` trained the
   first model inline whenever the model volume was empty (`_run_training_cycle(...)`), and that includes MLflow logging
   to the server.
3. The mock released an event every 8 s with a 60 s window. Every event that opened and closed while `startup()` was
   blocked was never seen by the poller.
4. Why the unit tests did not catch it: the test fixtures construct `Agent(..., sync_retrain=True)` and call
   `startup()` before the first `tick()`, so they never model "an event opens while training is still running".

## Hypotheses considered

| Hypothesis | Check | Result |
|---|---|---|
| Mock skipped event numbers | `evidence/demo_run1/mock_server_submissions.json` and mock state `events_released: 30` | rejected, all 30 were released |
| Submissions failed (4xx/5xx) | `http_status` of every `predictions.jsonl` line | rejected, all 26 are 201, no failed attempts |
| Poller blocked during initial training | code path `_main → startup → _run_training_cycle`; status timeline | **confirmed** |

## Fix

In replay mode the first model is now trained in a background thread (`_initial_worker`). Polling starts
immediately. Until a model is promoted, events are served by the documented baseline fallback (`model_version:
baseline`, sha256 of `MODEL_DIR/baseline.json`, reason_code `OK`); the spec forbids abstaining for ordinary
uncertainty. A drift-triggered retrain requested meanwhile is deferred, because only one training job runs at a time.
Commit `0d44b52`.

## Verification

- **Regression test:** `tests/test_agent.py::test_initial_training_does_not_block_polling_in_replay`.
  - A trainer that blocks on an event is used, so `startup()` returns while training is still running.
  - `evt-0001` is then accepted with `model_version == "baseline"`.
  - After training is released, `evt-0002` is served by `nvda-v1`.
  - `python -m pytest -q tests/test_agent.py` → 26 passed. The full suite passes in CI.
- **Live re-run** (`evidence/demo_run2/`, same scenario):
  - **30/30** events accepted (HTTP 201).
  - 4 events were served by `baseline` while `nvda-v1` trained.
  - The malformed `evt-0003` produced `ABSTAINED INVALID_DATA`.
  - Drift at `evt-0011` → `PROMOTE nvda-v2`.
  - 69 central evidence receipts.

## Evidence

- Before: `evidence/demo_run1/predictions.jsonl` (26 lines), `evidence/demo_run1/agent_events.jsonl`
- After: `evidence/demo_run2/predictions.jsonl` (30 lines, 4 × `baseline`, 1 × `INVALID_DATA`)
- Code: `src/nvda/agent.py` (`startup`, `_initial_worker`); test in `tests/test_agent.py`
- Trace: PLAN.md "Plan changes" 11:58 and 11:57 (run 2); `prompts.jsonl` P013

## Outcome

The defect would have cost every event released during a cold start of the deployment. It is fixed, covered by a
regression test, and verified end to end. Lesson: synchronous test doubles hid a concurrency/timing failure that only
a live, clock-driven run exposed. The Compose demo is now part of our verification before freeze.
