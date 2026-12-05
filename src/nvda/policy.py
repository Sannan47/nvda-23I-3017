"""FROZEN decision policy: data sufficiency, model-quality gate and retraining rules.

These constants are part of the submitted implementation and must not be changed after the
source freeze. They are intentionally not configurable through environment variables.
Rationale for every value is in DECISIONS.md.
Drift-detection thresholds live next to their statistics in drift.py (DRIFT_POLICY).
"""
from __future__ import annotations

SYMBOL = "NVDA"
SCHEMA_VERSION = "1.0"

# --- data sufficiency -------------------------------------------------------------------------
MIN_HISTORY_ROWS = 60          # valid bars needed to build features (longest window 20) and predict
MIN_TRAIN_LABELED_ROWS = 250   # ~1 trading year of labeled rows required to fit any model
MIN_NEW_LABELS_FOR_RETRAIN = 20  # retraining needs >= 20 new valid labels after the incumbent's cutoff;
                                 # otherwise the attempt is recorded as BLOCKED and retried automatically

# --- probability safety -----------------------------------------------------------------------
PROB_CLIP = (0.02, 0.98)       # never emit overconfident 0/1 probabilities (Brier tail protection)
BASELINE_WINDOW = 60           # instructor baseline: UP fraction over up to 60 latest labeled transitions
BASELINE_CLIP = (0.05, 0.95)

# --- quality gate (candidate must pass ALL to be promoted) -------------------------------------
GATE_HOLDOUT_ROWS = 60                 # most recent labeled rows, strictly after the gate-training rows
GATE_MAX_BRIER_VS_BASELINE = 0.010     # candidate Brier <= baseline Brier + 0.010 on the holdout
GATE_MAX_BRIER_VS_INCUMBENT = 0.005    # candidate Brier <= incumbent Brier + 0.005 on the same holdout
GATE_MIN_PROB_STD = 0.002              # reject degenerate (constant) probability outputs
GATE_MAX_ABS_CALIBRATION_GAP = 0.15    # |mean(p) - mean(y)| on the holdout

# --- agent behaviour --------------------------------------------------------------------------
RETRAIN_COOLDOWN_EVENTS = 5    # a persisting (not new) drift alert re-triggers retraining at most every 5 events
MODEL_VERSION_PREFIX = "nvda-v"
