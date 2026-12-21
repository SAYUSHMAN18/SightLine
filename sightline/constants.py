"""System constants lifted from SightLine PRD v2.0 (SL-PRD-2026-002).

Anything marked PLACEHOLDER is NOT specified numerically in the PRD (the PRD says
"tuned in Phase 2" or gives no value). Those must be tuned on validation data.
"""
from __future__ import annotations

SCHEMA_VERSION = "2.0"
COORDINATE_FRAME = "opencv_rdf_camera"          # App. A: +X right, +Y down, +Z forward
PRIVACY_MODE = "ram_only_ephemeral"

# --- Sec 5.1 edge latency budget (ms) ---------------------------------------
EDGE_BUDGET_MS = {
    "ingest_calibration": 7.0,
    "detection_reid": 17.5,
    "eye_vector_stream_a": 10.5,
    "gaze_target_stream_b": 19.0,
    "metric_depth": 9.0,
    "body_mapping": 17.0,
    "cuda_fusion": 6.0,
    "egress_serialize": 4.0,
}
EDGE_COMPUTE_SUM_MS = 90.0
EDGE_HEADROOM_MS = 20.0
EDGE_SLA_P95_MS = 110.0
CLOUD_SLA_P95_MS = 75.0

# --- Release gates (Sec 11.2) -------------------------------------------------
GATE_HEAD_HIT_PRECISION = 0.88
GATE_JITTER_RMS_DEG = 1.5
GATE_REPROJ_ERROR_PX = 0.5          # FR-02
GATE_HEAD_RECALL_32PX = 0.94        # FR-03

# --- Depth clamp (FR-08) ------------------------------------------------------
DEPTH_MIN_M = 0.3
DEPTH_MAX_M = 15.0

# --- Webhooks (FR-20) ----------------------------------------------------------
WEBHOOK_REPLAY_WINDOW_S = 300
AUDIT_RETENTION_DAYS = 365

# --- Degradation ladder, PRD Fig. 6 -------------------------------------------
# Boundaries between tiers: index i is the L(i)->L(i+1) escalation boundary.
LADDER_GPU_UTIL_PCT = (70.0, 80.0, 88.0, 95.0)
LADDER_TEMP_C = (72.0, 77.0, 81.0, 85.0)       # >=85C hard trip -> L4 (Sec 9.1)
LADDER_LATENCY_MS = (90.0, 98.0, 105.0, 110.0)
LADDER_ESCALATE_FRAMES = 3
LADDER_RECOVER_SECONDS = 5.0
LADDER_RECOVER_UTIL_MARGIN = 0.10              # >=10% below the lower tier's trigger
LADDER_RECOVER_TEMP_MARGIN_C = 3.0
LADDER_ALERT_PERSIST_S = 30.0                  # L3/L4 > 30 s -> webhook

# m_tier (Eq 7.5 / Fig 6 list 1.00, 1.00, 1.15, 1.40, 2.00+).
# PRD CONFLICT: FR-14 requires the cone to *strictly* widen L0->L4, but Eq 7.5 gives
# L0 == L1 == 1.00. We use 1.05 for L1 so FR-14 holds. Needs PRD owner sign-off.
TIER_UNCERTAINTY_MULT = (1.00, 1.05, 1.15, 1.40, 2.00)

# --- FSM (PLACEHOLDER thresholds; PRD gives names only) -----------------------
FSM_FIXATION_MIN_MS = 100.0                     # PRD: >= 100 ms
FSM_OMEGA_FIX_DEG_S = 25.0                      # PLACEHOLDER
FSM_OMEGA_SACCADE_DEG_S = 120.0                 # PLACEHOLDER
FSM_EAR_BLINK = 0.20                            # PLACEHOLDER tau_blink
FSM_EAR_OPEN = 0.24                             # PLACEHOLDER tau_open
FSM_BLINK_REOPEN_FRAMES = 2                     # PRD: >= 2 frames
FSM_BLINK_TIMEOUT_MS = 500.0                    # PLACEHOLDER (blink -> abstain)
FSM_CONF_OK = 0.50                              # PLACEHOLDER tau_ok
FSM_CONF_ABSTAIN = 0.30                         # PLACEHOLDER tau_abstain
FSM_CONF_RECOVER = 0.50                         # PLACEHOLDER tau_rec
FSM_RECOVER_FRAMES = 3                          # PLACEHOLDER N
FSM_LOST_GRACE_MS = 300.0                       # PLACEHOLDER "short grace window"

# --- Fusion weights (PLACEHOLDER; PRD: tuned in Phase 2). alpha+beta+delta = 1 ---
FUSION_ALPHA = 0.45
FUSION_BETA = 0.20
FUSION_DELTA = 0.35
FUSION_GAMMA = 1.0
FUSION_PHI_MAX_DEG = 25.0
FUSION_TAU_ABSTAIN = 0.25
ZBUFFER_TIE_WINDOW_M = 0.08                     # from App. C listing
DEPTH_CONSISTENCY_SIGMA_M = 0.5                 # from App. C listing

# --- Uncertainty cone (Eq 7.5), PLACEHOLDER coefficients ----------------------
UNC_THETA_BASE_DEG = 1.5
UNC_C_RES = 12.0
UNC_C_POSE_DEG = 3.0
UNC_C_BLUR_DEG = 2.0
UNC_THETA_MIN_DEG = 1.0
UNC_THETA_MAX_DEG = 8.0
UNC_MIN_FACE_PX = 16.0

# --- Micro zones (Sec 8.1) ------------------------------------------------------
MICRO_FACE_MIN_WIDTH_PX = 120.0
MICRO_EAR_MIN_YAW_DEG = 35.0

# --- One Euro defaults from App. C.2 --------------------------------------------
ONE_EURO_MIN_CUTOFF_HZ = 1.2
ONE_EURO_BETA = 0.08
ONE_EURO_D_CUTOFF_HZ = 1.0

TARGET_MOVING_SPEED_M_S = 0.15                  # PLACEHOLDER: attended capsule speed that counts as 'moving target'
FSM_DISPERSION_MIN_DEG = 3.0                      # PLACEHOLDER: min drift from fixation anchor that ends a fixation
FSM_DISPERSION_UNC_FACTOR = 1.5                  # dispersion threshold = max(min, factor * theta_unc)
