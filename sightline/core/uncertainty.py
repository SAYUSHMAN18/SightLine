"""Dynamic uncertainty cone (PRD Eq 7.5), FR-14."""
from __future__ import annotations
import math
from .. import constants as C


def angular_uncertainty_deg(face_width_px: float, yaw_deg: float = 0.0, pitch_deg: float = 0.0,
                            blur: float = 0.0, tier: int = 0) -> float:
    """theta_unc = clip(base + c_res/sqrt(max(W,16)) + c_pose*(|yaw|+|pitch|)/90 + c_blur*B, min, max) * m_tier.
    `blur` in [0,1] (1 = severe motion blur / Laplacian-variance collapse). Monotone in each input."""
    if not 0 <= tier <= 4:
        raise ValueError("tier must be 0..4")
    blur = min(max(blur, 0.0), 1.0)
    raw = (C.UNC_THETA_BASE_DEG
           + C.UNC_C_RES / math.sqrt(max(face_width_px, C.UNC_MIN_FACE_PX))
           + C.UNC_C_POSE_DEG * (abs(yaw_deg) + abs(pitch_deg)) / 90.0
           + C.UNC_C_BLUR_DEG * blur)
    clipped = min(max(raw, C.UNC_THETA_MIN_DEG), C.UNC_THETA_MAX_DEG)
    return clipped * C.TIER_UNCERTAINTY_MULT[tier]


def uncertainty_tan(theta_deg: float) -> float:
    return math.tan(math.radians(theta_deg))
