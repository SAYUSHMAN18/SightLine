"""Synthetic skeleton / scene generator for tests, the eval harness and demos.
NOT a model: it fabricates geometry with known ground truth so the math engine can be verified."""
from __future__ import annotations
import math
import numpy as np
from ..core.geometry import rot_y, normalize
from ..core import capsules as cp

_L = {  # person-local frame: +x = subject's RIGHT, +y down, +z forward (facing); metres; hips at origin
    cp.NOSE: (0, -0.70, 0.10), cp.L_EYE: (-0.032, -0.74, 0.08), cp.R_EYE: (0.032, -0.74, 0.08),
    cp.L_EAR: (-0.075, -0.72, 0.0), cp.R_EAR: (0.075, -0.72, 0.0),
    cp.L_SHO: (-0.20, -0.50, 0), cp.R_SHO: (0.20, -0.50, 0), cp.L_ELB: (-0.22, -0.20, 0), cp.R_ELB: (0.22, -0.20, 0),
    cp.L_WRI: (-0.22, 0.05, 0), cp.R_WRI: (0.22, 0.05, 0), cp.L_HIP: (-0.10, 0, 0), cp.R_HIP: (0.10, 0, 0),
    cp.L_KNE: (-0.10, 0.45, 0), cp.R_KNE: (0.10, 0.45, 0), cp.L_ANK: (-0.10, 0.88, 0), cp.R_ANK: (0.10, 0.88, 0),
    cp.L_BIG_TOE: (-0.10, 0.93, 0.15), cp.R_BIG_TOE: (0.10, 0.93, 0.15),
    cp.L_MIDDLE_MCP: (-0.22, 0.13, 0), cp.R_MIDDLE_MCP: (0.22, 0.13, 0),
    cp.CHIN: (0, -0.64, 0.07), cp.FACE0 + 36: (0.045, -0.742, 0.075), cp.FACE0 + 39: (0.015, -0.742, 0.082),
    cp.FACE0 + 42: (-0.015, -0.742, 0.082), cp.FACE0 + 45: (-0.045, -0.742, 0.075),
    cp.FACE0 + 27: (0, -0.74, 0.085), cp.FACE0 + 33: (0, -0.68, 0.095),
    cp.FACE0 + 48: (0.025, -0.655, 0.08), cp.FACE0 + 54: (-0.025, -0.655, 0.08),
}


def make_person(position_cam: tuple[float, float, float], facing_yaw_deg: float = 180.0,
                overrides_local: dict | None = None):
    """Return (kp3d (133,3), conf (133,)) in the OpenCV camera frame.
    facing_yaw_deg: 0 => subject faces +Z (away from camera); 180 => subject faces the camera.
    `position_cam` is the hip-centre position."""
    R = rot_y(math.radians(facing_yaw_deg))
    kp = np.zeros((cp.N_KEYPOINTS, 3)); conf = np.zeros(cp.N_KEYPOINTS)
    loc = dict(_L); loc.update(overrides_local or {})
    for i, p in loc.items():
        kp[i] = R @ np.asarray(p, float) + np.asarray(position_cam, float)
        conf[i] = 1.0
    return kp, conf


def eye_origin(kp: np.ndarray) -> np.ndarray:
    return 0.5 * (kp[cp.L_EYE] + kp[cp.R_EYE])


def gaze_towards(origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(target, float) - np.asarray(origin, float))


def default_K(w: int = 1920, h: int = 1080, hfov_deg: float = 70.0) -> np.ndarray:
    f = 0.5 * w / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
