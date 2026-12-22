"""Geometry glue between model outputs and the core: 2D keypoints + metric depth -> 3D capsules inputs (FR-05, FR-08),
EAR, head pose, blur. Pure numpy/OpenCV; unit-tested without any model weights."""
from __future__ import annotations
import math
import cv2
import numpy as np
from .. import constants as C
from ..core.geometry import unproject
from ..core import capsules as cp

FACE0 = cp.FACE0


def sample_depth(depth: np.ndarray, uv: np.ndarray, image_wh: tuple[int, int], win: int = 2) -> float:
    """Robust metric depth at pixel uv from a (h,w) map covering the whole image: median over a (2win+1)^2 window,
    ignoring non-finite / non-positive cells. Returns nan if nothing valid."""
    h, w = depth.shape
    if not np.isfinite(uv).all() or not (0<=uv[0]<image_wh[0] and 0<=uv[1]<image_wh[1]):
        return float("nan")
    x = int(round(uv[0] / image_wh[0] * w - 0.5)); y = int(round(uv[1] / image_wh[1] * h - 0.5))
    patch = depth[max(y - win, 0): y + win + 1, max(x - win, 0): x + win + 1].ravel()
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else float("nan")


def lift_keypoints(kp2d: np.ndarray, conf: np.ndarray, depth: np.ndarray, K: np.ndarray, image_wh: tuple[int, int],
                   conf_thr: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """(133,2) pixel keypoints + metric depth -> (133,3) camera-frame metres. Keypoints with low confidence, invalid depth, or
    depth outside [0.3, 15] m (FR-08 clamp) get confidence 0 so no capsule is built from them (never hallucinated)."""
    kp3 = np.zeros((kp2d.shape[0], 3)); cf = np.array(conf, float).copy()
    for i in range(kp2d.shape[0]):
        if cf[i] < conf_thr:
            cf[i] = 0.0; continue
        z = sample_depth(depth, kp2d[i], image_wh)
        if not math.isfinite(z) or not (C.DEPTH_MIN_M <= z <= C.DEPTH_MAX_M):
            cf[i] = 0.0; continue
        kp3[i] = unproject(kp2d[i][None, :], z, K)[0]
    return kp3, cf


def _ear(p: np.ndarray) -> float:
    """Soukupova & Cech Eye Aspect Ratio from 6 eye landmarks (68-pt order)."""
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * np.linalg.norm(p[0] - p[3]) + 1e-9))


def ear_from_face68(face2d: np.ndarray, face_conf: np.ndarray | None = None) -> float | None:
    """Mean EAR of both eyes from the 68 face landmarks (indices 36-41 / 42-47). None if landmarks unreliable
    (caller then treats the eye as unobservable -> abstain, not 'open')."""
    idx = list(range(36, 48))
    if face_conf is not None and np.min(face_conf[idx]) < 0.3:
        return None
    return 0.5 * (_ear(face2d[36:42]) + _ear(face2d[42:48]))


# Generic head model in an OpenCV-style head frame (x right, y DOWN, z away from the camera when frontal), metres,
# nose tip at origin. R = identity <=> head frontal to the camera. (The common y-up tutorial model needs a 180 deg fix-up; avoid.)
_MODEL3D = np.array([(0.0, 0.0, 0.0), (0.0, 0.330, 0.065), (-0.225, -0.170, 0.135), (0.225, -0.170, 0.135),
                     (-0.150, 0.150, 0.125), (0.150, 0.150, 0.125)], np.float64)
_FACE_IDX = [30, 8, 36, 45, 48, 54]       # nose tip, chin, outer eye corners (36 = image-left when frontal), mouth corners


def head_pose_yaw_pitch_deg(face2d: np.ndarray, K: np.ndarray) -> tuple[float, float] | None:
    """Head yaw/pitch (deg) relative to the camera via PnP on 6 landmarks; (0,0) = head facing the camera. Only |yaw|,|pitch|
    feed the uncertainty cone (Eq 7.5) and the ear micro-zone gate, so sign conventions are secondary. Generic face model:
    expect +-5 deg error; per-person eye-vector models should supply their own head pose when available."""
    pts = face2d[_FACE_IDX].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(_MODEL3D, pts, K, np.zeros(5), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    fwd = R @ np.array([0.0, 0.0, -1.0])           # direction the face points (toward camera when frontal: (0,0,-1))
    return math.degrees(math.atan2(fwd[0], -fwd[2])), math.degrees(math.asin(float(np.clip(-fwd[1], -1.0, 1.0))))


def blur_score(gray_crop: np.ndarray, ref_var: float = 300.0) -> float:
    """0 = sharp, 1 = severe blur, from Laplacian variance (PLACEHOLDER reference)."""
    if gray_crop.size == 0:
        return 1.0
    v = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
    return float(np.clip(1.0 - v / ref_var, 0.0, 1.0))


def eye_origin_3d(kp3d: np.ndarray, conf: np.ndarray) -> np.ndarray | None:
    if conf[cp.L_EYE] >= 0.3 and conf[cp.R_EYE] >= 0.3:
        return 0.5 * (kp3d[cp.L_EYE] + kp3d[cp.R_EYE])
    return None
