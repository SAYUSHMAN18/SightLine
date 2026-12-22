"""Intrinsics / extrinsics calibration with the hard 0.5 px stream-unlock gate (FR-02)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import constants as C


@dataclass
class CalibrationResult:
    K: np.ndarray
    D: np.ndarray
    reproj_error_px: float
    n_views: int
    image_size: tuple[int, int]

    @property
    def unlocks_stream(self) -> bool:
        return self.reproj_error_px < C.GATE_REPROJ_ERROR_PX

    def to_json(self) -> dict:
        return {
            "K": self.K.tolist(),
            "D": self.D.ravel().tolist(),
            "reproj_error_px": round(self.reproj_error_px, 4),
            "n_views": self.n_views,
            "image_size": list(self.image_size),
            "unlocks_stream": self.unlocks_stream,
        }


def calibrate_intrinsics(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    image_size: tuple[int, int],
    min_views: int = 8,
) -> CalibrationResult:
    """Zhang calibration from planar-board correspondences. Returns RMS reprojection error; the wizard
    must keep 'Start Stream' locked unless `.unlocks_stream`."""
    if len(obj_points) < min_views:
        raise ValueError(f"need >= {min_views} board views, got {len(obj_points)}")
    if (
        len(obj_points) != len(img_points)
        or len(obj_points) > 48
        or not all(0 < x <= 8192 for x in image_size)
    ):
        raise ValueError("provide matching views and a valid image size")
    op = [np.asarray(p, np.float32).reshape(-1, 3) for p in obj_points]
    ip = [np.asarray(p, np.float32).reshape(-1, 2) for p in img_points]
    for world, pixels in zip(op, ip):
        if len(world) != len(pixels) or not 6 <= len(world) <= 512:
            raise ValueError("each view needs 6 to 512 matching points")
        for a in (world, pixels):
            if (
                not np.isfinite(a).all()
                or np.abs(a).max() > 1e6
                or np.linalg.matrix_rank(a - a.mean(axis=0)) < 2
            ):
                raise ValueError("invalid or collinear calibration points")
    if len({a.tobytes() for a in ip}) < min_views:
        raise ValueError("use distinct board views")
    try:
        rms, K, D, _, _ = cv2.calibrateCamera(op, ip, image_size, None, None)
    except cv2.error as exc:
        raise ValueError("board calibration failed") from exc
    if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError("unstable calibration, capture more varied board views")
    return CalibrationResult(K, D, float(rms), len(op), image_size)


def solve_extrinsics(obj_points: np.ndarray, img_points: np.ndarray, K: np.ndarray, D: np.ndarray):
    """PnP (RANSAC) board->camera pose. Returns (R, t, reproj_rms_px). App. A: p_cam = R p_board + t."""
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        np.asarray(obj_points, np.float32), np.asarray(img_points, np.float32), K, D
    )
    if not ok:
        raise RuntimeError("solvePnPRansac failed")
    proj, _ = cv2.projectPoints(np.asarray(obj_points, np.float32), rvec, tvec, K, D)
    err = float(
        np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - np.asarray(img_points).reshape(-1, 2)) ** 2, axis=1)))
    )
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3), err


def undistort_points(uv: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    pts = np.asarray(uv, np.float32).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2)


def detect_charuco(gray: np.ndarray, board) -> tuple[np.ndarray, np.ndarray] | None:
    """Wizard helper (needs opencv-contrib aruco). Returns (charuco_corners, ids) or None."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco unavailable: install opencv-contrib-python")
    det = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = det.detectBoard(gray)
    return None if ids is None or len(ids) < 6 else (corners, ids)
