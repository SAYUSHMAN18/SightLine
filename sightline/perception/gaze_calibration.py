"""Fit a per-session mapping from model gaze angles to normalized screen points."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


_FEATURE_COUNT = 6
_MIN_POINTS = 9


@dataclass(frozen=True)
class GazeCalibration:
    angle_center_deg: tuple[float, float]
    angle_scale_deg: tuple[float, float]
    coefficients_xy: tuple[tuple[float, ...], tuple[float, ...]]

    def predict(self, yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        angles = np.asarray([yaw_deg, pitch_deg], dtype=np.float64)
        if not np.all(np.isfinite(angles)):
            raise ValueError("gaze angles must be finite")
        normalized = (angles - self.angle_center_deg) / self.angle_scale_deg
        yaw, pitch = normalized
        features = np.asarray(
            [1.0, yaw, pitch, yaw * yaw, yaw * pitch, pitch * pitch],
            dtype=np.float64,
        )
        prediction = np.asarray(self.coefficients_xy, dtype=np.float64) @ features
        if not np.all(np.isfinite(prediction)):
            raise ValueError("calibration produced a non-finite screen point")
        return float(prediction[0]), float(prediction[1])

    def to_dict(self) -> dict[str, list[float] | list[list[float]]]:
        return {
            "angle_center_deg": list(self.angle_center_deg),
            "angle_scale_deg": list(self.angle_scale_deg),
            "coefficients_xy": [list(row) for row in self.coefficients_xy],
        }


def fit_gaze_calibration(
    points: Sequence[tuple[float, float, float, float]],
) -> GazeCalibration:
    """Fit quadratic yaw/pitch-to-screen mappings from normalized target samples."""
    data = np.asarray(points, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 4 or data.shape[0] < _MIN_POINTS:
        raise ValueError(f"at least {_MIN_POINTS} gaze calibration points are required")
    if not np.all(np.isfinite(data)):
        raise ValueError("gaze calibration points must be finite")

    angles = data[:, :2]
    targets = data[:, 2:]
    if np.any(targets < 0.0) or np.any(targets > 1.0):
        raise ValueError("screen target coordinates must be normalized between 0 and 1")

    center = angles.mean(axis=0)
    scale = angles.std(axis=0)
    if np.any(scale < 0.5):
        raise ValueError("gaze angles did not vary enough; repeat the calibration")

    normalized = (angles - center) / scale
    yaw, pitch = normalized.T
    design = np.column_stack(
        (np.ones(len(data)), yaw, pitch, yaw * yaw, yaw * pitch, pitch * pitch)
    )
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("could not fit the gaze calibration") from exc
    if rank < _FEATURE_COUNT:
        raise ValueError("calibration targets did not cover enough gaze directions; retry")

    return GazeCalibration(
        angle_center_deg=(float(center[0]), float(center[1])),
        angle_scale_deg=(float(scale[0]), float(scale[1])),
        coefficients_xy=(
            tuple(float(value) for value in coefficients[:, 0]),
            tuple(float(value) for value in coefficients[:, 1]),
        ),
    )
