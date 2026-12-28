"""Fit a per-session mapping from model gaze angles to normalized screen points."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


_FEATURE_COUNT = 6
_LINEAR_FEATURE_COUNT = 3
_MIN_QUADRATIC_POINTS = 9
_MIN_LINEAR_POINTS = 5


@dataclass(frozen=True)
class GazeCalibration:
    angle_center_deg: tuple[float, float]
    angle_scale_deg: tuple[float, float]
    coefficients_xy: tuple[tuple[float, ...], tuple[float, ...]]
    model_type: str = "quadratic"
    fit_method: str = "quadratic"
    cv_error: float | None = None

    def predict(self, yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        angles = np.asarray([yaw_deg, pitch_deg], dtype=np.float64)
        if not np.all(np.isfinite(angles)):
            raise ValueError("gaze angles must be finite")
        normalized = (angles - self.angle_center_deg) / self.angle_scale_deg
        yaw, pitch = normalized
        if self.model_type == "linear":
            features = np.asarray([1.0, yaw, pitch], dtype=np.float64)
        elif self.model_type == "quadratic":
            features = np.asarray(
                [1.0, yaw, pitch, yaw * yaw, yaw * pitch, pitch * pitch],
                dtype=np.float64,
            )
        else:
            raise ValueError("unsupported gaze calibration model")
        prediction = np.asarray(self.coefficients_xy, dtype=np.float64) @ features
        if not np.all(np.isfinite(prediction)):
            raise ValueError("calibration produced a non-finite screen point")
        return float(prediction[0]), float(prediction[1])

    def to_dict(self) -> dict:
        return {
            "angle_center_deg": list(self.angle_center_deg),
            "angle_scale_deg": list(self.angle_scale_deg),
            "coefficients_xy": [list(row) for row in self.coefficients_xy],
            "model_type": self.model_type,
            "fit_method": self.fit_method,
            "cv_error": self.cv_error,
        }


def _select_mapping(design, targets, quadratic):
    """Compare training-point prediction errors without using the validation dots.

    The PRESS identity computes leave-one-out residuals for each fixed linear
    smoother. Keep the normalized basis fixed and leave the intercept unpenalized.
    """
    candidates = []
    for name, width, penalty in (("affine", 3, 0.), ("ridge", 6, .25), ("quadratic", 6, 0.)):
        x = design[:, :width]
        reg = np.diag([0.] + [penalty] * (width - 1))
        transform = np.linalg.solve(x.T @ x + reg, x.T)
        beta = quadratic if name == "quadratic" else transform @ targets
        leverage = np.sum(x * transform.T, axis=1)
        if np.max(leverage) >= 1 - 1e-7:
            continue
        err = (x @ beta - targets) / (1 - leverage[:, None])
        score = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
        if np.isfinite(score):
            candidates.append((score, name, np.pad(beta, ((0, 6 - width), (0, 0)))))
    if not candidates:
        raise ValueError("calibration needs more independent targets")
    best = min(item[0] for item in candidates)
    # Prefer the simpler fit for a tie, including exact synthetic mappings.
    return next(item for item in candidates if item[0] <= best + 1e-8)


def fit_gaze_calibration(
    points: Sequence[tuple[float, float, float, float]],
    model_type: str = "quadratic",
) -> GazeCalibration:
    """Fit linear or quadratic yaw/pitch-to-screen mappings."""
    if model_type not in ("linear", "quadratic"):
        raise ValueError("gaze calibration model must be linear or quadratic")
    feature_count = _LINEAR_FEATURE_COUNT if model_type == "linear" else _FEATURE_COUNT
    minimum_points = _MIN_LINEAR_POINTS if model_type == "linear" else _MIN_QUADRATIC_POINTS
    data = np.asarray(points, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 4 or data.shape[0] < minimum_points:
        raise ValueError(f"at least {minimum_points} gaze calibration points are required")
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
    columns = (np.ones(len(data)), yaw, pitch)
    if model_type == "quadratic":
        columns += (yaw * yaw, yaw * pitch, pitch * pitch)
    design = np.column_stack(columns)
    try:
        coefficients, _, rank, singular = np.linalg.lstsq(design, targets, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("could not fit the gaze calibration") from exc
    if rank < feature_count:
        raise ValueError("calibration targets did not cover enough gaze directions; retry")
    if singular[0] / singular[-1] > 100:
        raise ValueError("unstable calibration geometry. Keep your head still and repeat all targets")
    score, method = None, model_type
    if model_type == "quadratic":
        try:
            score, method, coefficients = _select_mapping(design, targets, coefficients)
        except np.linalg.LinAlgError as exc:
            raise ValueError("unstable calibration. Repeat all targets") from exc
    residual = np.linalg.norm(design @ coefficients - targets, axis=1)
    if residual.max() > 0.20:
        raise ValueError("inconsistent targets. Look directly at each dot until it moves and retry")

    return GazeCalibration(
        angle_center_deg=(float(center[0]), float(center[1])),
        angle_scale_deg=(float(scale[0]), float(scale[1])),
        coefficients_xy=(
            tuple(float(value) for value in coefficients[:, 0]),
            tuple(float(value) for value in coefficients[:, 1]),
        ),
        model_type=model_type, fit_method=method, cv_error=score,
    )
