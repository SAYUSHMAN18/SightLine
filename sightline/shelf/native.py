"""Local OpenVINO CPU reference adapter for supervised Shelf calibration experiments."""

import asyncio
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from sightline.perception.gaze_calibration import GazeCalibration, fit_gaze_calibration
from sightline.perception.openvino_gaze import OpenVINOGazeEstimator
from .measurements import GazeEvent
from .tracker import TrackerFrameContext


@dataclass(frozen=True)
class ValidatedMapping:
    calibration_id: str
    mapping: GazeCalibration
    uncertainty_x: float
    uncertainty_y: float
    region_hit_rate: float

    @classmethod
    def fit(cls, identifier, training, validation, *, tolerance_x, tolerance_y):
        """Held-out target residuals in normalized study coordinates."""
        if not identifier or not (0 < tolerance_x < 0.5 and 0 < tolerance_y < 0.5):
            raise ValueError("Supply a calibration ID and positive layout tolerances")
        mapping = fit_gaze_calibration(
            training, "quadratic" if len(training) >= 9 else "linear"
        )
        checks = np.asarray(validation, dtype=float)
        if checks.ndim != 2 or checks.shape[1] != 4 or not np.isfinite(checks).all():
            raise ValueError("Supply finite validation angles and target coordinates")
        targets = set(map(tuple, checks[:, 2:]))
        if (
            len(targets) < 5
            or targets.intersection(tuple(row[2:]) for row in training)
            or np.any((checks[:, 2:] < 0) | (checks[:, 2:] > 1))
        ):
            raise ValueError("Use at least five distinct held-out normalized targets")
        errors = np.abs(
            np.array([mapping.predict(*angles) for angles in checks[:, :2]])
            - checks[:, 2:]
        )
        limits = np.array([tolerance_x, tolerance_y])
        if np.any(errors.max(axis=0) > limits):
            raise ValueError("Validation error exceeds the layout tolerance")
        # Confidence describes observed calibration coverage inside half the error budget.
        return cls(
            identifier,
            mapping,
            *map(float, errors.max(axis=0)),
            float((errors <= limits / 2).all(axis=1).mean()),
        )


class NativeShelfTracker:
    def __init__(self, calibration: ValidatedMapping, model_dir=None):
        self.calibration = calibration
        self.model_dir = model_dir
        self.engine = None
        self.lock = asyncio.Lock()

    async def initialize(self):
        async with self.lock:
            if self.engine is None:
                engine = OpenVINOGazeEstimator(
                    model_dir=self.model_dir, device="CPU", evaluate_iris=False
                )
                await asyncio.to_thread(engine.prepare)
                self.engine = engine

    async def close(self):
        async with self.lock:
            self.engine = None

    async def process(self, frame, context: TrackerFrameContext):
        async with self.lock:
            if self.engine is None:
                raise RuntimeError("Initialize the CPU tracker first")
            start = perf_counter()
            cal = self.calibration
            payload = {
                "tracking_status": "invalid",
                "invalid_reason": "calibration_mismatch",
            }
            if context.calibration_id == cal.calibration_id:
                faces = await asyncio.to_thread(
                    self.engine.detect, frame, eye_detail=False
                )
                reason = (
                    "no_face"
                    if not faces
                    else "multiple_faces"
                    if len(faces) > 1
                    else faces[0]["gaze_status"]
                )
                payload = {"tracking_status": "invalid", "invalid_reason": reason}
                if reason == "estimated":
                    x, y = cal.mapping.predict(*faces[0]["gaze_angles_deg"])
                    if 0 <= x <= 1 and 0 <= y <= 1:
                        payload = dict(
                            tracking_status="valid",
                            x=x,
                            y=y,
                            confidence=cal.region_hit_rate,
                            uncertainty_x=cal.uncertainty_x,
                            uncertainty_y=cal.uncertainty_y,
                        )
                    else:
                        payload["invalid_reason"] = "outside_study"
            return GazeEvent(
                **context.model_dump(),
                **payload,
                schema_version="1.0",
                device_profile="cpu",
                model_version="intel-adas-shelf-1",
                inference_time_ms=(perf_counter() - start) * 1000,
            )
