"""Policy-driven pacing for local Shelf gaze inference."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from time import perf_counter
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .measurements import GazeEvent
from .tracker import GazeTracker, TrackerFrameContext, process_tracker_frame

FrameT = TypeVar("FrameT")


class InferenceSchedulingPolicy(BaseModel):
    """Explicit per-runtime bounds; no device performance is assumed."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    policy_version: str = Field(min_length=1, max_length=128)
    maximum_rate_hz: float = Field(gt=0.0)
    minimum_rate_hz: float = Field(gt=0.0)
    target_utilization: float = Field(gt=0.0, le=1.0)
    smoothing_factor: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_rate_bounds(self) -> InferenceSchedulingPolicy:
        if self.minimum_rate_hz > self.maximum_rate_hz:
            raise ValueError("minimum inference rate cannot exceed maximum inference rate")
        return self


@dataclass(frozen=True)
class InferenceReservation:
    token: int
    capture_time_ms: float


class AdaptiveInferenceScheduler:
    """Adapt inference intervals to measured runtime while bounding cadence."""

    def __init__(self, policy: InferenceSchedulingPolicy) -> None:
        self._policy = policy
        self._lock = threading.Lock()
        self._last_capture_time_ms: float | None = None
        self._next_due_ms: float | None = None
        self._average_inference_ms: float | None = None
        self._next_token = 0
        self._active_token: int | None = None

    @property
    def average_inference_ms(self) -> float | None:
        with self._lock:
            return self._average_inference_ms

    def reserve(self, capture_time_ms: float) -> InferenceReservation | None:
        if (
            isinstance(capture_time_ms, bool)
            or not isinstance(capture_time_ms, (int, float))
            or not math.isfinite(capture_time_ms)
            or capture_time_ms < 0
        ):
            raise ValueError("capture time must be a finite, non-negative number")

        timestamp = float(capture_time_ms)
        with self._lock:
            if (
                self._last_capture_time_ms is not None
                and timestamp <= self._last_capture_time_ms
            ):
                raise ValueError("capture times must be strictly increasing")
            self._last_capture_time_ms = timestamp
            if self._active_token is not None or (
                self._next_due_ms is not None and timestamp < self._next_due_ms
            ):
                return None

            self._next_token += 1
            self._active_token = self._next_token
            return InferenceReservation(self._next_token, timestamp)

    def complete(
        self, reservation: InferenceReservation, inference_time_ms: float
    ) -> None:
        if (
            isinstance(inference_time_ms, bool)
            or not isinstance(inference_time_ms, (int, float))
            or not math.isfinite(inference_time_ms)
            or inference_time_ms < 0
        ):
            raise ValueError("inference time must be a finite, non-negative number")

        with self._lock:
            self._require_active(reservation)
            measured = float(inference_time_ms)
            factor = self._policy.smoothing_factor
            if self._average_inference_ms is None:
                self._average_inference_ms = measured
            else:
                self._average_inference_ms = (
                    factor * measured + (1.0 - factor) * self._average_inference_ms
                )

            minimum_interval_ms = 1000.0 / self._policy.maximum_rate_hz
            maximum_interval_ms = 1000.0 / self._policy.minimum_rate_hz
            target_interval_ms = (
                self._average_inference_ms / self._policy.target_utilization
            )
            interval_ms = min(
                maximum_interval_ms,
                max(minimum_interval_ms, target_interval_ms),
            )
            self._next_due_ms = (
                reservation.capture_time_ms + measured + interval_ms
            )
            self._active_token = None

    def cancel(self, reservation: InferenceReservation) -> None:
        with self._lock:
            self._require_active(reservation)
            self._active_token = None

    def _require_active(self, reservation: InferenceReservation) -> None:
        if self._active_token != reservation.token:
            raise RuntimeError("inference reservation is no longer active")


async def process_scheduled_frame(
    tracker: GazeTracker[FrameT],
    scheduler: AdaptiveInferenceScheduler,
    frame: FrameT,
    context: TrackerFrameContext,
) -> GazeEvent | None:
    """Return None when paced out; always release reservations on failure."""
    reservation = scheduler.reserve(context.capture_time_ms)
    if reservation is None:
        return None

    started = perf_counter()
    try:
        event = await process_tracker_frame(tracker, frame, context)
    except BaseException:
        scheduler.cancel(reservation)
        raise
    inference_time_ms = (perf_counter() - started) * 1000.0
    scheduler.complete(reservation, inference_time_ms)
    return event
