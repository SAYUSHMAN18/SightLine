import asyncio

import pytest
from pydantic import ValidationError

from sightline.shelf.measurements import GazeEvent
from sightline.shelf.scheduling import (
    AdaptiveInferenceScheduler,
    InferenceSchedulingPolicy,
    process_scheduled_frame,
)
from sightline.shelf.tracker import TrackerFrameContext


def _policy(**overrides):
    values = {
        "policy_version": "cpu-policy-1",
        "maximum_rate_hz": 20.0,
        "minimum_rate_hz": 2.0,
        "target_utilization": 0.5,
        "smoothing_factor": 0.5,
    }
    values.update(overrides)
    return InferenceSchedulingPolicy(**values)


def test_scheduler_requires_valid_explicit_rate_bounds():
    with pytest.raises(ValidationError):
        _policy(minimum_rate_hz=30.0)


def test_scheduler_paces_to_measured_load_and_smooths_feedback():
    scheduler = AdaptiveInferenceScheduler(_policy())
    first = scheduler.reserve(0.0)
    assert first is not None
    scheduler.complete(first, 100.0)

    assert scheduler.average_inference_ms == 100.0
    assert scheduler.reserve(299.0) is None
    second = scheduler.reserve(300.0)
    assert second is not None
    scheduler.complete(second, 20.0)

    assert scheduler.average_inference_ms == 60.0
    assert scheduler.reserve(439.0) is None
    third = scheduler.reserve(440.0)
    assert third is not None
    scheduler.cancel(third)


def test_scheduler_prevents_concurrent_inference_and_rejects_stale_frames():
    scheduler = AdaptiveInferenceScheduler(_policy())
    reservation = scheduler.reserve(10.0)
    assert reservation is not None
    assert scheduler.reserve(20.0) is None

    with pytest.raises(ValueError, match="strictly increasing"):
        scheduler.reserve(20.0)
    scheduler.cancel(reservation)


def test_scheduler_rejects_invalid_times_and_stale_reservations():
    scheduler = AdaptiveInferenceScheduler(_policy())
    with pytest.raises(ValueError, match="finite"):
        scheduler.reserve(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        scheduler.reserve(True)

    reservation = scheduler.reserve(0.0)
    assert reservation is not None
    scheduler.cancel(reservation)
    with pytest.raises(RuntimeError, match="no longer active"):
        scheduler.complete(reservation, 10.0)


class SlowTracker:
    def __init__(self, *, fail=False):
        self.calls = 0
        self.fail = fail

    async def initialize(self):
        pass

    async def process(self, frame, context):
        self.calls += 1
        if self.fail:
            raise RuntimeError("inference failed")
        return GazeEvent(
            schema_version="1.0",
            sequence=context.sequence,
            capture_time_ms=context.capture_time_ms,
            inference_time_ms=30.0,
            x=0.5,
            y=0.5,
            tracking_status="valid",
            confidence=0.9,
            uncertainty_x=0.01,
            uncertainty_y=0.01,
            calibration_id=context.calibration_id,
            model_version="test-model-1",
            device_profile="cpu",
        )

    async def close(self):
        pass


def _context(sequence, time_ms):
    return TrackerFrameContext(
        sequence=sequence,
        capture_time_ms=time_ms,
        calibration_id="calibration-1",
    )


def test_scheduled_tracker_skips_frames_until_due():
    scheduler = AdaptiveInferenceScheduler(_policy())
    tracker = SlowTracker()
    first = asyncio.run(
        process_scheduled_frame(tracker, scheduler, object(), _context(1, 0.0))
    )
    skipped = asyncio.run(
        process_scheduled_frame(tracker, scheduler, object(), _context(2, 1.0))
    )

    assert first is not None
    assert skipped is None
    assert tracker.calls == 1


def test_scheduled_tracker_releases_reservation_after_failure():
    scheduler = AdaptiveInferenceScheduler(_policy())
    tracker = SlowTracker(fail=True)
    with pytest.raises(RuntimeError, match="inference failed"):
        asyncio.run(
            process_scheduled_frame(tracker, scheduler, object(), _context(1, 0.0))
        )

    reservation = scheduler.reserve(1.0)
    assert reservation is not None
    scheduler.cancel(reservation)
