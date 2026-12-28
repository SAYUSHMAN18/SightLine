import asyncio

import pytest
from pydantic import ValidationError

from sightline.shelf.measurements import GazeEvent
from sightline.shelf.tracker import (
    GazeTracker,
    TrackerFrameContext,
    process_tracker_frame,
)


class FakeTracker:
    async def initialize(self):
        pass

    async def process(self, frame, context):
        return GazeEvent(
            schema_version="1.0",
            sequence=context.sequence,
            capture_time_ms=context.capture_time_ms,
            inference_time_ms=12.0,
            x=0.4,
            y=0.6,
            tracking_status="valid",
            confidence=0.9,
            uncertainty_x=0.02,
            uncertainty_y=0.03,
            calibration_id=context.calibration_id,
            model_version="test-model-1",
            device_profile="cpu",
        )

    async def close(self):
        pass


class MismatchedTracker(FakeTracker):
    async def process(self, frame, context):
        event = await super().process(frame, context)
        return event.model_copy(update={"sequence": context.sequence + 1})


def test_tracker_protocol_accepts_async_runtime_adapters():
    assert isinstance(FakeTracker(), GazeTracker)
    assert not isinstance(object(), GazeTracker)


def test_tracker_frame_context_rejects_invalid_identity():
    with pytest.raises(ValidationError):
        TrackerFrameContext(sequence=True, capture_time_ms=0.0)
    with pytest.raises(ValidationError):
        TrackerFrameContext(sequence=0, capture_time_ms=float("nan"))


def test_tracker_frame_output_uses_shared_gaze_event_contract():
    context = TrackerFrameContext(
        sequence=3,
        capture_time_ms=125.0,
        calibration_id="calibration-1",
    )

    event = asyncio.run(process_tracker_frame(FakeTracker(), object(), context))

    assert event.schema_version == "1.0"
    assert event.sequence == context.sequence
    assert event.capture_time_ms == context.capture_time_ms
    assert event.calibration_id == context.calibration_id


def test_tracker_rejects_event_from_a_different_frame():
    context = TrackerFrameContext(
        sequence=3,
        capture_time_ms=125.0,
        calibration_id="calibration-1",
    )

    with pytest.raises(ValueError, match="identity must match"):
        asyncio.run(process_tracker_frame(MismatchedTracker(), object(), context))


def test_tracker_rejects_unvalidated_output():
    class InvalidOutputTracker(FakeTracker):
        async def process(self, frame, context):
            return {"sequence": context.sequence}

    context = TrackerFrameContext(sequence=3, capture_time_ms=125.0)

    with pytest.raises(TypeError, match="validated GazeEvent"):
        asyncio.run(process_tracker_frame(InvalidOutputTracker(), object(), context))
