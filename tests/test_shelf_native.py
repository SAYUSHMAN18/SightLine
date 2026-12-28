import asyncio
import numpy as np
import pytest
from sightline.shelf.native import NativeShelfTracker, ValidatedMapping
from sightline.shelf.tracker import TrackerFrameContext, process_tracker_frame
from sightline.perception.openvino_gaze import model_assets_available, default_model_dir


def points(targets):
    return [(30 * (x - 0.5), 30 * (y - 0.5), x, y) for x, y in targets]


training = points([(0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9), (0.5, 0.5)])
validation = points([(0.2, 0.25), (0.7, 0.2), (0.8, 0.75), (0.2, 0.8), (0.55, 0.45)])


def fit(holdout):
    return ValidatedMapping.fit(
        "pilot", training, holdout, tolerance_x=0.08, tolerance_y=0.08
    )


def test_independent_validation():
    assert fit(validation).uncertainty_x < 1e-8
    with pytest.raises(ValueError):
        fit(training)
    with pytest.raises(ValueError):
        fit([(a, b, 1 - x, y) for a, b, x, y in validation])


@pytest.mark.skipif(
    not model_assets_available(default_model_dir()),
    reason="local Intel models required",
)
def test_cpu_native_reference():
    async def run():
        tracker = NativeShelfTracker(fit(validation))
        await tracker.initialize()
        try:
            for i, (identifier, reason) in enumerate(
                [("pilot", "no_face"), ("other", "calibration_mismatch")]
            ):
                context = TrackerFrameContext(
                    sequence=i, capture_time_ms=100 * i, calibration_id=identifier
                )
                event = await process_tracker_frame(
                    tracker, np.zeros((480, 640, 3), np.uint8), context
                )
                assert event.invalid_reason == reason and event.x is None
        finally:
            await tracker.close()

    asyncio.run(run())
