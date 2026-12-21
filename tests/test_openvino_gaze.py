import numpy as np
import pytest

from sightline.perception.openvino_gaze import (
    OpenVINOGazeEstimator,
    OpenVINOGazeError,
    gaze_angles_deg,
    model_assets_available,
)


def test_gaze_angles_are_camera_relative_and_normalized():
    assert gaze_angles_deg(np.array([0.0, 0.0, -1.0])) == (0.0, 0.0)
    yaw, pitch = gaze_angles_deg(np.array([1.0, 1.0, 1.0]))
    assert yaw == pytest.approx(135.0)
    assert pitch == pytest.approx(35.264, abs=0.01)


def test_gaze_angles_reject_invalid_vectors():
    with pytest.raises(ValueError, match="finite and non-zero"):
        gaze_angles_deg(np.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="finite and non-zero"):
        gaze_angles_deg(np.array([float("nan"), 0.0, 1.0]))


def test_eye_crop_abstains_when_eye_region_is_outside_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    eye = OpenVINOGazeEstimator._eye_crop(
        frame, np.array([0.0, 50.0]), np.array([6.0, 50.0]), 0.0
    )
    assert eye is None

    eye = OpenVINOGazeEstimator._eye_crop(
        frame, np.array([40.0, 50.0]), np.array([50.0, 50.0]), 0.0
    )
    assert eye is not None
    crop, box = eye
    assert crop.shape == (60, 60, 3)
    assert len(box) == 4


def test_partial_model_bundle_is_rejected(tmp_path):
    assert model_assets_available(tmp_path) is False
    partial = tmp_path / "face-detection-retail-0004" / "FP16"
    partial.mkdir(parents=True)
    (partial / "face-detection-retail-0004.xml").touch()
    with pytest.raises(OpenVINOGazeError, match="Incomplete gaze model bundle"):
        model_assets_available(tmp_path)
