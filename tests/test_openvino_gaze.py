import numpy as np
import pytest

from sightline.perception.openvino_gaze import (
    OpenVINOGazeEstimator,
    OpenVINOGazeError,
    face_quality,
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


def test_default_cpu_and_explicit_device(monkeypatch):
    monkeypatch.delenv("SIGHTLINE_OPENVINO_DEVICE", raising=False)
    assert OpenVINOGazeEstimator().requested_device == "CPU"
    assert OpenVINOGazeEstimator(device="AUTO").requested_device == "AUTO"


@pytest.mark.parametrize("size,value,reason", [
    (56, 125, "face_too_small"),
    (128, 34, "low_light"),
    (128, 254, "overexposed"),
    (128, 120, "low_detail"),
])
def test_unusable_frames_skip_angle_models(monkeypatch, size, value, reason):
    model = OpenVINOGazeEstimator()
    monkeypatch.setattr(model, "prepare", lambda: None)

    def fake_infer(name, inputs):
        assert name == "face"
        return {"detection_out": np.array([[0, 1, .999, .05, .05, .95, .95]])}

    monkeypatch.setattr(model, "_infer", fake_infer)
    face, = model.detect(np.full((size, size, 3), value, np.uint8))
    assert face["gaze_status"] == reason
    assert face["gaze_angles_deg"] is None and face["gaze_vector_model_xyz"] is None


def test_textured_input_passes_setup_checks():
    frame = np.random.default_rng(0).integers(30, 180, (120, 120, 3), dtype=np.uint8)
    assert face_quality(frame) is None
