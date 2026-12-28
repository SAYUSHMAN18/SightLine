from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.serve import load_settings
from sightline.perception.iris import FILE, IrisEstimator, _pupil, describe_eye
from sightline.perception.openvino_gaze import OpenVINOGazeEstimator, default_model_dir
from sightline.perception.scene_session import face_estimate
from sightline.perception.weights import WeightsRejected, verify_weight
from sightline.perception.eye_exports import decode


def test_mobileone_signs_match_image_coordinates():
    logits = np.full(90, -100.)
    logits[50] = 100.
    face = decode("yakhyo-mobileone-s0", {"yaw": logits, "pitch": logits})
    assert face["gaze_angles_deg"] == pytest.approx([-20, 20])
    x, y, z = face["gaze_vector_model_xyz"]
    assert x < 0 and y > 0 and z < 0


def synthetic_eye(gap):
    lids = np.zeros((71, 2))
    lids[0], lids[8] = (18, 32), (46, 32)
    lids[3:6, 1], lids[11:14, 1] = 32 + gap/2, 32 - gap/2
    iris = np.array([[32, 32], [39, 32], [32, 25], [25, 32], [32, 39]])
    patch = np.full((64, 64, 3), 125, np.uint8)
    cv2.circle(patch, (33, 32), 2, (20, 20, 20), -1)
    return patch, lids, iris


def test_pupil_uses_contrast_and_projects_mirrored_crop():
    patch, lids, iris = synthetic_eye(10)
    result = describe_eye(patch, lids, iris, np.array([[-1., 0., 100.], [0., 1., 30.]]))
    assert result["iris_px"] == [68., 62.]
    assert result["pupil_px"] == [67., 62.]
    assert _pupil(patch[:, :, 0], iris[0], 7, .1) is None
    assert _pupil(np.zeros((64,64)), iris[0], 7, 1.) is None


def test_closed_eye_and_invalid_geometry_never_publish_pupil():
    patch, lids, iris = synthetic_eye(2)
    closed = describe_eye(patch, lids, iris, np.eye(2, 3))
    assert closed["openness"] < .15
    assert closed["iris_px"] is closed["pupil_px"] is None
    lids[8] = np.nan
    assert describe_eye(patch, lids, iris, np.eye(2, 3)) is None


@pytest.mark.parametrize("values,status", [
    ([.07,.10],"eyes_closed"), ([.35,.05],"eyes_uncertain"), (None,"eyes_uncertain")
])
def test_closure_skips_gaze_network(monkeypatch, values, status):
    detector = OpenVINOGazeEstimator()
    monkeypatch.setattr(detector, "prepare", lambda: None)
    eyes = [{"openness": value} for value in values] if values else None
    detector.iris = SimpleNamespace(predict=lambda *args: eyes)
    def infer(key, inputs):
        if key == "face":
            return {"detection_out": np.array([[0, 1, .99, .15, .15, .85, .85]])}
        if key == "landmarks":
            points = np.zeros((35, 2))
            points[:4] = [[.25,.4],[.35,.4],[.6,.4],[.7,.4]]
            return {"align_fc3": points}
        assert key == "head_pose"
        return {f"angle_{suffix}_fc":np.zeros(1) for suffix in "ypr"}
    monkeypatch.setattr(detector,"_infer",infer)
    frame = np.random.default_rng(4).integers(30, 220, (300,300,3), np.uint8)
    face, = detector.detect(frame)
    assert face["gaze_status"] == status and face["gaze_angles_deg"] is None


def test_scene_converts_eye_positions_to_full_frame():
    detector = SimpleNamespace(detect=lambda frame: [
        {"box_px":[35,35,90,90],"eyes":[{"iris_px":[55,66],"pupil_px":None}]}
    ])
    face = face_estimate(detector, np.zeros((300,300,3)), [100,100,200,200])
    assert face["eyes"] == [{"iris_px":[120,131],"pupil_px":None}]


def test_evaluation_assets_fail_closed(tmp_path):
    bad = tmp_path / FILE
    bad.write_bytes(b"unknown")
    with pytest.raises(WeightsRejected, match="hash mismatch"):
        IrisEstimator(None, bad)
    with pytest.raises(WeightsRejected, match="not cleared"):
        verify_weight("mediapipe-iris-landmark", bad)
    with pytest.raises(WeightsRejected, match="not cleared"):
        verify_weight("yakhyo-mobileone-s0", bad)
    settings, _ = load_settings({"SIGHTLINE_IRIS": "0"})
    assert not settings.evaluate_iris
    assert not OpenVINOGazeEstimator(tmp_path).iris_enabled


def test_iris_model_two_eye_inference():
    path = default_model_dir() / FILE
    if not path.is_file():
        pytest.skip("Optional iris model absent")
    from openvino import Core
    model = IrisEstimator(Core(), path)
    blank = np.zeros((300,300,3), np.uint8)
    output = model.predict(blank, np.array([[70,110],[110,110],[170,110],[210,110]],float))
    assert output is None or len(output) == 2
    assert model.predict(blank, np.ones((4,2))) is None
