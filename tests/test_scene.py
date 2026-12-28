import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app
from sightline.perception.board import BoardCapture, printable_board
from sightline.perception.glue import sample_depth
from sightline.perception.scene_models import COMPONENTS, SCENE_LOCK, verified_paths
from sightline.perception.scene_session import eye_output, head_region, peak
from sightline.perception.video import sample_clip
from sightline.perception.weights import MANIFEST, WeightsRejected

ROOT = Path(__file__).parents[1]
SECRET = "test-key" * 6
AUTH = {
    "Authorization": "Bearer "
    + issue(SECRET, "operator", ["admin"], ttl_s=10 * 365 * 24 * 60 * 60)
}


def config(tmp_path, **extra):
    extra.setdefault("enable_synthetic_tools", extra.get("environment", "development") != "production")
    return Settings(
        jwt_secret=SECRET, webhook_secret="z" * 48, audit_path=str(tmp_path / "log.jsonl"), **extra
    )


def test_scene_lock_and_required_clearance(tmp_path):
    lock = json.loads(SCENE_LOCK.read_text())
    weights = {w["name"]: w for w in json.loads(MANIFEST.read_text())["weights"]}
    assert {e["model"] for e in lock} == set(COMPONENTS)
    for item in lock:
        if not item["file"].endswith(".json"):
            assert item["sha256"] == weights[item["model"]]["sha256"]
            assert not weights[item["model"]]["audit_cleared"]
    with pytest.raises(ValueError):
        create_app(config(tmp_path, environment="production", scene_dir="models"))
    with pytest.raises(FileNotFoundError):
        verified_paths(tmp_path)
    item = lock[0]
    path = tmp_path / item["file"]
    path.parent.mkdir()
    path.write_bytes(b"invalid")
    with pytest.raises(WeightsRejected):
        verified_paths(tmp_path, production=False)


def test_scene_socket_cannot_silently_fall_back(tmp_path):
    with TestClient(create_app(config(tmp_path))) as c:
        for mode in ("scene", "calibrated", "other"):
            with c.websocket_connect("/v2/live/gaze", headers=AUTH) as ws:
                ws.send_json({"source": "camera", "analysis": mode, "adult_notice": True})
                with pytest.raises(WebSocketDisconnect):
                    ws.receive_json()


def test_board_avoids_duplicated_views_and_rejects_changed_size():
    src = cv2.imdecode(np.frombuffer(printable_board(), np.uint8), 1)
    capture = BoardCapture()
    frame = cv2.resize(src, (580, 430))
    assert capture.update(frame)["views"] == 1
    assert capture.update(frame)["views"] == 1
    assert not capture.result
    with pytest.raises(ValueError):
        capture.update(frame[:300])


def test_charuco_rendered_projective_views_unlock():
    src = cv2.imdecode(np.frombuffer(printable_board(), np.uint8), 1)
    sh, sw = src.shape[:2]
    source = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    object_points = np.array(
        [[-0.116, -0.086, 0], [0.116, -0.086, 0], [0.116, 0.086, 0], [-0.116, 0.086, 0]]
    )
    K = np.array([[640.0, 0, 320], [0, 640.0, 240], [0, 0, 1]])
    capture = BoardCapture()
    for i in range(16):
        points, _ = cv2.projectPoints(
            object_points,
            np.array([0.34 * np.sin(i), 0.28 * np.cos(i), 0.07 * i]),
            np.array([0.055 * np.sin(i * 1.8), 0.04 * np.cos(i * 1.6), 0.45 + 0.03 * np.sin(i)]),
            K,
            None,
        )
        H = cv2.getPerspectiveTransform(source, np.float32(points.reshape(4, 2)))
        frame = cv2.warpPerspective(src, H, (640, 480), borderValue=(255, 255, 255))
        if capture.update(frame)["ready"]:
            break
    assert capture.result and capture.result["reproj_error_px"] < 0.5
    assert abs(capture.result["K"][0][0] - 640) < 50


def test_scene_abstention_and_coordinates():
    assert head_region(np.zeros((133, 2)), np.ones(133), (320, 240)) is None
    assert np.isnan(sample_depth(np.ones((20, 20)), (-45, 20), (200, 200)))
    assert eye_output(None).conf == 0
    ray = eye_output(
        {"gaze_status": "estimated", "gaze_vector_model_xyz": [0.0, 0.6, -0.8], "detection_confidence": 0.8}
    )
    assert np.allclose(ray.ray_cam, [0, -0.6, -0.8])
    target = np.zeros((64, 64))
    target[12, 5] = 1
    assert peak(target, 0.4) is None
    assert peak(target, 0.9) == [5.5 / 64, 12.5 / 64]


def clip():
    av = pytest.importorskip("av")
    dest = io.BytesIO()
    with av.open(dest, "w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=5)
        stream.width = 128
        stream.height = 96
        stream.pix_fmt = "yuv420p"
        for i in range(11):
            frame = av.VideoFrame.from_ndarray(np.full((96, 128, 3), i, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return dest.getvalue()


def test_real_mp4_sampling_stays_in_memory_and_aborts():
    class Processor:
        def detect(self, im):
            assert im.shape == (96, 128, 3)
            return []

    data = clip()
    rows = sample_clip(data, Processor(), lambda: True)
    assert [r["timestamp_ms"] for r in rows] == [0, 1000, 2000]
    with pytest.raises(PermissionError):
        sample_clip(data, Processor(), lambda: False)
    with pytest.raises(ValueError):
        sample_clip(data[:20], Processor(), lambda: True)


def test_opt_in_mp4_endpoint_and_purge(tmp_path, monkeypatch):
    data = clip()
    models = ROOT / "models/openvino"
    if not models.exists():
        pytest.skip("OpenVINO bundle not supplied")
    monkeypatch.setenv("SIGHTLINE_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SIGHTLINE_OPENVINO_DEVICE", "CPU")
    app = create_app(
        config(
            tmp_path,
            openvino_model_dir=str(models),
            environment="production",
            enable_live=True,
            enable_video_batch=True,
        )
    )
    with TestClient(app, headers=AUTH) as client:
        url = "/v2/batch/jobs"
        h = {"content-type": "video/mp4"}
        assert client.post(url, headers=h, content=data).status_code == 403
        h["x-sightline-adult-notice"] = "confirmed"
        response = client.post(url, headers=h, content=data)
        assert response.status_code == 202, response.text
        job = url + "/" + response.json()["job_id"]
        result = client.get(job).json()
        assert result["frames"] == 3 and result["source"] == "mp4_direction"
        assert client.delete(job).status_code == 200
        assert client.get(job).status_code == 404
    assert not list(tmp_path.rglob("*.mp4"))


def test_eye_export_numerics_and_license_gate(tmp_path):
    from sightline.perception.eye_exports import ExportedEye, decode

    settings = config(tmp_path, scene_dir="models/scene", scene_eye="yakhyo-mobileone-s0")
    assert settings.scene_eye == "yakhyo-mobileone-s0"
    logits = np.full(90, -100.0)
    logits[45] = 100
    result = decode("l2cs-net", {"yaw_logits": logits, "pitch_logits": logits})
    assert np.allclose(result["gaze_vector_model_xyz"], [0, 0, -1])
    result = decode("yakhyo-mobileone-s0", {"yaw": logits, "pitch": logits})
    assert np.allclose(result["gaze_vector_model_xyz"], [0, 0, -1])
    assert result["eye_model"] == "yakhyo-mobileone-s0"
    with pytest.raises(ValueError, match="90 finite angle logits"):
        decode("yakhyo-mobileone-s0", {"yaw": logits[:-1], "pitch": logits})
    result = decode("capstare", {"yaw_pitch_rad": np.array([np.pi / 4, 0])})
    assert np.allclose(result["gaze_vector_model_xyz"], [2**-0.5, 0, -(2**-0.5)])
    with pytest.raises(ValueError):
        decode("capstare", {"yaw_pitch_rad": [np.nan, 1.0]})
    for provider in ("capstare", "l2cs-net", "yakhyo-mobileone-s0"):
        with pytest.raises(WeightsRejected):
            ExportedEye(tmp_path, provider)


def test_production_blocks_uncleared_scene_before_loading():
    import os

    path = os.environ.get("SIGHTLINE_TEST_SCENE_DIR")
    if not path:
        pytest.skip("Requires the optional evaluation bundle")
    with pytest.raises(WeightsRejected, match="not cleared"):
        verified_paths(path, production=True)
    assert set(verified_paths(path, production=False)) == set(COMPONENTS)
