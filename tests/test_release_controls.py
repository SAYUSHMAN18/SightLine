import json
import struct
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sightline.api.auth import Authenticator, AuthError, issue
from sightline.api.live import decode_frame
from sightline.api.server import Settings, create_app
from sightline.perception.openvino_gaze import OpenVINOGazeEstimator
from sightline.privacy.audit import AuditLog, verify_chain

SECRET = "test-admin-" * 4
ADMIN = issue(SECRET, "admin", ["admin"], ttl_s=10 * 365 * 24 * 60 * 60)
HEADERS = {"authorization": "Bearer " + ADMIN}
PACKET = struct.pack(">HH", 32, 32) + bytes([1, 2, 3, 255]) * 1024


def application(tmp_path, **options):
    options.setdefault("enable_synthetic_tools", options.get("environment", "development") != "production")
    return create_app(
        Settings(
            jwt_secret=SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            webhook_secret="w" * 40,
            frame_interval_s=0.005,
            **options,
        )
    )


def test_auth_claims_and_expiry_boundary():
    for token in (
        issue(SECRET, "a", ["admin"], ttl_s=10, now=100),
        issue(SECRET, "", ["admin"], now=100),
        issue(SECRET, "a", [1], now=100),
    ):
        with pytest.raises(AuthError):
            Authenticator(SECRET).verify(token, "stream:read", now=110)


def test_rejects_unbounded_pixels_and_correctly_decodes_rgba():
    assert decode_frame(PACKET)[0, 0].tolist() == [3, 2, 1]
    for packet in (None, b"", PACKET[:-1], b"\xff" * 4, PACKET + b"\x00"):
        with pytest.raises(ValueError):
            decode_frame(packet)


def test_live_requires_adult_notice_and_both_scopes(tmp_path):
    with TestClient(application(tmp_path)) as client:
        for scopes in (["stream:read"], ["stream:write"]):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(
                    "/v2/live/gaze", subprotocols=["bearer." + issue(SECRET, "user", scopes)]
                ):
                    pass
        with client.websocket_connect("/v2/live/gaze", headers=HEADERS) as ws:
            ws.send_json({"source": "camera", "adult_notice": False})
            with pytest.raises(WebSocketDisconnect) as caught:
                ws.receive_json()
            assert caught.value.code == 4403


def test_detail_mode_rejects_unavailable_or_non_boolean(tmp_path):
    with TestClient(application(tmp_path)) as client:
        for value in (True, "false", 0):
            with client.websocket_connect("/v2/live/gaze", headers=HEADERS) as ws:
                ws.send_json({"source": "video", "adult_notice": True, "eye_detail": value})
                with pytest.raises(WebSocketDisconnect) as exc:
                    ws.receive_json()
                assert exc.value.code == 4403


def test_live_metadata_only_and_immediate_revoke(tmp_path):
    app = application(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect(
            "/v2/live/gaze", subprotocols=["sightline.v1", "bearer." + ADMIN]
        ) as ws:
            assert ws.accepted_subprotocol == "sightline.v1"
            ws.send_json({"source": "video", "adult_notice": True})
            assert ws.receive_json()["ready"]
            ws.send_bytes(PACKET)
            result = ws.receive_json()
            assert result["faces"] == [] and result["source"] == "video"
            assert "preview" not in json.dumps(result)
            app.state.ctx["auth"].revoked.add(app.state.ctx["auth"].verify(ADMIN)["jti"])
            ws.send_bytes(PACKET)
            with pytest.raises(WebSocketDisconnect) as caught:
                ws.receive_json()
            assert caught.value.code == 4401
    assert [p.name for p in tmp_path.iterdir()] == ["audit.jsonl"]
    assert verify_chain(tmp_path / "audit.jsonl").entries == 2


def test_ambiguous_face_abstains_before_eye_inference(monkeypatch):
    model = OpenVINOGazeEstimator()
    monkeypatch.setattr(model, "prepare", lambda: None)
    detections = np.array([[0, 1, 0.95, 0.1, 0.15, 0.4, 0.55], [0, 1, 0.8, 0.55, 0.2, 0.85, 0.7]])
    monkeypatch.setattr(model, "_infer", lambda *args: {"detection_out": detections})
    results = model.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(results) == 2 and all(r["gaze_status"] == "multiple_faces" for r in results)


def test_production_default_does_not_open_host_camera_or_live_input(tmp_path):
    with TestClient(application(tmp_path, environment="production")) as c:
        assert c.get("/readyz").json()["live_input"] is False
        assert c.post("/v2/webcam/start", headers=HEADERS).status_code == 403
        assert c.get("/v2/webcam/frame", headers=HEADERS).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/v2/live/gaze", headers=HEADERS):
                pass
        assert c.get("/").headers["cache-control"] == "no-store"
    with pytest.raises(ValueError):
        application(tmp_path, environment="production", enable_live=True)


def test_production_rejects_unverified_parental_consent(tmp_path):
    app = application(tmp_path, environment="production")
    with TestClient(app, headers=HEADERS) as client:
        response = client.post(
            "/v2/consent",
            json={"ref_id": "cns_12345678", "stream_id": "minor-stream"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "verifiable parental consent provider is not configured"


def test_malformed_or_missing_audit_is_detected(tmp_path):
    path = tmp_path / "a.jsonl"
    audit = AuditLog(path)
    audit.append("u", "test")
    head = audit.head
    path.unlink()
    assert not audit.ready() and not verify_chain(path, head, 1).ok
    with pytest.raises(OSError):
        audit.append("u", "test")
    for bad in (b"{}\n", b"null\n", b"\xff\n", b"{"):
        path.write_bytes(bad)
        assert not verify_chain(path).ok
        with pytest.raises(ValueError):
            AuditLog(path)


def test_payload_limits_and_webhook_policy(tmp_path):
    with TestClient(application(tmp_path, webhook_hosts=("events.example.org",)), headers=HEADERS) as c:
        for url in (
            "https://localhost",
            "https://events.example.org:443@other.example.org",
            "https://events.example.org:8443",
            "https://events.example.org/#fragment",
        ):
            assert c.post("/v2/webhooks", json={"url": url}).status_code == 422
        assert c.post("/v2/webhooks", json={"url": "https://events.example.org/test"}).status_code == 201
        for spec in ([], {}, {"source": "synthetic", "targets": 0}, {"source": "synthetic", "seed": "bad"}):
            assert c.post("/v2/batch/jobs", json=spec).status_code == 422
        assert c.post("/v2/batch/jobs", content=b"x" * 1048577).status_code == 413
        for bad in (
            {"K": [[1]], "reproj_error_px": 0},
            {"obj_points": [[[1, 2]]], "img_points": [[]]},
            {"K": np.eye(3).tolist(), "reproj_error_px": -1},
        ):
            assert (
                c.post(
                    "/v2/calibration", json=dict(bad, stream_id="cam", image_size=[640, 480])
                ).status_code
                == 422
            )


def test_consent_expiry_stops_stream_and_ends_subscription(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sightline.privacy import consent

    # Move only the consent clock so this test is independent of frame throughput.
    expiry = time.time() + 60
    app = application(tmp_path)
    with TestClient(app, headers=HEADERS) as client:
        ref = "cns_12345678"
        cfg = {"stream_id": "cam", "age_context_minor": True, "consent_ref_id": ref}
        assert client.post("/v2/streams", json=cfg).status_code == 201
        cal = {
            "stream_id": "cam",
            "K": np.eye(3).tolist(),
            "image_size": [640, 480],
            "reproj_error_px": 0.2,
        }
        assert client.post("/v2/calibration", json=cal).status_code == 200
        body = {"ref_id": ref, "stream_id": "cam", "expires_at": expiry}
        assert client.post("/v2/consent", json=body).status_code == 201
        assert client.post("/v2/consent", json=body).status_code == 422
        assert client.post("/v2/streams/cam/start").status_code == 200
        with client.websocket_connect("/v2/streams/cam/gaze", headers=HEADERS) as ws:
            assert ws.receive_json()["consent_context"]["age_context_minor"]
            assert client.post("/v2/calibration", json=cal).status_code == 409
            monkeypatch.setattr(consent, "time", SimpleNamespace(time=lambda: expiry + 1))
            with pytest.raises(WebSocketDisconnect):
                for _ in range(500):
                    ws.receive_json()
        time.sleep(0.1)
        assert client.get("/v2/system/health").json()["streams"]["cam"]["state"] == "stopped"
        assert not app.state.ctx["state"]["tasks"]


def test_production_model_bundle_when_supplied(tmp_path, monkeypatch):
    from pathlib import Path

    model_dir = Path(__file__).resolve().parents[1] / "models" / "openvino"
    if not model_dir.exists():
        pytest.skip("requires the optional pinned OpenVINO bundle")
    monkeypatch.setenv("SIGHTLINE_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SIGHTLINE_OPENVINO_DEVICE", "CPU")
    app = application(
        tmp_path, environment="production", enable_live=True, openvino_model_dir=str(model_dir)
    )
    with TestClient(app, headers=HEADERS) as c:
        assert c.get("/readyz").json()["live_input"]
        with c.websocket_connect("/v2/live/gaze", headers=HEADERS) as ws:
            ws.send_json({"source": "camera", "adult_notice": True})
            assert ws.receive_json()["device"] == "CPU"
            ws.send_bytes(PACKET)
            result = ws.receive_json()
            assert result["mode"] == "openvino_gaze_experimental" and not result["faces"]
        assert c.get("/v2/system/health").json()["live_frames"] == 1


def test_rotation_retirement_and_prune_are_admin_only(tmp_path):
    read = {"authorization": "Bearer " + issue(SECRET, "user", ["stream:read"])}
    with TestClient(application(tmp_path), headers=HEADERS) as c:
        for url in ("/v2/webhooks/retire", "/v2/privacy/audit/prune"):
            assert c.post(url, headers=read).status_code == 403
        assert c.post("/v2/webhooks/rotate").status_code == 200
        assert c.post("/v2/webhooks/retire").status_code == 200
        assert c.post("/v2/privacy/audit/prune").json() == {"removed": 0}
        assert c.get("/v2/privacy/audit/verify").json()["ok"]


def test_live_invalid_binary_input_closes_and_releases_slot(tmp_path):
    app = application(tmp_path)
    with TestClient(app, headers=HEADERS) as client:
        for _ in range(3):
            with client.websocket_connect("/v2/live/gaze", headers=HEADERS) as ws:
                ws.send_json({"source": "camera", "adult_notice": True})
                assert ws.receive_json()["ready"]
                ws.send_bytes(PACKET[:-1])
                with pytest.raises(WebSocketDisconnect) as caught:
                    ws.receive_json()
                assert caught.value.code == 4400
        assert client.get("/v2/system/health").json()["live_sessions"] == 0
