import json, time
import hashlib
from pathlib import Path
import jsonschema, numpy as np, pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from sightline import constants as C
from sightline.api import auth as A
from sightline.api.server import create_app, Settings
from sightline.pipeline.engine import SightLinePipeline
from sightline.pipeline.scenarios import AttentionScene
from sightline.core.degradation import DegradationGovernor
from sightline.privacy.audit import verify_chain

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "sightline/api/schema.json").read_text())
ADULT = {"policy_tag": "dpdp_adult_notice", "consent_ref_id": None, "age_context_minor": False}


def pipe(sc, ctx=ADULT, gov=None, **k):
    return SightLinePipeline("t", sc.K, (1920, 1080), ctx, gov, **k)


# ------------------------------------------------------------------ engine
def test_every_frame_validates_against_schema_v2():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    sc = AttentionScene(blink_every_s=1.0); p = pipe(sc)
    for f in sc.frames():
        jsonschema.validate(p.process(f), SCHEMA)


def test_blink_count_increases_once_per_detected_blink():
    scene = AttentionScene(blink_every_s=1.0, n_targets=1)
    pipeline = pipe(scene)
    counts = [pipeline.process(frame)["subjects"][0]["blink_count"] for frame in scene.frames()]
    assert counts == sorted(counts)
    assert counts[-1] >= 1


def test_synthetic_depth_map_skips_subject_on_camera_plane():
    scene = AttentionScene()
    assert np.all(np.isfinite(scene.depth))
    assert np.all(scene.depth > 0)


def test_schema_rejects_minor_without_consent_ref_and_bad_zone():
    sc = AttentionScene(n_targets=1); p = pipe(sc); frame = next(iter(sc.frames())); out = p.process(frame)
    bad = json.loads(json.dumps(out)); bad["consent_context"] = {"policy_tag": "x", "consent_ref_id": None, "age_context_minor": True}
    with pytest.raises(jsonschema.ValidationError): jsonschema.validate(bad, SCHEMA)
    bad = json.loads(json.dumps(out)); bad["subjects"][0]["hit"] = {**{k: None for k in ["target_person_id", "body_part_zone", "sub_zone", "depth_m", "hit_point_3d_m", "z_buffer_rank"]},
                                                                      "target_type": "human_capsule", "zone_id": "Z19", "fusion_score": 0.5, "confidence": 0.5}
    with pytest.raises(jsonschema.ValidationError): jsonschema.validate(bad, SCHEMA)


def test_gaze_vector_is_unit_norm_in_output():
    sc = AttentionScene(); p = pipe(sc)
    for f in sc.frames():
        v = p.process(f)["subjects"][0]["gaze_unit_vec_3d"]
        assert v is None or abs(np.linalg.norm(v) - 1) < 1e-3          # 4-dp rounding bound


def test_abstain_emits_null_hit_and_no_ray():
    sc = AttentionScene(n_targets=2); p = pipe(sc)
    for i, f in enumerate(sc.frames()):
        if 20 <= i < 40:
            f.subjects[0].conf = 0.05                                   # glare / occlusion
        out = p.process(f)["subjects"][0]
        if 22 <= i < 40:
            assert out["eye_state"] == "occluded_abstain" and out["hit"] is None and out["gaze_unit_vec_3d"] is None


def test_tiny_head_forces_abstain_never_fabricates():
    sc = AttentionScene(n_targets=1); p = pipe(sc)
    for f in sc.frames():
        f.subjects[0].face_width_px = 8.0
        out = p.process(f)["subjects"][0]
    assert out["eye_state"] == "occluded_abstain" and out["hit"] is None


def test_degradation_tier_is_advertised_and_cone_widens():
    sc = AttentionScene(n_targets=2); gov = DegradationGovernor(); p = pipe(sc, gov=gov)
    unc, levels = {}, {}
    for i, f in enumerate(sc.frames()):
        m = {"gpu_util_pct": 50, "temp_c": 60, "latency_ms": 70} if i < 15 else {"gpu_util_pct": 99, "temp_c": 60, "latency_ms": 120}
        out = p.process(f, m); levels[out["degradation_level"]] = 1; unc[out["degradation_level"]] = out["subjects"][0]["angular_uncertainty_deg"]
    assert "L0" in levels and "L4" in levels and unc["L4"] > 1.9 * unc["L0"]


def test_l4_head_box_fallback_only_reports_head_zone_and_skips_microzones():
    sc = AttentionScene(n_targets=3); gov = DegradationGovernor(); gov.tier = 4; p = pipe(sc, gov=gov)
    zones = set()
    for f in sc.frames():
        h = p.process(f, {"gpu_util_pct": 99, "temp_c": 60, "latency_ms": 120})["subjects"][0]["hit"]
        if h and h["zone_id"]: zones.add(h["zone_id"])
    assert zones <= {"Z01"}


def test_cone_gating_parses_fewer_bodies_when_looking_away():
    sc = AttentionScene(n_targets=1); p = pipe(sc); f = next(iter(sc.frames()))
    p.process(f); toward = p.last_stats["bodies_parsed"]
    f.subjects[0].gaze_raw = np.array([1.0, 0.0, 0.05]) / np.linalg.norm([1.0, 0.0, 0.05])     # looking sideways
    p2 = pipe(sc)
    for _ in range(6): p2.process(f); f.timestamp_ms += 33
    assert toward >= 1 and p2.last_stats["bodies_parsed"] == 0


def test_track_reset_event_after_out_of_frame():
    events = []; sc = AttentionScene(n_targets=2); p = pipe(sc, on_event=events.append)
    for i, f in enumerate(sc.frames()):
        f.subjects[0].detected = not (20 <= i < 50)
        p.process(f)
    assert any(e["type"] == "track_reset" for e in events)


def test_telemetry_contains_no_pixels_or_identity_fields():
    out = json.dumps(pipe(AttentionScene(n_targets=1)).process(next(iter(AttentionScene(n_targets=1).frames()))))
    for bad in ("image", "pixel", "embedding", "frame_data", "crop", "name"):
        assert bad not in out.lower().replace("coordinate_frame", "").replace("stream_id", "").replace("person_id", "")


# ------------------------------------------------------------------ API
SECRET = "unit-test-secret-" + "x" * 32


@pytest.fixture()
def client(tmp_path):
    posted = []
    app = create_app(Settings(jwt_secret=SECRET, webhook_secret="w" * 32, audit_path=str(tmp_path / "audit.jsonl"), frame_interval_s=0.001, enable_synthetic_tools=True), post_fn=lambda u, b, h: posted.append((u, b, h)) or 200)
    with TestClient(app) as c:
        c.posted = posted; c.audit_path = tmp_path / "audit.jsonl"; c.app_ctx = app.state.ctx
        yield c


def tok(scopes, sub="u1"): return A.issue(SECRET, sub, scopes)
ADMIN = lambda: {"Authorization": "Bearer " + tok(["admin"], "admin1")}
READER = lambda: {"Authorization": "Bearer " + tok(["stream:read"], "viewer1")}
GOOD_CAL = {"stream_id": "cam1", "image_size": [1920, 1080], "K": [[1400, 0, 960], [0, 1400, 540], [0, 0, 1]], "reproj_error_px": 0.3}


class FakeWebcam:
    gaze_enabled = False
    mode = "face_presence_only"
    model_name = None
    inference_device = None

    def __init__(self):
        self.is_running = False
        self.last_error = None

    def start(self):
        self.is_running = True
        return True

    def stop(self):
        self.is_running = False

    def latest_frame(self):
        if not self.is_running:
            return None
        return {
            "schema_version": "sightline.webcam.v1",
            "frame_seq": 1,
            "capture_fps": 10.0,
            "processing_ms": 25.0,
            "capture_read_ms": 8.0,
            "encoding_ms": 2.0,
            "loop_ms": 36.0,
            "frame_size_px": [320, 240],
            "mode": "face_presence_only",
            "gaze_estimation": "not_available_without_gaze_models",
            "faces": [],
            "preview_jpeg_base64": "dGVzdA==",
        }


def test_auth_required_and_scopes_enforced(client):
    assert client.post("/v2/streams", json={"stream_id": "cam1"}).status_code == 401
    assert client.post("/v2/streams", json={"stream_id": "cam1"}, headers=READER()).status_code == 403
    assert client.post("/v2/streams", json={"stream_id": "cam1"}, headers={"Authorization": "Bearer x.y.z"}).status_code == 401
    expired = A.issue(SECRET, "u", ["admin"], ttl_s=-5)
    assert client.get("/v2/system/health", headers={"Authorization": "Bearer " + expired}).status_code == 401


def test_capabilities_report_simulator_only_gaze_pipeline(client):
    assert client.get("/v2/system/capabilities").status_code == 401
    response = client.get("/v2/system/capabilities", headers=READER())
    assert response.status_code == 200
    result = response.json()
    assert result["production_ready"] is False
    assert result["gaze_inference"]["status"] == "unavailable"
    assert result["stream_pipeline"] == {"status": "test_only", "enabled": True}
    assert result["webcam"]["status"] == "face_presence_only"
    assert result["webcam"]["gaze_estimation"] is False


def test_synthetic_tools_are_disabled_without_explicit_test_opt_in(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret="w" * 32,
            audit_path=str(tmp_path / "audit.jsonl"),
        )
    )
    with TestClient(app) as c:
        headers = ADMIN()
        caps = c.get("/v2/system/capabilities", headers=READER()).json()
        assert caps["stream_pipeline"] == {"status": "unavailable", "enabled": False}
        assert c.post("/v2/streams", json={"stream_id": "dev_cam"}, headers=headers).status_code == 404
        assert c.post(
            "/v2/batch/jobs",
            json={"source": "synthetic", "targets": 1},
            headers=headers,
        ).status_code == 404
        assert c.post(
            "/v2/consent",
            json={"ref_id": "cns_12345678", "stream_id": "dev_cam"},
            headers=headers,
        ).status_code == 404
        assert c.post(
            "/v2/calibration",
            json={**GOOD_CAL, "stream_id": "dev_cam"},
            headers=headers,
        ).status_code == 404


def test_production_rejects_synthetic_tool_configuration(tmp_path):
    with pytest.raises(ValueError, match="test-only"):
        create_app(
            Settings(
                jwt_secret=SECRET,
                webhook_secret="w" * 32,
                audit_path=str(tmp_path / "audit.jsonl"),
                environment="production",
                enable_synthetic_tools=True,
            )
        )


def test_production_rejects_synthetic_streams_batches_and_fake_calibration(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret="w" * 32,
            audit_path=str(tmp_path / "production-audit.jsonl"),
            environment="production",
        )
    )
    with TestClient(app) as production:
        headers = ADMIN()
        caps = production.get("/v2/system/capabilities", headers=READER()).json()
        assert caps["environment"] == "production"
        assert caps["stream_pipeline"]["enabled"] is False
        assert production.post("/v2/streams", json={"stream_id": "prod_cam"}, headers=headers).status_code == 503
        assert production.post(
            "/v2/batch/jobs",
            json={"source": "synthetic", "targets": 1},
            headers=headers,
        ).status_code == 503
        assert production.post("/v2/calibration", json=GOOD_CAL, headers=headers).status_code == 422
        assert production.post(
            "/v2/dev/degradation/prod_cam",
            json={"gpu_util_pct": 90, "temp_c": 80, "latency_ms": 100},
            headers=headers,
        ).status_code == 404


def test_revoked_token_rejected(client):
    t = A.issue(SECRET, "evil", ["admin"], jti="evil"); assert client.get("/v2/system/health", headers={"Authorization": "Bearer " + t}).status_code == 200
    client.app_ctx["auth"].revoked.add("evil")
    assert client.get("/v2/system/health", headers={"Authorization": "Bearer " + t}).status_code == 401


def test_stream_cannot_start_without_calibration_gate(client):
    h = ADMIN(); created = client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h)
    assert created.json()["mode"] == "synthetic_demo"
    assert created.json()["source"] == "synthetic"
    assert client.post("/v2/streams", json={"stream_id": "cam2", "source": "webcam"}, headers=h).status_code == 422
    assert client.post("/v2/streams/cam1/start", headers=h).status_code == 409
    bad = {**GOOD_CAL, "reproj_error_px": 0.7}; assert client.post("/v2/calibration", json=bad, headers=h).json()["unlocks_stream"] is False
    assert client.post("/v2/streams/cam1/start", headers=h).status_code == 409
    client.post("/v2/calibration", json=GOOD_CAL, headers=h)
    assert client.post("/v2/streams/cam1/start", headers=h).status_code == 200
    client.post("/v2/streams/cam1/stop", headers=h)


def test_minor_stream_blocked_until_consent_then_streams_frames_over_ws(client):
    h = ADMIN()
    client.post("/v2/streams", json={"stream_id": "cam1", "age_context_minor": True, "consent_ref_id": "cns_8839a1c2"}, headers=h)
    client.post("/v2/calibration", json=GOOD_CAL, headers=h)
    assert client.post("/v2/streams/cam1/start", headers=h).status_code == 403                       # no consent yet
    assert client.post("/v2/consent", json={"ref_id": "cns_8839a1c2", "stream_id": "cam1"}, headers=h).status_code == 201
    assert client.post("/v2/streams/cam1/start", headers=h).status_code == 200
    got = []
    with client.websocket_connect("/v2/streams/cam1/gaze", subprotocols=["bearer." + tok(["stream:read"])]) as ws:
        for _ in range(5):
            got.append(json.loads(ws.receive_text()))
    for g in got:
        jsonschema.validate(g, SCHEMA)
        assert g["consent_context"]["policy_tag"] == "dpdp_sec9_minor_verified" and g["consent_context"]["age_context_minor"] is True
    # revoking consent stops the stream
    client.delete("/v2/consent/cns_8839a1c2", headers=h)
    assert client.app_ctx["state"]["streams"]["cam1"]["state"] == "stopped"


def test_ws_rejects_missing_or_underscoped_token(client):
    h = ADMIN(); client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h)
    for sub in ([], ["bearer.garbage"], ["bearer." + tok(["nothing"])]):
        with pytest.raises(Exception):
            with client.websocket_connect("/v2/streams/cam1/gaze", subprotocols=sub) as ws:
                ws.receive_text()


def test_token_in_query_string_not_accepted_by_default(client):
    h = ADMIN(); client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h)
    with pytest.raises(Exception):
        with client.websocket_connect("/v2/streams/cam1/gaze?token=" + tok(["stream:read"])) as ws:
            ws.receive_text()


def test_webcam_routes_require_authorization(client):
    assert client.post("/v2/webcam/start").status_code == 401
    assert client.get("/v2/webcam/frame").status_code == 401


def test_webcam_pointer_calibration_requires_gaze_model_and_returns_mapping(client):
    webcam = FakeWebcam()
    client.app_ctx["state"]["webcam"] = webcam
    points = [
        {
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "target_x": target_x,
            "target_y": target_y,
        }
        for yaw, target_x in ((-15.0, 0.1), (0.0, 0.5), (15.0, 0.9))
        for pitch, target_y in ((-10.0, 0.1), (0.0, 0.5), (10.0, 0.9))
    ]

    assert client.post("/v2/webcam/calibration", json={"points": points}).status_code == 401
    assert client.post(
        "/v2/webcam/calibration", json={"points": points}, headers=ADMIN()
    ).status_code == 409

    webcam.gaze_enabled = True
    response = client.post(
        "/v2/webcam/calibration", json={"points": points}, headers=ADMIN()
    )
    assert response.status_code == 200
    assert len(response.json()["coefficients_xy"]) == 2

    five_points = [
        {"yaw_deg": yaw, "pitch_deg": pitch, "target_x": target_x, "target_y": target_y}
        for yaw, pitch, target_x, target_y in (
            (-20.0, -15.0, 0.1, 0.1),
            (20.0, -15.0, 0.9, 0.1),
            (0.0, 0.0, 0.5, 0.5),
            (-20.0, 15.0, 0.1, 0.9),
            (20.0, 15.0, 0.9, 0.9),
        )
    ]
    linear_response = client.post(
        "/v2/webcam/calibration",
        json={"points": five_points, "model_type": "linear"},
        headers=ADMIN(),
    )
    assert linear_response.status_code == 200
    assert linear_response.json()["model_type"] == "linear"
    assert len(linear_response.json()["coefficients_xy"][0]) == 3
    actions = [json.loads(line)["action"] for line in client.audit_path.read_text().splitlines()]
    assert actions == ["webcam.gaze_calibration", "webcam.gaze_calibration"]


def test_obs_overlay_is_local_scoped_and_streams_only_normalized_pointer(client):
    webcam = FakeWebcam()
    webcam.gaze_enabled = True
    client.app_ctx["state"]["webcam"] = webcam
    assert client.post("/v2/webcam/obs-overlay").status_code == 401
    assert client.post(
        "/v2/webcam/obs-overlay", headers={**ADMIN(), "Host": "attacker.example"}
    ).status_code == 403
    response = client.post("/v2/webcam/obs-overlay", headers=ADMIN())
    assert response.status_code == 200
    overlay = response.json()
    assert overlay["expires_in_s"] == 600
    assert "/overlay?key=" in overlay["url"]

    key = hashlib.sha256(overlay["code"].encode()).hexdigest()
    room = client.app_ctx["state"]["overlay_rooms"][key]
    assert overlay["code"] not in client.app_ctx["state"]["overlay_rooms"]
    assert room["owner"] == "admin1"

    with client.websocket_connect(
        "/v2/live/obs-overlay/view?key=" + overlay["code"]
    ) as viewer:
        assert viewer.receive_json() == {"ready": True}
        assert viewer.receive_json() == {"type": "hidden"}
        with client.websocket_connect(
            "/v2/live/obs-overlay/control",
            subprotocols=["sightline.v1", "bearer." + tok(["stream:write"], "admin1")],
        ) as control:
            control.send_json({"code": overlay["code"]})
            assert control.receive_json() == {"ready": True}
            control.send_json({"type": "ping"})
            control.send_json({"type": "point", "x": 0.25, "y": 0.75})
            assert viewer.receive_json() == {"type": "point", "x": 0.25, "y": 0.75}
            control.send_json({"type": "point", "x": 2, "y": 0.5})
            with pytest.raises(WebSocketDisconnect):
                control.receive_json()
        assert viewer.receive_json() == {"type": "hidden"}
        with pytest.raises(WebSocketDisconnect):
            viewer.receive_json()

    assert client.get("/overlay").status_code == 200


def test_webcam_start_frame_and_stop(client):
    webcam = FakeWebcam()
    client.app_ctx["state"]["webcam"] = webcam
    assert client.get("/v2/webcam/frame", headers=READER()).status_code == 409
    assert client.post("/v2/webcam/start", headers=ADMIN()).json()["state"] == "running"
    assert client.get("/v2/webcam/frame", headers=READER()).status_code == 403
    response = client.get("/v2/webcam/frame", headers=ADMIN())
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert result["mode"] == "face_presence_only"
    assert result["gaze_estimation"] == "not_available_without_gaze_models"
    assert result["frame_seq"] == 1
    assert "person_id" not in json.dumps(result)
    assert client.post("/v2/webcam/stop", headers=ADMIN()).json()["state"] == "stopped"
    assert client.get("/v2/webcam/frame", headers=READER()).status_code == 409
    actions = [json.loads(line)["action"] for line in client.audit_path.read_text().splitlines()]
    assert actions == ["webcam.start", "webcam.stop"]


def test_audit_trail_records_actions_and_verifies_then_detects_tamper(client):
    h = ADMIN()
    client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h); client.post("/v2/calibration", json=GOOD_CAL, headers=h)
    client.post("/v2/streams/cam1/start", headers=h); client.post("/v2/streams/cam1/stop", headers=h)
    v = client.get("/v2/privacy/audit/verify", headers=h).json()
    assert v["ok"] and v["entries"] >= 4
    actions = [json.loads(l)["action"] for l in client.audit_path.read_text().splitlines()]
    assert {"stream.create", "calibration.upload", "stream.start", "stream.stop"} <= set(actions)
    L = client.audit_path.read_text().splitlines(); r = json.loads(L[1]); r["actor"] = "x"; L[1] = json.dumps(r, sort_keys=True)
    client.audit_path.write_text("\n".join(L) + "\n")
    assert client.get("/v2/privacy/audit/verify", headers=h).json()["ok"] is False


def test_tier_simulator_drives_degradation_and_is_audited(client):
    h = ADMIN(); client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h); client.post("/v2/calibration", json=GOOD_CAL, headers=h)
    client.post("/v2/dev/degradation/cam1", json={"gpu_util_pct": 99, "temp_c": 90, "latency_ms": 150}, headers=h)
    client.post("/v2/streams/cam1/start", headers=h)
    with client.websocket_connect("/v2/streams/cam1/gaze", subprotocols=["bearer." + tok(["stream:read"])]) as ws:
        lv = [json.loads(ws.receive_text())["degradation_level"] for _ in range(6)]
    client.post("/v2/streams/cam1/stop", headers=h)
    assert lv[-1] == "L4"
    assert any(json.loads(l)["action"] == "degradation.transition" for l in client.audit_path.read_text().splitlines())


def test_webhook_bench_rotation_and_https_only(client):
    h = ADMIN()
    assert client.post("/v2/webhooks", json={"url": "http://insecure"}, headers=h).status_code == 422
    r = client.post("/v2/webhooks/test", json={"type": "ping"}, headers=h).json(); assert r["verifies"] is True
    client.post("/v2/webhooks/rotate", headers=h)
    assert client.post("/v2/webhooks/test", json={"type": "ping"}, headers=h).json()["verifies"] is True


def test_batch_synthetic_ok_and_real_video_refused_rather_than_written_to_disk(client):
    h = ADMIN()
    r = client.post("/v2/batch/jobs", json={"source": "synthetic", "targets": 2}, headers=h); assert r.status_code == 202
    j = client.get("/v2/batch/jobs/" + r.json()["job_id"], headers=h).json(); assert j["frames"] > 30
    assert client.post("/v2/batch/jobs", content=b"\x00\x00\x00\x18ftypmp42", headers={**h, "content-type": "video/mp4"}).status_code == 501


def test_attestation_and_dashboard_served(client):
    a = client.get("/v2/privacy/attestation", headers=READER()).json()
    assert a["raw_frames_persisted"] is False and a["alert_snapshots_enabled"] is False
    assert "SIGHTLINE" in client.get("/").text


def test_no_video_or_image_files_written_during_run(client, tmp_path):
    h = ADMIN(); client.post("/v2/streams", json={"stream_id": "cam1"}, headers=h); client.post("/v2/calibration", json=GOOD_CAL, headers=h)
    client.post("/v2/streams/cam1/start", headers=h)
    with client.websocket_connect("/v2/streams/cam1/gaze", subprotocols=["bearer." + tok(["stream:read"])]) as ws:
        [ws.receive_text() for _ in range(20)]
    client.post("/v2/streams/cam1/stop", headers=h)
    bad = [p for p in tmp_path.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".bmp", ".raw", ".yuv", ".npy"}]
    assert bad == []
