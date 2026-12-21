import json, math
from pathlib import Path
import cv2, numpy as np, pytest
from sightline.perception import glue, weights
from sightline.perception.tracker import VolatileTracker
from sightline.perception.backend import ModelBackend
from sightline.perception.simulated import SimulatedModels
from sightline.pipeline.scenarios import AttentionScene
from sightline.pipeline.engine import SightLinePipeline
from sightline.pipeline import synthetic as syn
from sightline.core import capsules as cp
from sightline.core.geometry import project, rot_y

K = syn.default_K()


# ---------------------------------------------------------------- glue
def test_lift_roundtrips_and_clamps_depth():
    kp, cf = syn.make_person((0.2, 0.1, 3.0)); uv = np.zeros((133, 2)); uv[cf > 0] = project(kp[cf > 0], K)
    depth = np.full((108, 192), 3.0)
    kp3, cf3 = glue.lift_keypoints(uv, cf, depth, K, (1920, 1080))
    ok = cf > 0
    assert np.allclose(kp3[ok][:, :2] / kp3[ok][:, 2:3], kp[ok][:, :2] / kp[ok][:, 2:3], atol=1e-6) and (cf3[ok] == 1).all()
    _, cf_far = glue.lift_keypoints(uv, cf, np.full((108, 192), 40.0), K, (1920, 1080)); assert cf_far.sum() == 0       # > 15 m
    _, cf_near = glue.lift_keypoints(uv, cf, np.full((108, 192), 0.1), K, (1920, 1080)); assert cf_near.sum() == 0      # < 0.3 m
    _, cf_nan = glue.lift_keypoints(uv, cf, np.full((108, 192), np.nan), K, (1920, 1080)); assert cf_nan.sum() == 0


def test_depth_sampling_is_robust_to_outlier_cells():
    d = np.full((20, 20), 2.0); d[10, 10] = 99.0
    assert glue.sample_depth(d, np.array([10.5 / 20 * 1920, 10.5 / 20 * 1080]), (1920, 1080)) == 2.0


def _eye(w=40, ear=0.3):
    p = np.array([[0, 0], [w / 3, -ear * w / 2], [2 * w / 3, -ear * w / 2], [w, 0], [2 * w / 3, ear * w / 2], [w / 3, ear * w / 2]], float)
    return p


def test_ear_open_vs_closed():
    face = np.zeros((68, 2)); face[36:42] = _eye(ear=0.30); face[42:48] = _eye(ear=0.30) + [100, 0]
    open_ = glue.ear_from_face68(face); face[36:42] = _eye(ear=0.05); face[42:48] = _eye(ear=0.05) + [100, 0]
    assert abs(open_ - 0.30) < 1e-6 and glue.ear_from_face68(face) < 0.06
    assert glue.ear_from_face68(face, np.zeros(68)) is None                     # unreliable landmarks => unobservable, not 'open'


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (25, 0), (-35, 0), (0, 20), (30, -15)])
def test_head_pose_from_landmarks(yaw, pitch):
    from sightline.perception.glue import _MODEL3D, _FACE_IDX
    R, _ = cv2.Rodrigues(np.array([math.radians(pitch), math.radians(yaw), 0.0]))
    pts3 = (R @ _MODEL3D.T).T + np.array([0.1, 0.0, 2.5])
    face = np.zeros((68, 2)); face[_FACE_IDX] = project(pts3, K)
    got = glue.head_pose_yaw_pitch_deg(face, K)
    assert got is not None and abs(abs(got[0]) - abs(yaw)) < 3.0 and abs(abs(got[1]) - abs(pitch)) < 3.0


def test_blur_score_orders_sharp_vs_blurred():
    rng = np.random.default_rng(0); sharp = rng.integers(0, 255, (80, 80), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert glue.blur_score(sharp) < 0.1 < glue.blur_score(blurred) and glue.blur_score(np.zeros((0, 0), np.uint8)) == 1.0


# ---------------------------------------------------------------- tracker (FR-04)
def box(x, y=100, w=80, h=200): return np.array([x, y, x + w, y + h], float)


def test_tracker_keeps_ids_through_crossover_and_expires():
    tr = VolatileTracker(); ev = []; tr.on_event = ev.append
    a, b = 100.0, 500.0; ids_seen = []
    for i in range(40):                                      # two people walking toward and past each other
        out = tr.update([box(a + 8 * i), box(b - 8 * i)], i * 33.0); ids_seen.append([pid for pid, _ in out])
    assert all(ids == [0, 1] for ids in ids_seen)           # no ID switch in a 2-person crossover
    tr.update([box(a + 8 * 40)], 40 * 33.0)
    for k in range(60): tr.update([box(a + 8 * 40)], (41 + k) * 33.0)
    assert any(e["type"] == "track_expired" and e["person_id"] == 1 for e in ev)


def test_ids_do_not_persist_across_sessions():
    tr = VolatileTracker(); tr.update([box(0)], 0.0); tr.reset_session()
    assert tr.update([box(300)], 10.0)[0][0] == 0 and len(tr.tracks) == 1


# ---------------------------------------------------------------- weights allowlist (Sec 10.2)
def _manifest(tmp_path, **ent):
    base = {"name": "depth-anything-v2-small", "license": "Apache-2.0", "sha256": "", "audit_required": True, "audit_cleared": False}
    base.update(ent); p = tmp_path / "m.json"; p.write_text(json.dumps({"weights": [base]})); return p


def test_weight_loader_refuses_unpinned_uncleared_mismatched_and_nc(tmp_path):
    f = tmp_path / "w.bin"; f.write_bytes(b"weights"); h = weights.sha256_file(f)
    with pytest.raises(weights.WeightsRejected, match="allowlist"): weights.verify_weight("nope", f, _manifest(tmp_path))
    with pytest.raises(weights.WeightsRejected, match="no pinned"): weights.verify_weight("depth-anything-v2-small", f, _manifest(tmp_path))
    with pytest.raises(weights.WeightsRejected, match="not cleared"): weights.verify_weight("depth-anything-v2-small", f, _manifest(tmp_path, sha256=h))
    with pytest.raises(weights.WeightsRejected, match="mismatch"): weights.verify_weight("depth-anything-v2-small", f, _manifest(tmp_path, sha256="0" * 64, audit_cleared=True))
    with pytest.raises(weights.WeightsRejected, match="non-commercial"): weights.verify_weight("depth-anything-v2-small", f, _manifest(tmp_path, sha256=h, audit_cleared=True, license="CC-BY-NC-4.0"))
    assert weights.verify_weight("depth-anything-v2-small", f, _manifest(tmp_path, sha256=h, audit_cleared=True)) == f


def test_shipped_manifest_rejects_everything_until_pinned(tmp_path):
    f = tmp_path / "w.bin"; f.write_bytes(b"x")
    for n in ("rf-detr-coco", "depth-anything-v2-small", "dwpose-wholebody"):
        with pytest.raises(weights.WeightsRejected): weights.verify_weight(n, f)


# ---------------------------------------------------------------- closed loop: 3D truth -> 2D models -> ModelBackend -> engine
def run_closed_loop(noise_px, seed=0, n_targets=6):
    sc = AttentionScene(layout="face_camera", noise_deg=1.0, seed=seed, n_targets=n_targets, blink_every_s=1.5)
    sim = SimulatedModels(sc, kp_noise_px=noise_px, seed=seed)
    be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose, stream_id="sim")
    pipe = SightLinePipeline("sim", sc.K, (1920, 1080), {"policy_tag": "x", "consent_ref_id": None, "age_context_minor": False})
    rows = []
    for f in sc.frames():
        rgb = sim.bind(f)
        obs = be.observe(rgb, f.timestamp_ms, f.frame_seq)
        out = pipe.process(obs)
        s = next(x for x in out["subjects"] if x["person_id"] == 0)
        rows.append((s, f.truth[0]))
    return rows


def test_closed_loop_reconstruction_reproduces_attention_targets():
    rows = run_closed_loop(0.5)
    fix = [(s, t) for s, t in rows if s["eye_state"] == "fixation" and s["hit"] and s["hit"]["zone_id"]]
    assert len(fix) > 100
    ok = sum(((s["hit"]["body_part_zone"] == t["zone_key"]) or (t["zone_key"] == "face" and s["hit"]["zone_id"] in ("Z01", "Z02")))
             and s["hit"]["target_person_id"] == 1 for s, t in fix)
    assert ok / len(fix) > 0.80, ok / len(fix)
    assert sum(1 for s, _ in rows if s["eye_state"] == "blink") > 0                 # EAR path works end to end


def test_closed_loop_is_degraded_gracefully_by_keypoint_noise():
    clean = run_closed_loop(0.5); noisy = run_closed_loop(6.0)
    acc = lambda rows: np.mean([s["hit"]["target_person_id"] == 1 for s, _ in rows if s["eye_state"] == "fixation" and s["hit"] and s["hit"]["zone_id"]] or [0])
    assert acc(noisy) > 0.5                                                          # still finds the right person
    assert all(s["hit"] is None or s["hit"]["target_type"] in ("human_capsule", "background") for s, _ in noisy)


def test_backend_never_touches_disk(monkeypatch):
    import builtins
    sc = AttentionScene(layout="face_camera", n_targets=1); sim = SimulatedModels(sc)
    be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose)
    f = next(iter(sc.frames())); rgb = sim.bind(f)
    def boom(*a, **k): raise AssertionError("disk access in perception path")
    monkeypatch.setattr(builtins, "open", boom); monkeypatch.setattr(cv2, "imwrite", boom); monkeypatch.setattr(np, "save", boom)
    be.observe(rgb, 0.0, 0)


def test_lost_person_is_reported_as_not_detected_then_dropped():
    sc = AttentionScene(layout="face_camera", n_targets=1); sim = SimulatedModels(sc)
    be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose)
    f = next(iter(sc.frames())); rgb = sim.bind(f); be.observe(rgb, 0.0, 0)
    full = be.det; be.det = lambda r: [d for i, d in enumerate(full(r)) if i != 0]            # subject 0 vanishes
    o1 = be.observe(rgb, 33.0, 1); assert any(s.person_id == 0 and not s.detected for s in o1.subjects)
    o2 = be.observe(rgb, 900.0, 2); assert not any(s.person_id == 0 for s in o2.subjects)


# ---------------------------------------------------------------- depth-aware association (R-05), smoothing, cone gating
def test_depth_disambiguates_perfectly_overlapping_boxes():
    """Two people cross so their boxes coincide for several frames; only depth tells them apart afterwards."""
    def run(use_depth):
        tr = VolatileTracker(); ids = []
        for i in range(31):
            x = abs(i - 15) * 10.0                               # box A: 150 -> 0 -> 150 ... cross point at i = 15
            xa, xb = 150 - 10 * i if i <= 15 else 10 * (i - 15), 10 * i if i <= 15 else 150 - 10 * (i - 15)
            boxes = [box(xa), box(xb)]; z = [1.4, 3.6] if use_depth else None
            out = tr.update(boxes, i * 33.0, z); ids.append([pid for pid, _ in out])
        return ids
    ids = run(True)
    assert all(x == [0, 1] for x in ids)                         # A keeps id 0, B keeps id 1 through the full overlap
    # sanity: the cross-depth hard limit refuses a 4 m jump even when boxes coincide
    tr = VolatileTracker(); tr.update([box(0)], 0.0, [1.0]); out = tr.update([box(0)], 33.0, [5.0])
    assert out[0][0] == 1                                        # new id, not a silent merge


def test_point_smoother_reduces_jitter_but_follows_motion():
    from sightline.perception.smoothing import PointSmoother
    rng = np.random.default_rng(0); sm = PointSmoother(1); errs_raw, errs_s = [], []
    for i in range(300):
        truth = np.array([[0.0, 0.0, 3.0]]); raw = truth + rng.normal(0, 0.02, (1, 3))
        o = sm.update(raw, np.ones(1), i / 30.0); (errs_raw if i > 30 else []).append(np.linalg.norm(raw - truth)); (errs_s if i > 30 else []).append(np.linalg.norm(o - truth))
    assert np.mean(errs_s) < 0.5 * np.mean(errs_raw)
    sm = PointSmoother(1)
    for i in range(90):                                          # walking at 1 m/s must be tracked with small lag
        t = i / 30.0; o = sm.update(np.array([[t, 0, 3.0]]), np.ones(1), t)
    assert abs(o[0, 0] - t) < 0.08
    sm.update(np.array([[0.0, 0, 3.0]]), np.zeros(1), t + 0.1)   # conf 0 => passthrough + state invalidated
    assert np.allclose(sm.update(np.array([[5.0, 0, 3.0]]), np.ones(1), t + 0.2)[0], [5.0, 0, 3.0])


def test_cone_gating_skips_pose_for_bodies_outside_every_gaze_cone():
    sc = AttentionScene(layout="face_camera", n_targets=2, seed=2); sim = SimulatedModels(sc)
    be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose)
    for i, f in enumerate(sc.frames()):
        be.observe(sim.bind(f), f.timestamp_ms, f.frame_seq)
        if i == 40: break
    ungated = SimulatedModels(sc, seed=2); be2 = ModelBackend(sc.K, (1920, 1080), ungated.detector, ungated.eye, ungated.gaze_target, ungated.depth, ungated.pose, gate_cone=False)
    for i, f in enumerate(sc.frames()):
        be2.observe(ungated.bind(f), f.timestamp_ms, f.frame_seq)
        if i == 40: break
    assert sim.pose_calls < ungated.pose_calls                   # the off-cone distractor was never parsed
    assert ungated.pose_calls == 3 * 41


def test_fallback_without_eye_landmarks_still_works():
    sc = AttentionScene(layout="face_camera", n_targets=2, seed=3); sim = SimulatedModels(sc, eye_landmarks=False)
    be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose)
    pipe = SightLinePipeline("sim", sc.K, (1920, 1080), {"policy_tag": "x", "consent_ref_id": None, "age_context_minor": False})
    fixes = 0
    for f in sc.frames():
        out = pipe.process(be.observe(sim.bind(f), f.timestamp_ms, f.frame_seq))
        s = next(x for x in out["subjects"] if x["person_id"] == 0)
        fixes += s["eye_state"] == "fixation" and bool(s["hit"] and s["hit"]["target_person_id"] == 1)
    assert fixes > 40


def test_smoothing_improves_fixation_yield_under_keypoint_noise():
    def yield_(smooth):
        sc = AttentionScene(layout="face_camera", seed=1, n_targets=4); sim = SimulatedModels(sc, kp_noise_px=6.0, seed=1)
        be = ModelBackend(sc.K, (1920, 1080), sim.detector, sim.eye, sim.gaze_target, sim.depth, sim.pose, smooth=smooth)
        pipe = SightLinePipeline("sim", sc.K, (1920, 1080), {"policy_tag": "x", "consent_ref_id": None, "age_context_minor": False}); n = 0
        for f in sc.frames():
            out = pipe.process(be.observe(sim.bind(f), f.timestamp_ms, f.frame_seq))
            s = next((x for x in out["subjects"] if x["person_id"] == 0), None)
            n += bool(s and s["eye_state"] == "fixation" and s["hit"] and s["hit"]["target_person_id"] == 1)
        return n
    assert yield_(True) > yield_(False)
