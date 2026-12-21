import math
import numpy as np
import pytest
from sightline import constants as C
from sightline.core import geometry as G
from sightline.core.one_euro import SphericalOneEuroFilter
from sightline.core.uncertainty import angular_uncertainty_deg
from sightline.core import capsules as cp
from sightline.core.raycast import fuse_subject, ray_capsule_hits, FusionParams
from sightline.core.triangulation import triangulate_rays
from sightline.pipeline import synthetic as syn

rng = np.random.default_rng(7)


# ---------- Eq 7.1 / 7.2 ------------------------------------------------------
def test_unit_norm_and_roundtrip():
    for yaw in np.linspace(-1.5, 1.5, 7):
        for pitch in np.linspace(-1.2, 1.2, 7):
            v = G.yaw_pitch_to_unit(yaw, pitch)
            assert abs(np.linalg.norm(v) - 1) < 1e-5           # FR-06: ||v|| = 1 +- 1e-5
            y2, p2 = G.unit_to_yaw_pitch(v)
            assert abs(y2 - yaw) < 1e-9 and abs(p2 - pitch) < 1e-9


def test_geodesic_stable_at_extremes():
    u = np.array([0, 0, 1.0])
    assert G.geodesic_angle(u, u) == 0.0
    assert abs(G.geodesic_angle(u, -u) - math.pi) < 1e-12
    tiny = G.normalize(np.array([1e-9, 0, 1.0]))
    assert abs(G.geodesic_angle(u, tiny) - 1e-9) < 1e-12


def test_miss_radius_matches_prd_table():
    # PRD Sec 7.2 table: 4 deg @ 3 m = 21.0 cm, 1 deg @ 0.5 m = 0.9 cm, 8 deg @ 5 m = 70.3 cm
    assert abs(G.miss_radius_m(3.0, 4.0) * 100 - 21.0) < 0.1
    assert abs(G.miss_radius_m(0.5, 1.0) * 100 - 0.9) < 0.05
    assert abs(G.miss_radius_m(5.0, 8.0) * 100 - 70.3) < 0.1


def test_appendix_a_direction_transform_preserves_norm_and_yaw_sign():
    v = G.yaw_pitch_to_unit(math.radians(20), math.radians(-10))
    R = G.rot_y(math.radians(30))
    assert abs(np.linalg.norm(G.cam_to_world_dir(v, R)) - 1) < 1e-12
    left = G.yaw_pitch_to_unit(math.radians(-30), 0)          # looking left => v_x negative (App. A check)
    assert left[0] < 0
    down = G.yaw_pitch_to_unit(0, math.radians(-30))          # pitch<0 => looking down => +v_y (RDF y is down)
    assert down[1] > 0


def test_unproject_project_roundtrip():
    K = syn.default_K()
    uv = np.array([[500.0, 300.0], [1500.0, 900.0]])
    p = G.unproject(uv, np.array([2.0, 5.0]), K)
    assert np.allclose(G.project(p, K), uv)
    assert np.allclose(p[:, 2], [2.0, 5.0])


# ---------- Spherical One Euro (FR-13) ---------------------------------------
def _rms_deg(vs, ref):
    return math.degrees(math.sqrt(np.mean([G.geodesic_angle(v, ref) ** 2 for v in vs])))


def test_static_fixation_jitter_below_gate():
    f = SphericalOneEuroFilter()
    truth = G.yaw_pitch_to_unit(math.radians(10), math.radians(-5))
    out = []
    for i in range(600):                                        # 20 s @ 30 fps
        noise = rng.normal(0, math.radians(1.2), 3) * 1.0
        out.append(f.step(truth + noise, i / 30.0))
    raw_rms = 1.2 * math.sqrt(2)
    assert _rms_deg(out[60:], truth) < C.GATE_JITTER_RMS_DEG
    assert _rms_deg(out[60:], truth) < raw_rms / 2


def test_no_gimbal_artifacts_at_pole():
    """Looking straight up/down (pitch +-90): scalar yaw/pitch filtering flips; S^2 filter must not."""
    f = SphericalOneEuroFilter()
    pole = np.array([0.0, -1.0, 0.0])
    prev, worst = None, 0.0
    for i in range(300):
        v = G.normalize(pole + rng.normal(0, 0.02, 3))
        o = f.step(v, i / 30.0)
        assert abs(np.linalg.norm(o) - 1) < 1e-9
        if prev is not None:
            worst = max(worst, math.degrees(G.geodesic_angle(o, prev)))
        prev = o
    assert worst < 3.0


def test_saccade_is_followed_without_long_lag():
    f = SphericalOneEuroFilter()
    a, b = G.yaw_pitch_to_unit(0, 0), G.yaw_pitch_to_unit(math.radians(30), 0)
    for i in range(30):
        f.step(a, i / 30.0)
    errs = [math.degrees(G.geodesic_angle(f.step(b, (30 + i) / 30.0), b)) for i in range(10)]
    assert errs[-1] < 2.0                                       # converges within ~330 ms


def test_antipodal_slerp_is_finite():
    out = G.slerp_s2(np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), 0.5)
    assert np.isfinite(out).all() and abs(np.linalg.norm(out) - 1) < 1e-9


# ---------- Uncertainty (FR-14) ----------------------------------------------
def test_uncertainty_monotone_in_tier_and_resolution():
    tiers = [angular_uncertainty_deg(100, tier=t) for t in range(5)]
    assert all(b > a for a, b in zip(tiers, tiers[1:]))        # strict L0 < L1 < ... < L4
    widths = [angular_uncertainty_deg(w) for w in (400, 200, 100, 50, 20)]
    assert all(b > a for a, b in zip(widths, widths[1:]))
    assert angular_uncertainty_deg(100, yaw_deg=60) > angular_uncertainty_deg(100)
    assert angular_uncertainty_deg(100, blur=1.0) > angular_uncertainty_deg(100)


# ---------- Taxonomy (Sec 8) -------------------------------------------------
def test_taxonomy_has_18_zones_and_full_skeleton_builds_them_all():
    assert len(cp.ZONES) == 18
    kp, cf = syn.make_person((0, 0, 3.0))
    caps = cp.build_capsules(kp, cf, 1)
    assert {c.zone_id for c in caps} == set(cp.ZONES)
    assert sum(1 for c in caps if c.zone_id == "Z18") == 2          # foot_l / foot_r sub-tags


def test_microzones_only_in_l0_and_close_up():
    kp, cf = syn.make_person((0, 0, 1.0))
    names = lambda **k: {c.sub_zone for c in cp.build_capsules(kp, cf, 1, **k) if c.sub_zone and c.sub_zone.startswith("face")}
    assert {"face_eyes", "face_nose", "face_mouth"} <= names(tier=0, face_width_px=200)
    assert not names(tier=0, face_width_px=80)                   # too small -> never mislabel distant heads
    assert not names(tier=1, face_width_px=200)                  # auto-disabled in L1..L4
    assert "face_ear_L" in names(tier=0, face_width_px=200, yaw_deg=50)


def test_low_confidence_keypoints_omit_capsules_not_hallucinate():
    kp, cf = syn.make_person((0, 0, 3.0))
    cf[cp.R_WRI] = 0.0
    zones = {c.zone_id for c in cp.build_capsules(kp, cf, 1)}
    assert "Z11" not in zones and "Z13" not in zones             # forearm_r & hand_r need the wrist


# ---------- Ray-capsule / Z-buffer / fusion (FR-11, FR-12) -------------------
K = syn.default_K()
WH = (1920, 1080)


def _scene(*people):
    caps = []
    for pid, pos, yaw, over in people:
        kp, cf = syn.make_person(pos, yaw, over)
        caps += cp.build_capsules(kp, cf, pid)
    return caps


def test_ray_hits_target_hand_directly():
    # subject 0 looks at person 1's raised right hand (hand_r)
    over = {cp.R_ELB: (0.25, -0.15, 0.15), cp.R_WRI: (0.25, -0.30, 0.35), cp.R_MIDDLE_MCP: (0.25, -0.33, 0.43)}
    caps = _scene((1, (0.0, 0.3, 2.6), 180.0, over))
    kp0, _ = syn.make_person((0.0, 0.3, 0.0), 0.0)
    o = syn.eye_origin(kp0)
    kp1, _ = syn.make_person((0.0, 0.3, 2.6), 180.0, over)
    target = 0.5 * (kp1[cp.R_WRI] + kp1[cp.R_MIDDLE_MCP])
    hit = fuse_subject(o, syn.gaze_towards(o, target), 2.0, caps, 0, K=K, image_wh=WH)
    assert hit.target_type == "human_capsule" and hit.zone_id == "Z13" and hit.target_person_id == 1


def test_foreground_forearm_occludes_chest_behind_it():
    """PRD Fig 3: foreground raised forearm (nearer) wins the Z-buffer over the chest behind it."""
    over = {cp.R_ELB: (0.12, -0.45, 0.30), cp.R_WRI: (0.02, -0.52, 0.55), cp.R_MIDDLE_MCP: (0.0, -0.55, 0.62)}
    # one person, arm extended toward camera so forearm is in front of own chest from the camera's viewpoint
    caps = _scene((1, (0.0, 0.0, 4.0), 180.0, over))
    o = np.zeros(3)
    kp1, _ = syn.make_person((0.0, 0.0, 4.0), 180.0, over)
    chest_pt = 0.5 * (0.5 * (kp1[cp.L_SHO] + kp1[cp.R_SHO]) + 0.5 * (kp1[cp.L_HIP] + kp1[cp.R_HIP]))
    fore_mid = 0.5 * (kp1[cp.R_ELB] + kp1[cp.R_WRI])
    # aim along the line through the forearm midpoint (it is closer to the camera than the chest)
    ray = syn.gaze_towards(o, fore_mid)
    hit = fuse_subject(o, ray, 2.0, caps, 0, K=K, image_wh=WH)
    assert hit.zone_id in ("Z10", "Z11", "Z12", "Z13", "Z09", "Z08")        # an arm/hand zone, not Z04/Z05
    # and both candidates may have been valid, with the arm strictly in front
    assert hit.depth_m < float(np.linalg.norm(chest_pt))


def test_distractor_outside_cone_gets_zero_fov_weight():
    caps = _scene((1, (2.0, 0.0, 3.0), 180.0, None))            # far off to the side
    o = np.array([0.0, -0.5, 0.0])
    hit = fuse_subject(o, np.array([0.0, 0.0, 1.0]), 2.0, caps, 0, K=K, image_wh=WH)
    assert hit.target_type == "background"


def test_self_capsules_excluded_and_behind_eye_never_hits():
    caps = _scene((0, (0.0, 0.3, 2.0), 180.0, None))
    o = np.array([0.0, -0.4, 2.0])
    hit = fuse_subject(o, np.array([0.0, 0.0, 1.0]), 2.0, caps, 0, K=K, image_wh=WH)
    assert hit.target_type == "background"                       # only own body in scene
    A = np.array([[0, 0, -1.0]]); B = np.array([[0, 0, -0.5]])
    t, sdf, u, hitmask = ray_capsule_hits(np.zeros(3), np.array([0, 0, 1.0]), A, B, np.array([0.1]), np.array([0.1]), 0.05)
    assert not hitmask.any()


def test_larger_uncertainty_cone_can_turn_miss_into_hit():
    A = np.array([[0.3, 0, 3.0]]); B = np.array([[0.3, 0.3, 3.0]])
    args = (np.zeros(3), np.array([0, 0, 1.0]), A, B, np.array([0.05]), np.array([0.05]))
    assert not ray_capsule_hits(*args, math.tan(math.radians(1)))[3].any()
    assert ray_capsule_hits(*args, math.tan(math.radians(8)))[3].any()


def test_closed_form_matches_brute_force_distance():
    r = np.random.default_rng(3)
    for _ in range(200):
        o = r.normal(size=3); v = G.normalize(r.normal(size=3))
        a = r.normal(size=3) * 2; b = a + r.normal(size=3)
        t, sdf, u, _ = ray_capsule_hits(o, v, a[None], b[None], np.array([0.0]), np.array([0.0]), 0.0)
        ts = np.linspace(0, 10, 2001); us = np.linspace(0, 1, 401)
        P = o[None, None, :] + ts[:, None, None] * v; S = a + us[None, :, None] * (b - a)
        brute = np.linalg.norm(P - S, axis=2).min()
        assert abs(sdf[0] - brute) < 2e-2                          # brute grid resolution bound


def test_abstains_when_nothing_scores_above_tau():
    caps = _scene((1, (0.0, 0.3, 2.6), 180.0, None))
    o = np.array([0.0, -0.4, 0.0])
    p = FusionParams(tau_abstain=2.0)                            # impossible threshold
    assert fuse_subject(o, np.array([0, 0, 1.0]), 3.0, caps, 0, K=K, image_wh=WH, params=p).target_type == "background"


# ---------- Triangulation (FR-17) --------------------------------------------
def test_triangulation_recovers_known_point():
    x = np.array([0.4, 0.2, 3.0])
    os_ = [np.array([-1.0, 0, 0]), np.array([1.5, 0.1, 0.2]), np.array([0, -0.5, 0.0])]
    ds = [x - o for o in os_]
    est, res = triangulate_rays(os_, ds, [2.0, 3.0, 2.5])
    assert np.allclose(est, x, atol=1e-9) and res < 1e-9


def test_triangulation_rejects_parallel_rays():
    with pytest.raises(ValueError):
        triangulate_rays([np.zeros(3), np.array([1.0, 0, 0])], [np.array([0, 0, 1.0])] * 2)
