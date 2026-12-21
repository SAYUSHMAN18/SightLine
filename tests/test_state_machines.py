import numpy as np
import pytest
from sightline import constants as C
from sightline.core.fsm import GazeFSM, GazeState
from sightline.core.degradation import DegradationGovernor, POLICIES
from sightline.core.calibration import calibrate_intrinsics, solve_extrinsics
import cv2

DT = 1000 / 30


def run(fsm, n, t0=0.0, **kw):
    out = None
    for i in range(n):
        out = fsm.step(t0 + (i + 1) * DT, **kw)
    return out, t0 + n * DT


STILL = dict(omega_deg_s=5.0, ear=0.30, conf=0.9)


# ------------------------------------------------------------------ FSM (FR-15)
def test_fixation_requires_100ms_of_stillness_then_accumulates_dwell():
    f = GazeFSM()
    o, t = run(f, 2, **STILL)                       # 67 ms: not yet
    assert o.state == GazeState.SACCADE and o.dwell_ms == 0
    o, t = run(f, 10, t0=t, **STILL)
    assert o.state == GazeState.FIXATION and o.dwell_ms > 100


def test_saccade_resets_dwell():
    f = GazeFSM(); o, t = run(f, 20, **STILL)
    assert o.dwell_ms > 0
    o, t = run(f, 1, t0=t, omega_deg_s=300.0, ear=0.3, conf=0.9)
    assert o.state == GazeState.SACCADE and o.dwell_ms == 0


def test_blink_pauses_dwell_holds_ray_and_resumes_after_2_open_frames():
    f = GazeFSM(); o, t = run(f, 20, **STILL); before = o.dwell_ms
    o, t = run(f, 3, t0=t, omega_deg_s=5.0, ear=0.05, conf=0.9)
    assert o.state == GazeState.BLINK and o.hold_ray and o.dwell_ms == before   # paused, not reset
    o, t = run(f, 1, t0=t, **STILL)
    assert o.state == GazeState.BLINK                                           # 1 open frame is not enough
    o, t = run(f, 1, t0=t, **STILL)
    assert o.state == GazeState.FIXATION and o.dwell_ms >= before


def test_prolonged_blink_becomes_abstain():
    f = GazeFSM(); run(f, 20, **STILL)
    o, _ = run(f, 20, t0=700, omega_deg_s=5.0, ear=0.02, conf=0.9)              # ~660 ms eyes shut
    assert o.state == GazeState.OCCLUDED_ABSTAIN and o.suppress_ray


def test_abstain_on_low_conf_needs_n_good_frames_to_recover_and_never_emits_dwell():
    f = GazeFSM(); run(f, 20, **STILL)
    o, t = run(f, 1, t0=700, omega_deg_s=5.0, ear=0.3, conf=0.1)
    assert o.state == GazeState.OCCLUDED_ABSTAIN and o.suppress_ray and o.dwell_ms == 0
    o, t = run(f, C.FSM_RECOVER_FRAMES - 1, t0=t, **STILL)
    assert o.state == GazeState.OCCLUDED_ABSTAIN
    o, t = run(f, 1, t0=t, **STILL)
    assert o.state == GazeState.SACCADE                                         # re-acquire, no instant dwell


def test_out_of_frame_after_grace_then_fresh_track():
    f = GazeFSM(); run(f, 20, **STILL)
    o, t = run(f, 5, t0=700, detected=False, omega_deg_s=0, ear=0.3, conf=0.9)  # 167 ms < grace
    assert o.state != GazeState.OUT_OF_FRAME
    o, t = run(f, 10, t0=t, detected=False, omega_deg_s=0, ear=0.3, conf=0.9)
    assert o.state == GazeState.OUT_OF_FRAME and o.suppress_ray
    o, t = run(f, 1, t0=t, **STILL)
    assert o.state == GazeState.SACCADE and o.dwell_ms == 0


def test_smooth_pursuit_only_with_moving_target_and_dwells():
    f = GazeFSM(); run(f, 20, **STILL)
    o, t = run(f, 5, t0=700, omega_deg_s=60.0, ear=0.3, conf=0.9, target_moving=True, target_key="a")
    assert o.state == GazeState.SMOOTH_PURSUIT
    o2, _ = run(f, 5, t0=t, omega_deg_s=60.0, ear=0.3, conf=0.9, target_moving=True, target_key="a")
    assert o2.dwell_ms > o.dwell_ms


def test_changing_target_restarts_dwell():
    f = GazeFSM(); o, t = run(f, 20, target_key="face", **STILL); assert o.dwell_ms > 300
    o, _ = run(f, 1, t0=t, target_key="hand", **STILL)
    assert o.state == GazeState.FIXATION and o.dwell_ms < 50


# ------------------------------------------------------------------ Governor (FR-16)
def drive(g, t, n, gpu=50.0, temp=60.0, lat=70.0, dt=1 / 30):
    for _ in range(n):
        g.update(t, gpu_util_pct=gpu, temp_c=temp, latency_ms=lat); t += dt
    return t


def test_escalates_only_after_3_consecutive_overruns_one_tier_at_a_time():
    g = DegradationGovernor(); t = 0.0
    t = drive(g, t, 2, lat=100.0); assert g.tier == 0
    t = drive(g, t, 1, lat=100.0); assert g.tier == 1
    t = drive(g, t, 3, lat=100.0); assert g.tier == 2                         # 100 ms still L2-band -> hold at L2 after
    t = drive(g, t, 3, lat=100.0); assert g.tier == 2


def test_a_single_good_frame_resets_the_overrun_counter():
    g = DegradationGovernor(); t = 0.0
    for _ in range(5):
        t = drive(g, t, 2, lat=120.0); t = drive(g, t, 1, lat=50.0)
    assert g.tier == 0


def test_thermal_hard_trip_jumps_to_l4_immediately():
    g = DegradationGovernor(); t = drive(g, 0.0, 1, temp=86.0)
    assert g.tier == 4


def test_recovery_needs_5s_of_headroom_and_steps_one_tier_down():
    g = DegradationGovernor(); t = drive(g, 0.0, 12, lat=120.0)               # to L4
    assert g.tier >= 3
    t = drive(g, t, 100, gpu=40, temp=55, lat=50)                              # ~3.3 s
    top = g.tier; assert top >= 3
    t = drive(g, t, 60, gpu=40, temp=55, lat=50)                               # now > 5 s total
    assert g.tier == top - 1
    t = drive(g, t, 10, gpu=40, temp=55, lat=50)
    assert g.tier == top - 1                                                   # one step at a time, timer restarts


def test_no_flapping_near_a_boundary():
    g = DegradationGovernor(); transitions = []
    g.on_transition = transitions.append
    t = 0.0
    for i in range(900):                                                       # 30 s, latency oscillating around the L0/L1 edge
        lat = 95.0 if i % 2 else 85.0
        g.update(t, gpu_util_pct=60, temp_c=60, latency_ms=lat); t += 1 / 30
    assert len(transitions) <= 2


def test_recovery_margin_is_enforced():
    g = DegradationGovernor(); t = drive(g, 0.0, 3, lat=100.0)                 # L1
    assert g.tier == 1
    t = drive(g, t, 300, lat=88.0)                                             # below 90 but not 10% below -> must stay L1
    assert g.tier == 1
    t = drive(g, t, 300, lat=80.0)
    assert g.tier == 0


def test_sustained_l3_alert_after_30s():
    alerts = []; g = DegradationGovernor(on_sustained_alert=alerts.append)
    t = drive(g, 0.0, 20, lat=107.0)
    assert g.tier == 3
    t = drive(g, t, 31 * 30, lat=107.0)
    assert len(alerts) == 1 and alerts[0]["type"] == "degradation_sustained"


def test_policies_match_fig6():
    assert [p.micro_zones for p in POLICIES] == [True, False, False, False, False]
    assert POLICIES[4].detector == "head_box_only" and POLICIES[4].gazelle_cadence == 0 and POLICIES[4].depth == "disabled"
    assert POLICIES[3].gazelle_cadence == 3 and POLICIES[2].gazelle_cadence == 2


# ------------------------------------------------------------------ Calibration gate (FR-02)
def _board_views(noise_px, n=12, seed=0):
    rng = np.random.default_rng(seed)
    K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]]); D = np.zeros(5)
    obj = np.array([[x * 0.03, y * 0.03, 0] for y in range(7) for x in range(10)], np.float32)
    objs, imgs = [], []
    for i in range(n):
        rvec = rng.uniform(-0.5, 0.5, 3); tvec = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), rng.uniform(0.7, 1.4)])
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        objs.append(obj); imgs.append((pts.reshape(-1, 2) + rng.normal(0, noise_px, (len(obj), 2))).astype(np.float32))
    return objs, imgs, K


def test_clean_calibration_unlocks_stream_and_recovers_focal_length():
    objs, imgs, K = _board_views(0.15)
    res = calibrate_intrinsics(objs, imgs, (1920, 1080))
    assert res.reproj_error_px < 0.5 and res.unlocks_stream
    assert abs(res.K[0, 0] - 1400) / 1400 < 0.03


def test_noisy_calibration_keeps_start_stream_locked():
    objs, imgs, _ = _board_views(1.5)
    assert not calibrate_intrinsics(objs, imgs, (1920, 1080)).unlocks_stream


def test_too_few_views_rejected():
    objs, imgs, _ = _board_views(0.1, n=3)
    with pytest.raises(ValueError):
        calibrate_intrinsics(objs, imgs, (1920, 1080))


def test_extrinsics_pnp():
    objs, imgs, K = _board_views(0.1, n=1)
    R, t, err = solve_extrinsics(objs[0], imgs[0], K, np.zeros(5))
    assert err < 0.5 and abs(np.linalg.det(R) - 1) < 1e-6 and t[2] > 0
