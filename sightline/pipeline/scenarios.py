"""Scripted synthetic scenes with ground truth (used by the eval harness, API demo stream and tests)."""
from __future__ import annotations
import math
import numpy as np
from . import synthetic as syn
from .types import FrameObservation, SubjectObservation
from ..core import capsules as cp
from ..core.geometry import normalize, project, rot_y

W, H = 1920, 1080


def _heatmap(K, target, wh=(W, H), shape=(54, 96), sigma_px=70.0):
    uv = project(np.asarray(target)[None, :], K)[0]
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    cx, cy = (xs + 0.5) / shape[1] * wh[0], (ys + 0.5) / shape[0] * wh[1]
    return np.exp(-(((cx - uv[0]) ** 2 + (cy - uv[1]) ** 2) / (2 * sigma_px ** 2)))


def _depth_map(K, people_pos, shape=(54, 96), wh=(W, H), bg=6.0):
    d = np.full(shape, bg)
    for pos in people_pos:
        if not math.isfinite(float(pos[2])) or pos[2] <= 0:
            continue
        uv = project(np.asarray(pos)[None, :], K)[0]
        r = 0.7 * K[0, 0] / pos[2]
        ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
        m = ((xs + 0.5) / shape[1] * wh[0] - uv[0]) ** 2 + ((ys + 0.5) / shape[0] * wh[1] - uv[1]) ** 2 < r ** 2
        d[m] = np.minimum(d[m], pos[2])
    return d


class AttentionScene:
    """Subject 0 (at origin, facing +Z) attends to zones of person 1 (facing the camera, 2.6 m away),
    plus person 2 standing behind person 1 (occlusion distractor). Gaze = ground truth + angular noise."""
    ZONE_PLAN = ["face", "hand_r", "chest", "face", "hand_r", "chest", "face", "hand_r"]

    def __init__(self, stream_id="synthetic_cam_01", fps=30.0, seconds_per_target=1.2, noise_deg=1.0, seed=0,
                 hand_raised=True, blink_every_s=0.0, n_targets=None, layout="behind_subject"):
        self.stream_id, self.fps, self.noise, self.rng = stream_id, fps, noise_deg, np.random.default_rng(seed)
        self.dur = seconds_per_target; self.K = syn.default_K(W, H)
        over = {cp.R_ELB: (0.25, -0.15, 0.15), cp.R_WRI: (0.25, -0.30, 0.35), cp.R_MIDDLE_MCP: (0.25, -0.33, 0.43)} if hand_raised else None
        if layout == "behind_subject":      # camera sits at the subject's head, looking over their shoulder (math-only layout)
            self.p0_pos, self.p0_yaw, self.p1_pos, self.p1_yaw, self.p2_pos, self.p2_yaw = (0.0, 0.3, 0.0), 0.0, (0.0, 0.3, 2.6), 180.0, (0.35, 0.3, 4.2), 180.0
        elif layout == "face_camera":       # camera sees the subject's face; target person stands between camera and subject, back to camera
            self.p0_pos, self.p0_yaw, self.p1_pos, self.p1_yaw, self.p2_pos, self.p2_yaw = (0.0, 0.3, 3.6), 180.0, (0.0, 0.3, 1.4), 0.0, (1.0, 0.3, 2.2), 0.0
        else:
            raise ValueError(layout)
        kp0, cf0 = syn.make_person(self.p0_pos, self.p0_yaw)
        self.kp1, cf1 = syn.make_person(self.p1_pos, self.p1_yaw, over)
        self.kp2, cf2 = syn.make_person(self.p2_pos, self.p2_yaw)
        self.people = {0: (kp0, cf0), 1: (self.kp1, cf1), 2: (self.kp2, cf2)}      # ground-truth 3D skeletons
        self.eye0 = syn.eye_origin(kp0)
        self.caps = cp.build_capsules(self.kp1, cf1, 1) + cp.build_capsules(self.kp2, cf2, 2) + cp.build_capsules(kp0, cf0, 0)
        self.depth = _depth_map(self.K, [self.p0_pos, self.p1_pos, self.p2_pos])
        self.blink_every_s = blink_every_s
        self.plan = self.ZONE_PLAN[: (n_targets or len(self.ZONE_PLAN))]
        self.n_frames = int(len(self.plan) * self.dur * fps)

    def _target_point(self, zone_key: str) -> np.ndarray:
        for c in self.caps:
            if c.person_id == 1 and c.key == zone_key and c.sub_zone is None:
                return 0.5 * (c.a + c.b)
        raise KeyError(zone_key)

    def frames(self):
        for i in range(self.n_frames):
            t = i / self.fps
            zone_key = self.plan[min(int(t / self.dur), len(self.plan) - 1)]
            tgt = self._target_point(zone_key)
            true_ray = normalize(tgt - self.eye0)
            # angular noise on the sphere
            axis = normalize(self.rng.normal(size=3)); ang = math.radians(self.rng.normal(0, self.noise))
            ray = normalize(true_ray * math.cos(ang) + np.cross(axis, true_ray) * math.sin(ang))
            ear = 0.30
            if self.blink_every_s and (t % self.blink_every_s) < 0.12 and t > 0.5:
                ear = 0.08
            sub = SubjectObservation(0, True, self.eye0, ray, face_width_px=140.0, ear=ear, conf=0.92)
            yield FrameObservation(
                self.stream_id, i, t * 1000.0, [sub], self.caps, {0: _heatmap(self.K, tgt)}, self.depth, ingest_ms=7.0,
                truth={0: {"target_person_id": 1, "zone_key": zone_key, "true_ray": true_ray.tolist(),
                           "blinking": ear < 0.2}})
