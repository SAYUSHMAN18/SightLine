"""Simulated 'models' for closed-loop testing of ModelBackend: render ground-truth 3D skeletons to 2D keypoints / depth /
heatmaps / boxes the way real detectors would, so 2D->3D reconstruction error is exercised end to end. NOT a perceptual model."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from .backend import Detection, EyeOut
from ..core import capsules as cp
from ..core.geometry import project
from ..pipeline.scenarios import _heatmap


class SimulatedModels:
    def __init__(self, scene, kp_noise_px: float = 0.5, seed: int = 0, depth_shape=(108, 192), depth_bg=9.0, eye_landmarks: bool = True):
        self.eye_landmarks, self.pose_calls = eye_landmarks, 0
        self.scene, self.K, self.rng = scene, scene.K, np.random.default_rng(seed)
        self.noise, self.dshape, self.bg = kp_noise_px, depth_shape, depth_bg
        self.frame = None
        self.rgb = self.rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)      # textured => 'sharp'
        self._proj: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def bind(self, frame) -> np.ndarray:
        """Attach this frame's ground truth; returns the (dummy) RGB the backend will be given."""
        self.frame = frame; self._proj.clear()
        for pid, (kp, cf) in self.scene.people.items():
            uv = np.zeros((cp.N_KEYPOINTS, 2)); ok = cf > 0
            uv[ok] = project(kp[ok], self.K) + self.rng.normal(0, self.noise, (ok.sum(), 2))
            conf = cf.copy()
            ear = 0.08 if (pid == 0 and frame.truth[0]["blinking"]) else 0.30
            F = cp.FACE0
            uv[F + 30], conf[F + 30] = uv[cp.NOSE], 1.0
            for outer, inner, tops, bots in ((36, 39, (37, 38), (41, 40)), (45, 42, (44, 43), (46, 47))):
                po, pi_ = uv[F + outer], uv[F + inner]; w = np.linalg.norm(po - pi_); n = np.array([0.0, 1.0])
                for k, (tt, bb) in enumerate(zip(tops, bots)):
                    a = (k + 1) / 3.0; base = po + a * (pi_ - po)
                    uv[F + tt], uv[F + bb] = base - n * ear * w / 2, base + n * ear * w / 2; conf[F + tt] = conf[F + bb] = 1.0
            self._proj[pid] = (uv, conf, kp)
        return self.rgb

    # ---- model protocol implementations -------------------------------------------------------------------
    def detector(self, rgb):
        out = []
        self._boxes = {}; self._head = {}
        for pid in sorted(self._proj):
            uv, conf, _ = self._proj[pid]; ok = conf > 0
            pb = np.array([uv[ok, 0].min() - 20, uv[ok, 1].min() - 20, uv[ok, 0].max() + 20, uv[ok, 1].max() + 20])
            hk = [cp.NOSE, cp.L_EYE, cp.R_EYE, cp.L_EAR, cp.R_EAR]
            hb = np.array([uv[hk, 0].min() - 12, uv[hk, 1].min() - 25, uv[hk, 0].max() + 12, uv[hk, 1].max() + 25])
            out.append(Detection(pb, hb)); self._boxes[pid] = pb; self._head[pid] = hb
        return out

    def eye(self, rgb, head_box):
        ray = self.frame.subjects[0].gaze_raw                           # only subject 0 is scored; others get the same stand-in
        if not self.eye_landmarks:
            return EyeOut(ray, 0.92)
        best = min(self._head, key=lambda pid: float(np.abs(self._head[pid] - np.asarray(head_box)).sum()))
        uv, conf, _ = self._proj[best]
        return EyeOut(ray, 0.92, uv[cp.FACE0:cp.FACE0 + 68].copy(), conf[cp.FACE0:cp.FACE0 + 68].copy(), 0.5 * (uv[cp.L_EYE] + uv[cp.R_EYE]))

    def gaze_target(self, rgb, head_boxes):
        h = self.scene._target_point(self.frame.truth[0]["zone_key"])
        out = {pid: np.zeros((54, 96)) for pid in head_boxes}
        out[0] = _heatmap(self.K, h)
        return out

    def depth(self, rgb):
        """Dense-ish simulated metric depth: per-person plateau over the person box (median body depth), refined to the
        nearest keypoint's depth within 45 px. Nearer people overwrite farther ones."""
        h, w = self.dshape
        ys, xs = np.mgrid[0:h, 0:w]; cx, cy = (xs + 0.5) / w * 1920, (ys + 0.5) / h * 1080
        z = np.full((h, w), self.bg)
        order = sorted(self._proj, key=lambda pid: -float(np.median(self._proj[pid][2][self._proj[pid][1] > 0][:, 2])))
        for pid in order:
            uv, conf, kp = self._proj[pid]; ok = conf > 0
            pb = self._boxes.get(pid)
            if pb is not None:
                m = (cx >= pb[0]) & (cx <= pb[2]) & (cy >= pb[1]) & (cy <= pb[3])
                z[m] = np.minimum(z[m], float(np.median(kp[ok, 2])))
        pts, zs = [], []
        for uv, conf, kp in self._proj.values():
            ok = conf > 0; pts.append(uv[ok]); zs.append(kp[ok, 2])
        pts, zs = np.vstack(pts), np.concatenate(zs)
        d, idx = cKDTree(pts).query(np.c_[cx.ravel(), cy.ravel()])
        near = (d < 45.0).reshape(h, w); z[near] = zs[idx].reshape(h, w)[near]
        return z

    def pose(self, rgb, person_box):
        self.pose_calls += 1
        best = min(self._boxes, key=lambda pid: float(np.abs(self._boxes[pid] - np.asarray(person_box)).sum()))   # exact box identity
        uv, conf, _ = self._proj[best]
        return uv, conf
