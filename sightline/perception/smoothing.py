"""Velocity-adaptive One Euro smoothing for 3D points (metres): keypoints and eye origins. Without it, per-frame
detector/depth jitter moves capsule endpoints and the ray origin by centimetres, which shows up as hit flicker."""
from __future__ import annotations
import math
import numpy as np


class PointSmoother:
    def __init__(self, n: int, min_cutoff_hz: float = 1.5, beta: float = 2.0, d_cutoff_hz: float = 1.0, gap_reset_s: float = 0.5):
        self.n, self.fc_min, self.beta, self.fc_d, self.gap = n, min_cutoff_hz, beta, d_cutoff_hz, gap_reset_s
        self.x = np.zeros((n, 3)); self.dx = np.zeros((n, 3)); self.valid = np.zeros(n, bool); self.t = None

    @staticmethod
    def _alpha(fc, dt):
        return 1.0 / (1.0 + (1.0 / (2.0 * math.pi * fc)) / max(dt, 1e-3))

    def update(self, pts: np.ndarray, conf: np.ndarray, t_s: float) -> np.ndarray:
        """Returns smoothed points; entries with conf<=0 are passed through untouched and invalidate the filter state."""
        dt = 0.0 if self.t is None else max(t_s - self.t, 1e-3)
        if self.t is not None and dt > self.gap:
            self.valid[:] = False
        out = pts.copy(); ok = conf > 0
        fresh = ok & ~self.valid
        self.x[fresh] = pts[fresh]; self.dx[fresh] = 0.0
        run = ok & self.valid
        if run.any():
            raw_v = (pts[run] - self.x[run]) / dt
            a_d = self._alpha(self.fc_d, dt)
            self.dx[run] = a_d * raw_v + (1 - a_d) * self.dx[run]
            fc = self.fc_min + self.beta * np.linalg.norm(self.dx[run], axis=1)
            a = (1.0 / (1.0 + (1.0 / (2 * np.pi * fc)) / dt))[:, None]
            self.x[run] = a * pts[run] + (1 - a) * self.x[run]
        self.valid = ok.copy()
        out[ok] = self.x[ok]; self.t = t_s
        return out
