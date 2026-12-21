"""Geodesic Spherical One Euro Filter on S^2 (PRD Eq 7.6, Listing C.2), FR-13."""
from __future__ import annotations
import math
from collections import deque
import numpy as np
from .geometry import geodesic_angle, slerp_s2, normalize
from .. import constants as C


class SphericalOneEuroFilter:
    def __init__(self, min_cutoff_hz: float = C.ONE_EURO_MIN_CUTOFF_HZ,
                 beta: float = C.ONE_EURO_BETA, d_cutoff_hz: float = C.ONE_EURO_D_CUTOFF_HZ):
        self.fc_min, self.beta, self.fc_d = min_cutoff_hz, beta, d_cutoff_hz
        self.reset()

    def reset(self) -> None:
        self.v_prev = None
        self.omega_prev = 0.0
        self.t_prev = None
        self._hist = deque(maxlen=16)             # (t, v_filt) for windowed velocity
        self._raw = deque(maxlen=16)              # (t, v_raw)

    @staticmethod
    def _alpha(fc: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * fc)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    @property
    def omega_raw_deg_s(self) -> float:
        """Raw-ray angular speed over a ~100 ms window; used only to *trigger* saccades (genuine saccades are
        too fast for the smoothed signal at 30 fps)."""
        if len(self._raw) < 2:
            return 0.0
        t1, v1 = self._raw[-1]
        for t0, v0 in reversed(list(self._raw)[:-1]):
            if t1 - t0 >= 0.09:
                return math.degrees(geodesic_angle(v1, v0) / (t1 - t0))
        t0, v0 = self._raw[0]
        return math.degrees(geodesic_angle(v1, v0) / max(t1 - t0, 1e-3))

    @property
    def omega_filt_deg_s(self) -> float:
        """Angular speed of the *filtered* ray over a ~100 ms window (the FSM's omega_filt, Sec 7.7).
        Using the filtered signal (not the raw-derivative that drives the cutoff) keeps fixation detectable
        under per-frame model noise."""
        if len(self._hist) < 2:
            return 0.0
        t1, v1 = self._hist[-1]
        for t0, v0 in reversed(list(self._hist)[:-1]):
            if t1 - t0 >= 0.09:
                return math.degrees(geodesic_angle(v1, v0) / (t1 - t0))
        t0, v0 = self._hist[0]
        return math.degrees(geodesic_angle(v1, v0) / max(t1 - t0, 1e-3))

    def step(self, v_raw: np.ndarray, t_sec: float) -> np.ndarray:
        v = normalize(v_raw)
        self._raw.append((t_sec, v))
        if self.v_prev is None:
            self.v_prev, self.t_prev = v, t_sec
            self._hist.append((t_sec, v))
            return v
        dt = max(t_sec - self.t_prev, 1e-4)
        omega = geodesic_angle(v, self.v_prev) / dt                 # rad/s
        a_d = self._alpha(self.fc_d, dt)
        omega_hat = a_d * omega + (1.0 - a_d) * self.omega_prev
        fc = self.fc_min + self.beta * abs(omega_hat)
        v_filt = slerp_s2(self.v_prev, v, self._alpha(fc, dt))
        self.v_prev, self.omega_prev, self.t_prev = v_filt, omega_hat, t_sec
        self._hist.append((t_sec, v_filt))
        return v_filt
