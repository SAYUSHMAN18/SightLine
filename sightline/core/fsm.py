"""Gaze event finite state machine (PRD Sec 7.7 / Fig 4), FR-15.

Only FIXATION and SMOOTH_PURSUIT accumulate dwell. Thresholds are PLACEHOLDERS (see constants.py)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import numpy as np
from .. import constants as C
from .geometry import geodesic_angle, slerp_s2


class GazeState(str, Enum):
    FIXATION = "fixation"
    SMOOTH_PURSUIT = "smooth_pursuit"
    SACCADE = "saccade"
    BLINK = "blink"
    OCCLUDED_ABSTAIN = "occluded_abstain"
    OUT_OF_FRAME = "out_of_frame"


DWELL_STATES = {GazeState.FIXATION, GazeState.SMOOTH_PURSUIT}


@dataclass
class FsmOutput:
    state: GazeState
    dwell_ms: float
    suppress_ray: bool          # True => emit null hit / no ray (abstain, out_of_frame)
    hold_ray: bool              # True => blink: keep last ray, don't drop


class GazeFSM:
    def __init__(self, *, fixation_min_ms=C.FSM_FIXATION_MIN_MS, omega_fix=C.FSM_OMEGA_FIX_DEG_S,
                 omega_saccade=C.FSM_OMEGA_SACCADE_DEG_S, ear_blink=C.FSM_EAR_BLINK, ear_open=C.FSM_EAR_OPEN,
                 reopen_frames=C.FSM_BLINK_REOPEN_FRAMES, blink_timeout_ms=C.FSM_BLINK_TIMEOUT_MS,
                 conf_ok=C.FSM_CONF_OK, conf_abstain=C.FSM_CONF_ABSTAIN, conf_recover=C.FSM_CONF_RECOVER,
                 recover_frames=C.FSM_RECOVER_FRAMES, lost_grace_ms=C.FSM_LOST_GRACE_MS):
        self.p = dict(fixation_min_ms=fixation_min_ms, omega_fix=omega_fix, omega_saccade=omega_saccade,
                      ear_blink=ear_blink, ear_open=ear_open, reopen_frames=reopen_frames,
                      blink_timeout_ms=blink_timeout_ms, conf_ok=conf_ok, conf_abstain=conf_abstain,
                      conf_recover=conf_recover, recover_frames=recover_frames, lost_grace_ms=lost_grace_ms)
        self.reset()

    def reset(self) -> None:
        self.state = GazeState.SACCADE          # conservative start: no dwell until proven stable
        self.dwell_ms = 0.0
        self.blink_count = 0
        self._t_prev = None
        self._low_v_ms = 0.0
        self._pre_blink = GazeState.SACCADE
        self._blink_ms = 0.0
        self._open_frames = 0
        self._recover_frames = 0
        self._lost_ms = 0.0
        self._target = None
        self._anchor = None

    def step(self, t_ms: float, *, omega_deg_s: float, ear: float, conf: float, detected: bool = True,
             target_moving: bool = False, target_key=None, omega_raw_deg_s: float | None = None,
             ray=None, dispersion_thresh_deg: float = C.FSM_DISPERSION_MIN_DEG) -> FsmOutput:
        """omega_deg_s: filtered-ray speed (fixation/pursuit). omega_raw_deg_s: raw-ray speed (saccade trigger).
        ray + dispersion_thresh_deg: I-DT style drift test vs the fixation anchor (needed at 30 fps where a
        saccade is only 1-2 frames and is smeared by smoothing)."""
        p = self.p
        dt = 0.0 if self._t_prev is None else max(t_ms - self._t_prev, 0.0)
        self._t_prev = t_ms

        # --- track loss / re-acquisition ---
        if not detected:
            self._lost_ms += dt
            if self._lost_ms > p["lost_grace_ms"] and self.state != GazeState.OUT_OF_FRAME:
                self.state, self.dwell_ms = GazeState.OUT_OF_FRAME, 0.0
            return self._out()
        if self.state == GazeState.OUT_OF_FRAME:           # fresh detection -> new session track
            self.reset(); self._t_prev = t_ms
            return self._out()
        self._lost_ms = 0.0

        # --- occluded_abstain (iris lost / glare / low conf) ---
        if self.state == GazeState.OCCLUDED_ABSTAIN:
            if conf >= p["conf_recover"] and ear >= p["ear_open"]:
                self._recover_frames += 1
                if self._recover_frames >= p["recover_frames"]:
                    self.state, self.dwell_ms, self._low_v_ms, self._recover_frames = GazeState.SACCADE, 0.0, 0.0, 0
            else:
                self._recover_frames = 0
            return self._out()
        if conf < p["conf_abstain"]:
            self.state, self.dwell_ms, self._recover_frames = GazeState.OCCLUDED_ABSTAIN, 0.0, 0
            return self._out()

        # --- blink (pauses dwell, holds ray) ---
        if self.state == GazeState.BLINK:
            self._blink_ms += dt
            self._open_frames = self._open_frames + 1 if ear >= p["ear_open"] else 0
            if self._open_frames >= p["reopen_frames"]:
                self.state = self._pre_blink
            elif self._blink_ms > p["blink_timeout_ms"]:
                self.state, self.dwell_ms, self._recover_frames = GazeState.OCCLUDED_ABSTAIN, 0.0, 0
            return self._out()
        if ear < p["ear_blink"]:
            self._pre_blink = self.state
            self.state, self._blink_ms, self._open_frames = GazeState.BLINK, 0.0, 0
            self.blink_count += 1
            return self._out()

        # --- velocity-driven states ---
        fast = omega_deg_s > p["omega_saccade"] or (omega_raw_deg_s is not None and omega_raw_deg_s > p["omega_saccade"])
        drift = False
        if ray is not None and self.state in DWELL_STATES and self._anchor is not None and self.state == GazeState.FIXATION:
            drift = np.degrees(geodesic_angle(np.asarray(ray, float), self._anchor)) > dispersion_thresh_deg
        if fast or drift:
            self.state, self.dwell_ms, self._low_v_ms, self._anchor = GazeState.SACCADE, 0.0, 0.0, None
            return self._out()
        if self.state == GazeState.SACCADE:
            if omega_deg_s < p["omega_fix"]:
                self._low_v_ms += dt
                if self._low_v_ms >= p["fixation_min_ms"] and conf >= p["conf_ok"]:
                    self.state, self.dwell_ms, self._target = GazeState.FIXATION, 0.0, target_key
                    self._anchor = None if ray is None else np.asarray(ray, float)
            else:
                self._low_v_ms = 0.0
                if target_moving:
                    self.state, self.dwell_ms, self._target = GazeState.SMOOTH_PURSUIT, 0.0, target_key
        elif self.state == GazeState.FIXATION:
            if omega_deg_s >= p["omega_fix"] and target_moving:
                self.state, self._low_v_ms = GazeState.SMOOTH_PURSUIT, 0.0
        elif self.state == GazeState.SMOOTH_PURSUIT:
            if omega_deg_s < p["omega_fix"] and not target_moving:
                self._low_v_ms += dt
                if self._low_v_ms >= p["fixation_min_ms"]:
                    self.state = GazeState.FIXATION
                    self._anchor = None if ray is None else np.asarray(ray, float)
            else:
                self._low_v_ms = 0.0
        if self.state == GazeState.FIXATION and ray is not None and self._anchor is not None:
            self._anchor = slerp_s2(self._anchor, np.asarray(ray, float), 0.03)   # follow slow drift only
        if self.state in DWELL_STATES:
            if target_key != self._target:                  # looked at something else -> restart dwell
                self._target, self.dwell_ms = target_key, 0.0
            self.dwell_ms += dt
        return self._out()

    def _out(self) -> FsmOutput:
        s = self.state
        if s not in DWELL_STATES and s != GazeState.BLINK:
            self.dwell_ms = 0.0 if s != GazeState.BLINK else self.dwell_ms
        return FsmOutput(s, self.dwell_ms, s in (GazeState.OCCLUDED_ABSTAIN, GazeState.OUT_OF_FRAME), s == GazeState.BLINK)
