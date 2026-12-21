"""ModelBackend: composes detector + tracker + eye-vector (Stream A) + Gaze-LLE + depth + pose (Stream B) into FrameObservation
(the seam to the tested core). Models are injected callables so real TensorRT/ONNX/PyTorch adapters, or simulators, plug in alike.

PRD architecture (Sec 6.1): Stream A (eye model + periocular landmarks) gives each subject's eye origin, EAR and head pose;
DWPose (Stream B) is *cone-gated* to candidate target bodies. If the eye model returns no landmarks, we fall back to deriving the
eye origin/EAR from DWPose's face keypoints (then every subject needs a pose run, so no gating saving).

RAM-only (FR-18): the RGB array is only read inside observe(); only numeric tensors are retained; no file API is used here."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Protocol
import numpy as np
from .glue import blur_score, ear_from_face68, head_pose_yaw_pitch_deg, lift_keypoints, sample_depth
from .smoothing import PointSmoother
from .tracker import VolatileTracker
from .. import constants as C
from ..core import capsules as cp
from ..core.geometry import geodesic_angle, unproject
from ..pipeline.types import FrameObservation, SubjectObservation


@dataclass
class Detection:
    person_box: np.ndarray          # xyxy px
    head_box: np.ndarray            # xyxy px


@dataclass
class EyeOut:
    ray_cam: np.ndarray                         # unit vector, OpenCV RDF camera frame (convert at the model head boundary, Eq 7.1)
    conf: float
    landmarks_px: np.ndarray | None = None      # (68,2) face landmarks incl. 36-47 eye contours (Stream A periocular model)
    landmark_conf: np.ndarray | None = None     # (68,) optional
    eye_center_px: np.ndarray | None = None     # (2,) mid-eye pixel for ray-origin anchoring (FR-05)


class Detector(Protocol):
    def __call__(self, rgb: np.ndarray) -> list[Detection]: ...
class EyeModel(Protocol):
    def __call__(self, rgb: np.ndarray, head_box: np.ndarray) -> EyeOut: ...
class GazeTargetModel(Protocol):
    def __call__(self, rgb: np.ndarray, head_boxes: dict) -> dict: ...         # pid -> (h,w) probability map
class DepthModel(Protocol):
    def __call__(self, rgb: np.ndarray) -> np.ndarray: ...                      # (h,w) metric Z in metres
class PoseModel(Protocol):
    def __call__(self, rgb: np.ndarray, person_box: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...   # (133,2) px, (133,) conf


class ModelBackend:
    def __init__(self, K: np.ndarray, image_wh: tuple[int, int], detector: Detector, eye: EyeModel, gaze_target: GazeTargetModel,
                 depth: DepthModel, pose: PoseModel, stream_id: str = "cam", tier_fn: Callable[[], int] = lambda: 0,
                 tracker: VolatileTracker | None = None, lost_keep_ms: float = 600.0, smooth: bool = True,
                 gate_cone: bool = True, cone_margin_deg: float = C.UNC_THETA_MAX_DEG):
        self.K, self.wh, self.stream_id = K, image_wh, stream_id
        self.det, self.eye, self.gt, self.depth, self.pose = detector, eye, gaze_target, depth, pose
        self.tier_fn, self.tracker = tier_fn, tracker or VolatileTracker()
        self.lost_keep_ms, self.smooth, self.gate_cone = lost_keep_ms, smooth, gate_cone
        self.cone_half = math.radians(C.FUSION_PHI_MAX_DEG + cone_margin_deg)
        self._last: dict[int, SubjectObservation] = {}
        self._lost_since: dict[int, float] = {}
        self._kp_s: dict[int, PointSmoother] = {}
        self._eye_s: dict[int, PointSmoother] = {}
        self.stats = {"pose_runs": 0, "persons": 0}

    # ------------------------------------------------------------------------------------------ cone gating (FR-09)
    def _needs_pose(self, pid: int, det: Detection, depth: np.ndarray) -> bool:
        if not self.gate_cone:
            return True
        others = [s for q, s in self._last.items() if q != pid and s.detected]
        if not others:
            return True                                    # no gaze history yet: don't be blind on the first frames
        pts = []
        for box in (det.person_box, det.head_box):         # body centre OR head centre inside a cone => parse this body
            uv = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])]); z = sample_depth(depth, uv, self.wh)
            if not math.isfinite(z):
                return True
            pts.append(unproject(uv[None, :], z, self.K)[0])
        for s in others:
            for c in pts:
                d = c - s.eye_origin; n = np.linalg.norm(d)
                if n < 1e-6 or geodesic_angle(d / n, s.gaze_raw) <= self.cone_half:
                    return True
        return False

    def observe(self, rgb: np.ndarray, t_ms: float, frame_seq: int, ingest_ms: float = 0.0) -> FrameObservation:
        t_s = t_ms / 1000.0
        dets = self.det(rgb)
        depth = self.depth(rgb)
        # tracker depth = depth at the HEAD centre (best-observed region; body-centre depth is contaminated by occluders)
        zc = [sample_depth(depth, np.array([0.5 * (d.head_box[0] + d.head_box[2]), 0.5 * (d.head_box[1] + d.head_box[3])]), self.wh) for d in dets]
        tracked = self.tracker.update([d.person_box for d in dets], t_ms, [z if math.isfinite(z) else None for z in zc])
        by_pid = {pid: d for (pid, _), d in zip(tracked, dets)}
        heat = self.gt(rgb, {pid: d.head_box for pid, d in by_pid.items()})
        tier = self.tier_fn()
        caps, subjects, gray = [], [], None
        self.stats = {"pose_runs": 0, "persons": len(by_pid)}
        for pid, d in by_pid.items():
            hb = np.asarray(d.head_box, float); fw = float(hb[2] - hb[0])
            eo = self.eye(rgb, hb)
            pose_out = None
            # ---- Stream A: eye origin, EAR, head pose
            if eo.landmarks_px is not None and eo.eye_center_px is not None:
                face68, fconf = eo.landmarks_px, (eo.landmark_conf if eo.landmark_conf is not None else np.ones(68))
                z = sample_depth(depth, eo.eye_center_px, self.wh)
                o = None
                if math.isfinite(z) and C.DEPTH_MIN_M <= z <= C.DEPTH_MAX_M:
                    o = unproject(np.asarray(eo.eye_center_px, float)[None, :], z, self.K)[0]
                face_ok = fconf[[30, 8, 36, 45, 48, 54]].min() > 0.3
            else:                                                       # fallback: derive from DWPose face keypoints
                pose_out = self._run_pose(rgb, d, depth); kp2d, cf = pose_out
                kp3d, cf3 = lift_keypoints(kp2d, cf, depth, self.K, self.wh)
                if self.smooth:
                    kp3d = self._kp_s.setdefault(pid, PointSmoother(cp.N_KEYPOINTS)).update(kp3d, cf3, t_s)
                o = 0.5 * (kp3d[cp.L_EYE] + kp3d[cp.R_EYE]) if cf3[cp.L_EYE] > 0.3 and cf3[cp.R_EYE] > 0.3 else None
                face68, fconf = kp2d[cp.FACE0:cp.FACE0 + 68], cf[cp.FACE0:cp.FACE0 + 68]
                face_ok = fconf[[30, 8, 36, 45, 48, 54]].min() > 0.3
            if o is not None and self.smooth:
                o = self._eye_s.setdefault(pid, PointSmoother(1)).update(o[None, :], np.ones(1), t_s)[0]
            hp = head_pose_yaw_pitch_deg(face68, self.K) if face_ok else None
            yaw, pitch = hp if hp is not None else (0.0, 0.0)
            ear = ear_from_face68(face68, fconf)
            # ---- Stream B: cone-gated body capsules
            if pose_out is None and self._needs_pose(pid, d, depth):
                pose_out = self._run_pose(rgb, d, depth)
            if pose_out is not None:
                kp2d, cf = pose_out
                kp3d, cf3 = lift_keypoints(kp2d, cf, depth, self.K, self.wh)
                if self.smooth and pid not in self._kp_s or (self.smooth and self._kp_s[pid].t != t_s):
                    kp3d = self._kp_s.setdefault(pid, PointSmoother(cp.N_KEYPOINTS)).update(kp3d, cf3, t_s)
                caps += cp.build_capsules(kp3d, cf3, pid, tier=tier, face_width_px=fw, yaw_deg=yaw)
            if gray is None:
                gray = rgb.mean(axis=2).astype(np.uint8) if rgb.ndim == 3 else rgb
            x0, y0, x1, y1 = [int(max(v, 0)) for v in hb]
            ok = o is not None and ear is not None
            conf = float(eo.conf) if ok else 0.0                        # unobservable eyes/origin => abstain, never guess
            prev = self._last.get(pid)
            sub = SubjectObservation(pid, True, o if o is not None else (prev.eye_origin if prev else np.zeros(3)), eo.ray_cam, fw,
                                     yaw, pitch, blur_score(gray[y0:y1, x0:x1]), ear if ear is not None else 0.30, conf)
            subjects.append(sub); self._last[pid] = sub; self._lost_since.pop(pid, None)
        for pid, last in list(self._last.items()):                       # lost tracks keep emitting detected=False (FSM grace window)
            if pid in by_pid:
                continue
            t0 = self._lost_since.setdefault(pid, t_ms)
            if t_ms - t0 > self.lost_keep_ms:
                del self._last[pid]; del self._lost_since[pid]; self._kp_s.pop(pid, None); self._eye_s.pop(pid, None); continue
            subjects.append(SubjectObservation(pid, False, last.eye_origin, last.gaze_raw, last.face_width_px))
        return FrameObservation(self.stream_id, frame_seq, t_ms, subjects, caps, heat, depth, ingest_ms)

    def _run_pose(self, rgb, det, depth):
        self.stats["pose_runs"] += 1
        return self.pose(rgb, det.person_box)
