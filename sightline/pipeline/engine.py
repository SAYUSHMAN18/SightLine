"""Per-frame SightLine pipeline: filter -> uncertainty -> cone-gated fusion -> FSM -> telemetry JSON.
CPU reference of PRD Sec 6 stages 4-5; model inference sits behind PerceptionBackend."""
from __future__ import annotations
import math, time
import numpy as np
from .types import FrameObservation, SubjectObservation
from .. import constants as C
from ..core.capsules import Capsule
from ..core.degradation import DegradationGovernor, POLICIES
from ..core.fsm import GazeFSM, GazeState
from ..core.geometry import geodesic_angle
from ..core.one_euro import SphericalOneEuroFilter
from ..core.raycast import FusionParams, fuse_subject
from ..core.uncertainty import angular_uncertainty_deg


def _round(x, n=4):
    return [round(float(v), n) for v in x]


class SightLinePipeline:
    def __init__(self, stream_id: str, K: np.ndarray, image_wh: tuple[int, int], consent_context: dict,
                 governor: DegradationGovernor | None = None, on_event=None,
                 fusion: FusionParams | None = None):
        self.stream_id, self.K, self.image_wh = stream_id, K, image_wh
        self.consent_context = consent_context
        self.gov = governor or DegradationGovernor()
        self.on_event = on_event or (lambda e: None)
        self.fusion = fusion or FusionParams()
        self._filters: dict[int, SphericalOneEuroFilter] = {}
        self._fsms: dict[int, GazeFSM] = {}
        self._prev_hit: dict[int, tuple] = {}
        self._cap_prev: dict = {}
        self._cache_depth = None
        self._cache_heat: dict[int, np.ndarray] = {}
        self._n = 0
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ gating (FR-09, Fig 6)
    def _gate_capsules(self, caps: list[Capsule], o: np.ndarray, v: np.ndarray, theta_deg: float,
                       subj_id: int, tier: int) -> list[Capsule]:
        pol = POLICIES[tier]
        if pol.dwpose == "bbox_only":                      # L4: head-box fallback only
            return [c for c in caps if c.zone_id == "Z01"]
        half = math.radians(self.fusion.phi_max_deg + theta_deg)
        by_person: dict[int, list[Capsule]] = {}
        for c in caps:
            if c.person_id != subj_id:
                by_person.setdefault(c.person_id, []).append(c)
        scored = []
        for pid, cs in by_person.items():                  # cone-gate whole bodies on their centroid direction
            cen = np.mean([c.mid for c in cs], axis=0) - o
            ang = geodesic_angle(v, cen / (np.linalg.norm(cen) + 1e-9))
            if ang <= half:
                scored.append((ang, pid, cs))
        scored.sort(key=lambda s: s[0])
        if pol.dwpose == "top1_active":
            scored = scored[:1]
        out = [c for _, _, cs in scored for c in cs]
        if not pol.micro_zones:
            out = [c for c in out if not (c.sub_zone and c.sub_zone.startswith("face_"))]
        return out

    def process(self, obs: FrameObservation, metrics: dict | None = None) -> dict:
        t0 = time.perf_counter()
        self._n += 1
        t_s, t_ms = obs.timestamp_ms / 1000.0, obs.timestamp_ms
        if metrics is not None:
            self.gov.update(t_s, gpu_util_pct=metrics.get("gpu_util_pct", 0.0), temp_c=metrics.get("temp_c", 0.0),
                            latency_ms=metrics.get("latency_ms", 0.0))
        tier = self.gov.tier
        pol = POLICIES[tier]

        # cadence-controlled inputs (L2: /2, L3: gazelle /3 + cached depth plane, L4: suspended)
        if pol.depth == "disabled":
            depth = None
        elif pol.depth in ("cadence_2",) and self._n % 2 == 0 and self._cache_depth is not None:
            depth = self._cache_depth
        elif pol.depth == "cached_plane" and self._cache_depth is not None:
            depth = self._cache_depth
        else:
            depth = obs.depth_map; self._cache_depth = depth if depth is not None else self._cache_depth

        # Evict sessions that have already left the backend's lost-track grace window.
        present={subject.person_id for subject in obs.subjects}
        for cache in (self._filters,self._fsms,self._prev_hit,self._cache_heat):
            for missing in cache.keys()-present:
                del cache[missing]
        for key in tuple(self._cap_prev):
            if key[0] not in present and not any(c.person_id==key[0] for c in obs.capsules):
                del self._cap_prev[key]
        subjects_out, bodies_parsed = [], 0
        for s in obs.subjects:
            filt = self._filters.setdefault(s.person_id, SphericalOneEuroFilter())
            fsm = self._fsms.setdefault(s.person_id, GazeFSM())
            was_oof = fsm.state == GazeState.OUT_OF_FRAME
            face_px_ok = s.face_width_px >= C.UNC_MIN_FACE_PX
            conf = s.conf if face_px_ok else 0.0                       # L4 rule: never fabricate when head vanishes
            ray = filt.step(s.gaze_raw, t_s) if s.detected else (filt.v_prev if filt.v_prev is not None else s.gaze_raw)
            theta = angular_uncertainty_deg(s.face_width_px, s.yaw_deg, s.pitch_deg, s.blur, tier)

            prev = self._prev_hit.get(s.person_id)
            moving = bool(prev and prev[3])
            out = fsm.step(t_ms, omega_deg_s=filt.omega_filt_deg_s, ear=s.ear, conf=conf, detected=s.detected,
                           target_moving=moving, target_key=(prev[0], prev[1]) if prev else None,
                           omega_raw_deg_s=filt.omega_raw_deg_s if s.detected else None, ray=ray,
                           dispersion_thresh_deg=max(C.FSM_DISPERSION_MIN_DEG, C.FSM_DISPERSION_UNC_FACTOR * theta))
            if was_oof and fsm.state != GazeState.OUT_OF_FRAME:
                self.on_event({"type": "track_reset", "person_id": s.person_id, "stream_id": self.stream_id})
                filt.reset()

            hit_json, hit_obj = None, None
            if not out.suppress_ray and s.detected:
                caps = self._gate_capsules(obs.capsules, s.eye_origin, ray, theta, s.person_id, tier)
                bodies_parsed += len({c.person_id for c in caps})
                if pol.gazelle_cadence == 0:
                    hm = None
                elif self._n % pol.gazelle_cadence == 0 or s.person_id not in self._cache_heat:
                    hm = obs.heatmaps.get(s.person_id); 
                    if hm is not None: self._cache_heat[s.person_id] = hm
                else:
                    hm = self._cache_heat.get(s.person_id)
                hit_obj = fuse_subject(s.eye_origin, ray, theta, caps, s.person_id, K=self.K, image_wh=self.image_wh,
                                       heatmap=hm, depth_map=depth, params=self.fusion)
                hit_json = hit_obj.to_json()
                if out.state in (GazeState.SACCADE,):                  # faded transition vector: suppress zone hit
                    hit_json["fusion_score"] = hit_json["fusion_score"]
                p_pt = np.array(hit_obj.hit_point_3d_m) if hit_obj.hit_point_3d_m else None
                moving_tgt = False
                if hit_obj.target_type == "human_capsule":
                    # target motion = motion of the attended capsule itself (NOT the noisy hit point)
                    cap = next((c for c in caps if c.person_id == hit_obj.target_person_id and c.zone_id == hit_obj.zone_id
                                and c.sub_zone == hit_obj.sub_zone), None)
                    if cap is not None:
                        key = (cap.person_id, cap.zone_id, cap.sub_zone)
                        pm = self._cap_prev.get(key)
                        if pm is not None and t_ms > pm[1]:
                            moving_tgt = float(np.linalg.norm(cap.mid - pm[0])) / ((t_ms - pm[1]) / 1000.0) > C.TARGET_MOVING_SPEED_M_S
                        self._cap_prev[key] = (cap.mid.copy(), t_ms)
                self._prev_hit[s.person_id] = (hit_obj.target_person_id, hit_obj.zone_id, p_pt, moving_tgt, t_ms)
            elif s.person_id in self._prev_hit and out.state in (GazeState.OCCLUDED_ABSTAIN, GazeState.OUT_OF_FRAME):
                self._prev_hit.pop(s.person_id, None)

            subjects_out.append({
                "person_id": s.person_id,
                "eye_origin_3d_m": _round(s.eye_origin, 4),
                "gaze_unit_vec_3d": None if out.suppress_ray else _round(ray, 4),
                "angular_uncertainty_deg": round(theta, 3),
                "eye_state": out.state.value,
                "dwell_ms": int(round(out.dwell_ms)),
                "ear_score": round(s.ear, 3),
                "blink_count": fsm.blink_count,
                "hit": None if (out.suppress_ray or out.state == GazeState.BLINK and hit_json is None) else hit_json,
            })
        self.last_stats = {"bodies_parsed": bodies_parsed, "tier": tier}
        latency = obs.ingest_ms + (time.perf_counter() - t0) * 1000.0
        return {"schema_version": C.SCHEMA_VERSION, "stream_id": obs.stream_id, "frame_seq": obs.frame_seq,
                "timestamp_ms": int(obs.timestamp_ms), "latency_ms": round(latency, 2),
                "degradation_level": f"L{tier}", "coordinate_frame": C.COORDINATE_FRAME, "privacy_mode": C.PRIVACY_MODE,
                "consent_context": self.consent_context, "subjects": subjects_out}
