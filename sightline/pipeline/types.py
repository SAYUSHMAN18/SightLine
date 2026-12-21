from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Protocol
import numpy as np
from ..core.capsules import Capsule


@dataclass
class SubjectObservation:
    """Per-tracked-person output of detection + Stream A (eye-vector) for one frame."""
    person_id: int
    detected: bool
    eye_origin: np.ndarray                 # (3,) metres, camera frame
    gaze_raw: np.ndarray                   # (3,) unit vector (unfiltered)
    face_width_px: float
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    blur: float = 0.0
    ear: float = 0.30
    conf: float = 0.9


@dataclass
class FrameObservation:
    stream_id: str
    frame_seq: int
    timestamp_ms: float
    subjects: list[SubjectObservation]
    capsules: list[Capsule]                # built from DWPose (Stream B) for ALL bodies in view
    heatmaps: dict = field(default_factory=dict)      # person_id -> (h,w) Gaze-LLE probability map
    depth_map: Optional[np.ndarray] = None            # (h,w) metric Z
    ingest_ms: float = 0.0
    truth: dict = field(default_factory=dict)         # eval only: ground truth per subject


class PerceptionBackend(Protocol):
    """Anything that turns pixels (or a simulation) into FrameObservations. Real model adapters
    (RF-DETR, L2CS/CapStARE, Gaze-LLE, Depth-Anything-V2-Small, DWPose) implement this."""
    def frames(self): ...


class BackendUnavailable(RuntimeError):
    pass
