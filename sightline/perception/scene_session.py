"""Session-local real scene analysis. A calibrated lens is required for 3D fusion."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..pipeline.engine import SightLinePipeline
from ..privacy.consent import POLICY_ADULT
from .backend import Detection, EyeOut, ModelBackend
from .glue import sample_depth


def head_region(points, confidence, frame_wh):
    face = points[23:91][confidence[23:91] > 0.3]
    if len(face) < 12:
        return None
    low, high = face.min(axis=0), face.max(axis=0)
    radius = max(high - low) * 0.68
    if radius < 8:
        return None
    center = (low + high) / 2
    center[1] -= 0.2 * radius
    return np.concatenate([np.maximum(center - radius, 0), np.minimum(center + radius, frame_wh)])


def face_estimate(detector, frame, head):
    x0, y0, x1, y1 = head
    pad = 0.35 * max(x1 - x0, y1 - y0)
    left, top = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    crop = frame[top : int(y1 + pad), left : int(x1 + pad)]
    results = detector.detect(crop)
    if len(results) != 1:
        return None
    face = dict(results[0])
    x, y, w, h = face["box_px"]
    x, y = x + left, y + top
    if not (x0 <= x + w / 2 <= x1 and y0 <= y + h / 2 <= y1):
        return None
    face["box_px"] = [x, y, w, h]
    face["center_normalized"] = [(x + w / 2) / frame.shape[1], (y + h / 2) / frame.shape[0]]
    face["eye_boxes_px"] = [[i + left, j + top, a, b] for i, j, a, b in face.get("eye_boxes_px", [])]
    for eye in face.get("eyes") or []:
        for key in ("iris_px", "pupil_px"):
            if eye.get(key) is not None:
                u, v = eye[key]
                eye[key] = [u + left, v + top]
    return face


def eye_output(face):
    if not face or face.get("gaze_status") != "estimated":
        return EyeOut(np.array([0.0, 0.0, -1.0]), 0.0)
    # ADAS uses positive vertical for upward gaze. OpenCV camera Y points down.
    ray = np.asarray(face["gaze_vector_model_xyz"]) * [1.0, -1.0, 1.0]
    return EyeOut(ray / np.linalg.norm(ray), float(face["detection_confidence"]))


def peak(map_, probability):
    if probability < 0.5:
        return None
    y, x = np.unravel_index(map_.argmax(), map_.shape)
    return [float((x + 0.5) / map_.shape[1]), float((y + 0.5) / map_.shape[0])]


class SceneSession:
    def __init__(self, models, detector, calibration=None):
        self.models = models
        self.detector = detector
        self.calibration = calibration
        self.backend = None
        self.pipe = None
        self.pose_by_box = {}
        self.eyes = {}
        self.hits = {}
        self.inout = {}
        self.detections = []
        self.depth = None

    def _targets(self, rgb, heads):
        self.hits, self.inout = self.models.gaze_target(rgb, heads)
        return {key: hm for key, hm in self.hits.items() if self.inout[key] >= 0.5}

    def _configure(self, wh, K):
        self.backend = ModelBackend(
            K,
            wh,
            lambda image: self.detections,
            lambda image, b: self.eyes[tuple(b)],
            self._targets,
            lambda image: self.depth,
            lambda image, b: self.pose_by_box[tuple(b)],
            stream_id="scene",
            gate_cone=False,
        )
        self.pipe = SightLinePipeline(
            "scene", K, wh, {"policy_tag": POLICY_ADULT, "consent_ref_id": None, "age_context_minor": False}
        )

    def process(self, frame, seq):
        with self.models.lock:
            try:
                return self._process(frame, seq)
            finally:
                self.depth = None
                self.detections.clear()
                self.pose_by_box.clear()
                self.eyes.clear()
                self.hits.clear()
                self.inout.clear()

    def _process(self, frame, seq):
        start = time.perf_counter()
        timestamp = time.time_ns() / 1e6
        wh = frame.shape[1], frame.shape[0]
        if self.calibration:
            if tuple(self.calibration["image_size"]) != wh or not self.calibration["unlocks_stream"]:
                raise ValueError("Calibration does not match the session")
            K = np.array(self.calibration["K"], float)
            D = np.array(self.calibration["D"], float)
            frame = cv2.undistort(frame, K, D)
            if self.backend is None:
                self._configure(wh, K)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        people = []
        faces = []
        prompted = []
        detections = self.models.detector(rgb)
        if detections:
            self.depth = self.models.depth(rgb)
        for box, score in detections:
            coords, confidence = self.models.pose(rgb, box)
            head = head_region(coords, confidence, wh)
            z = sample_depth(self.depth, (box[:2] + box[2:]) / 2, wh)
            person = {
                "box_xyxy": np.rint(box).astype(int).tolist(),
                "score": round(score, 4),
                "landmarks": int((confidence > 0.3).sum()),
                "depth_m": round(z, 2) if np.isfinite(z) else None,
                "target_xy": None,
                "in_frame_probability": None,
            }
            people.append(person)
            if head is None:
                continue
            face = face_estimate(self.detector, frame, head)
            if face and self.models.eye is not None:
                face = self.models.eye.predict(rgb, face)
            if face:
                faces.append(face)
            self.eyes[tuple(head)] = eye_output(face)
            self.pose_by_box[tuple(box)] = (coords, confidence)
            self.detections.append(Detection(box, head))
            prompted.append(person)
        telemetry = None
        if self.backend:
            obs = self.backend.observe(rgb, timestamp, seq)
            obs.ingest_ms = (time.perf_counter() - start) * 1000
            telemetry = self.pipe.process(obs)
            keys = [s.person_id for s in obs.subjects if s.detected]
        else:
            self._targets(rgb, {i: d.head_box for i, d in enumerate(self.detections)})
            keys = range(len(prompted))
        for key, person in zip(keys, prompted):
            person["in_frame_probability"] = round(self.inout[key], 4)
            person["target_xy"] = peak(self.hits[key], self.inout[key])
        return {"people": people, "faces": faces, "telemetry": telemetry, "calibrated": bool(self.backend)}
