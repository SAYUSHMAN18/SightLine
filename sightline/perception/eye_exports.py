"""Optional, reviewed ONNX eye heads. Never fall back silently to a different model."""

import math
from pathlib import Path

import cv2
import numpy as np

from .weights import verify_weight

SUPPORTED = ("l2cs-net", "capstare")


def expectation(logits):
    values = np.asarray(logits, np.float64).reshape(-1)
    if values.shape != (90,) or not np.all(np.isfinite(values)):
        raise ValueError("Expected 90 finite angle logits")
    prob = np.exp(values - values.max())
    return float(prob @ (np.arange(90) * 4.0 - 180.0) / prob.sum())


def decode(provider, raw):
    if provider == "l2cs-net":
        yaw, pitch = expectation(raw["yaw_logits"]), expectation(raw["pitch_logits"])
    elif provider == "capstare":
        yaw, pitch = np.degrees(np.asarray(raw["yaw_pitch_rad"]).reshape(2))
    else:
        raise ValueError("Unknown eye provider")
    if not np.isfinite([yaw, pitch]).all() or abs(yaw) > 180 or abs(pitch) > 90:
        raise ValueError("Invalid gaze angles")
    y, p = np.radians([yaw, pitch])
    # Input convention for exported models: yaw towards image right, pitch up, frontal = -Z.
    vector = [math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)]
    return {
        "gaze_angles_deg": [float(yaw), float(pitch)],
        "gaze_vector_model_xyz": vector,
        "gaze_status": "estimated",
        "eye_model": provider,
    }


class ExportedEye:
    def __init__(self, root, provider):
        import openvino as ov

        if provider not in SUPPORTED:
            raise ValueError("Unsupported gaze export")
        path = verify_weight(provider, Path(root) / provider / "model.onnx")
        self.provider = provider
        core = ov.Core()
        graph = core.read_model(path)
        self.side = 448 if provider == "l2cs-net" else 224
        expected = [1, 3, self.side, self.side]
        if len(graph.inputs) != 1 or list(graph.input().shape) != expected:
            raise ValueError(f"Expected one static RGB input of shape {expected}")
        required = {"yaw_logits", "pitch_logits"} if provider == "l2cs-net" else {"yaw_pitch_rad"}
        if {out.any_name for out in graph.outputs} != required:
            raise ValueError("Unexpected eye model outputs")
        self.model = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 3})
        self.names = required

    def predict(self, rgb, face):
        if not face or face.get("gaze_status") != "estimated":
            return face
        x, y, w, h = face["box_px"]
        resized = cv2.resize(rgb[y : y + h, x : x + w], (self.side, self.side)).astype(np.float32) / 255
        normalized = (resized - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], np.float32)
        output = self.model([tensor])
        return {**face, **decode(self.provider, {name: output[name] for name in self.names})}
