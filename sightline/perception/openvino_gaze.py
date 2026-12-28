"""Local gaze direction inference using pinned Open Model Zoo models."""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .weights import WeightsRejected, verify_weight
from .iris import FILE as IRIS_FILE, IrisEstimator

MODEL_SPECS = {
    "face": ("face-detection-retail-0004", "data", "detection_out"),
    "landmarks": ("facial-landmarks-35-adas-0002", "data", "align_fc3"),
    "head_pose": ("head-pose-estimation-adas-0001", "data", None),
    "gaze": ("gaze-estimation-adas-0002", None, "gaze_vector"),
}
MODEL_FILES = tuple(
    (model_name, extension) for model_name, _, _ in MODEL_SPECS.values() for extension in ("xml", "bin")
)


class OpenVINOGazeError(RuntimeError):
    pass


def default_model_dir() -> Path:
    configured = os.environ.get("SIGHTLINE_OPENVINO_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "models" / "openvino"


def model_assets_available(model_dir: str | Path) -> bool:
    root = Path(model_dir)
    paths = [root / name / "FP16" / f"{name}.{ext}" for name, ext in MODEL_FILES]
    present = [path.is_file() for path in paths]
    if any(present) and not all(present):
        missing = [str(path) for path, exists in zip(paths, present) if not exists]
        raise OpenVINOGazeError("Incomplete gaze model bundle; missing: " + ", ".join(missing))
    return all(present)


def gaze_angles_deg(vector: np.ndarray) -> tuple[float, float]:
    """Use Open Model Zoo's gaze-vector-to-angle convention."""
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("gaze vector must be finite and non-zero")
    x, y, z = (float(value) / norm for value in vector)
    yaw = 90.0 + math.degrees(math.atan2(z, x))
    pitch = 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, y))))
    return yaw, pitch


def face_quality(face_bgr: np.ndarray) -> str | None:
    """Conservative camera setup hints, independent of detector confidence.

    Normalize the crop before measuring detail. Use the brighter part of the
    eye band for exposure so that dark hair/background have less influence.
    These are provisional thresholds, not probabilities of gaze accuracy.
    """
    if min(face_bgr.shape[:2]) < 72:
        return "face_too_small"
    patch = cv2.resize(face_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    band = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[18:58, 15:-15]
    if np.count_nonzero(band >= 48) < band.size * 0.05:
        return "low_light"
    if np.count_nonzero(band >= 250) > band.size * 0.65:
        return "overexposed"
    if cv2.Laplacian(band, cv2.CV_32F).var() < 16.0:
        return "low_detail"
    return None


class OpenVINOGazeEstimator:
    """One-face local gaze pipeline; loaded once and kept warm for the camera session."""

    gaze_enabled = True
    mode = "openvino_gaze_experimental"
    gaze_estimation = "openvino_adas_experimental"
    model_name = "Intel Open Model Zoo gaze-estimation-adas-0002"

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None,
                 *, evaluate_iris: bool = False) -> None:
        self.model_dir = Path(model_dir or default_model_dir()).expanduser().resolve()
        self.iris_enabled = evaluate_iris and (self.model_dir / IRIS_FILE).is_file()
        self.iris = None
        self.requested_device = device or os.environ.get("SIGHTLINE_OPENVINO_DEVICE") or "CPU"
        self._lock = threading.RLock()
        self.device: str | None = None
        self.device_fallback_reason: str | None = None
        self._compiled: dict[str, tuple[Any, Any, dict[str, Any], dict[str, Any]]] = {}

    def prepare(self) -> None:
        with self._lock:
            self._prepare()

    def _prepare(self) -> None:
        if self._compiled:
            return
        if not model_assets_available(self.model_dir):
            raise OpenVINOGazeError(
                f"Gaze models are missing; run `python -m scripts.download_gaze_models` "
                f"or set SIGHTLINE_OPENVINO_MODEL_DIR. Expected files under {self.model_dir}"
            )
        try:
            from openvino import Core

            core = Core()
            for key, (model_name, _, _) in MODEL_SPECS.items():
                model_dir = self.model_dir / model_name / "FP16"
                for extension in ("xml", "bin"):
                    verify_weight(
                        f"openvino-{model_name}-fp16-{extension}",
                        model_dir / f"{model_name}.{extension}",
                    )
            selected = self.requested_device
            auto = selected.upper() == "AUTO"
            if auto:
                selected = "GPU" if "GPU" in core.available_devices else "CPU"
            try:
                compiled = self._compile(core, selected)
            except RuntimeError as exc:
                if not auto or selected != "GPU":
                    raise
                self.device_fallback_reason = f"GPU initialization failed; using CPU: {exc}"
                selected = "CPU"
                compiled = self._compile(core, selected)
            if self.iris_enabled:
                self.iris = IrisEstimator(core, self.model_dir / IRIS_FILE)
            self.device = selected
            self._compiled = compiled
        except (ImportError, WeightsRejected, OpenVINOGazeError):
            raise
        except Exception as exc:
            raise OpenVINOGazeError(f"Could not load OpenVINO gaze models: {exc}") from exc

    def _compile(
        self, core: Any, device: str
    ) -> dict[str, tuple[Any, Any, dict[str, Any], dict[str, Any]]]:
        cache_dir = Path(os.getenv("SIGHTLINE_MODEL_CACHE", self.model_dir / ".cache")) / device.lower()
        cache_dir.mkdir(parents=True, exist_ok=True)
        config = {"CACHE_DIR": str(cache_dir), "PERFORMANCE_HINT": "LATENCY"}
        if device.upper() == "CPU":
            # Leave room for video capture and the browser on a laptop.
            config["INFERENCE_NUM_THREADS"] = min(4, os.cpu_count() or 1)
        core.set_property(device, config)
        compiled: dict[str, tuple[Any, Any, dict[str, Any], dict[str, Any]]] = {}
        for key, (model_name, _, _) in MODEL_SPECS.items():
            path = self.model_dir / model_name / "FP16" / f"{model_name}.xml"
            compiled_model = core.compile_model(core.read_model(str(path)), device)
            inputs = {name: port for port in compiled_model.inputs for name in port.get_names()}
            outputs = {name: port for port in compiled_model.outputs for name in port.get_names()}
            compiled[key] = (compiled_model, compiled_model.create_infer_request(), inputs, outputs)
        return compiled

    def _infer(self, key: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        _, request, input_ports, output_ports = self._compiled[key]
        result = request.infer({input_ports[name]: value for name, value in inputs.items()})
        return {name: np.asarray(result[port]) for name, port in output_ports.items()}

    @staticmethod
    def _image_tensor(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        resized = image if image.shape[1::-1] == size else cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)

    @staticmethod
    def _face_box(row: np.ndarray, width: int, height: int) -> list[int] | None:
        x0, y0, x1, y1 = (
            int(round(float(row[index]) * extent))
            for index, extent in ((3, width), (4, height), (5, width), (6, height))
        )
        box_width, box_height = x1 - x0, y1 - y0
        if box_width < 20 or box_height < 20:
            return None
        x0 -= round(0.067 * box_width)
        y0 -= round(0.028 * box_height)
        box_width += round(0.15 * box_width)
        box_height += round(0.13 * box_height)
        if box_width < box_height:
            x0 -= (box_height - box_width) // 2
            box_width = box_height
        else:
            y0 -= (box_width - box_height) // 2
            box_height = box_width
        x1, y1 = x0 + box_width, y0 + box_height
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return [x0, y0, x1 - x0, y1 - y0]

    @staticmethod
    def _eye_crop(
        frame: np.ndarray, first: np.ndarray, second: np.ndarray, roll_deg: float
    ) -> tuple[np.ndarray, list[int]] | None:
        eye_size = int(round(1.8 * float(np.linalg.norm(first - second))))
        if eye_size < 8:
            return None
        center = (first + second) / 2
        x0, y0 = int(round(center[0] - eye_size / 2)), int(round(center[1] - eye_size / 2))
        x1, y1 = x0 + eye_size, y0 + eye_size
        height, width = frame.shape[:2]
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            return None
        crop = frame[y0:y1, x0:x1]
        crop = cv2.resize(crop, (60, 60), interpolation=cv2.INTER_CUBIC)
        matrix = cv2.getRotationMatrix2D((30, 30), roll_deg, 1.0)
        crop = cv2.warpAffine(crop, matrix, (60, 60), borderMode=cv2.BORDER_REPLICATE)
        return crop, [x0, y0, eye_size, eye_size]

    def detect(self, frame_bgr: np.ndarray, *, eye_detail: bool = True) -> list[dict]:
        # InferRequest buffers belong to this instance. Serialize the whole prediction.
        with self._lock:
            return self._detect(frame_bgr, eye_detail=eye_detail)

    def _detect(self, frame_bgr: np.ndarray, *, eye_detail: bool = True) -> list[dict]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("webcam frame must be a three-channel BGR image")
        self.prepare()
        height, width = frame_bgr.shape[:2]

        detection = self._infer("face", {"data": self._image_tensor(frame_bgr, (300, 300))})[
            "detection_out"
        ].reshape(-1, 7)
        rows = detection[np.isfinite(detection).all(axis=1) & (detection[:, 0] >= 0) & (detection[:, 2] >= 0.5)]
        if not len(rows):
            return []
        boxes = [(row, self._face_box(row, width, height)) for row in rows]
        valid = [(row, box) for row, box in boxes if box is not None]
        if len(valid) > 1:
            # Do not switch subjects during personal calibration.
            return [{"box_px": box, "gaze_status": "multiple_faces"} for _, box in valid[:12]]
        if not valid:
            return []
        row, box = valid[0]
        x, y, box_width, box_height = box
        face_crop = frame_bgr[y : y + box_height, x : x + box_width]
        if face_crop.size == 0:
            return []

        result = {
            "box_px": box,
            "center_normalized": [
                round((x + box_width / 2) / width, 4),
                round((y + box_height / 2) / height, 4),
            ],
            "detection_confidence": round(float(row[2]), 4),
            "gaze_status": face_quality(face_crop),
            "head_pose_deg": None,
            "gaze_vector_model_xyz": None,
            "gaze_angles_deg": None,
            "eye_boxes_px": [],
        }
        if result["gaze_status"]:
            return [result]

        face_tensor = self._image_tensor(face_crop, (60, 60))
        landmarks = self._infer("landmarks", {"data": face_tensor})["align_fc3"].reshape(35, 2)
        landmarks[:, 0] = landmarks[:, 0] * box_width + x
        landmarks[:, 1] = landmarks[:, 1] * box_height + y

        pose_outputs = self._infer("head_pose", {"data": face_tensor})
        pose = np.asarray(
            [
                float(pose_outputs["angle_y_fc"].reshape(-1)[0]),
                float(pose_outputs["angle_p_fc"].reshape(-1)[0]),
                float(pose_outputs["angle_r_fc"].reshape(-1)[0]),
            ],
            dtype=np.float32,
        )

        if not np.isfinite(landmarks).all() or not np.isfinite(pose).all():
            return [{"box_px": box, "gaze_status": "invalid_model_output"}]
        left = self._eye_crop(frame_bgr, landmarks[0], landmarks[1], float(pose[2]))
        right = self._eye_crop(frame_bgr, landmarks[2], landmarks[3], float(pose[2]))
        result["head_pose_deg"] = [round(float(value), 2) for value in pose]
        if left is None or right is None:
            result["gaze_status"] = "eyes_out_of_frame"
            return [result]

        left_crop, left_box = left
        right_crop, right_box = right
        result["eye_boxes_px"] = [left_box, right_box]
        if eye_detail and self.iris is not None:
            eyes = self.iris.predict(frame_bgr, landmarks)
            result["eyes"] = eyes
            if eyes is None:
                result["gaze_status"] = "eyes_uncertain"
                return [result]
            openings = [eye["openness"] for eye in eyes]
            if min(openings) < .15:
                result["gaze_status"] = "eyes_closed" if max(openings) < .15 else "eyes_uncertain"
                return [result]
        gaze_output = self._infer(
            "gaze",
            {
                "left_eye_image": self._image_tensor(left_crop, (60, 60)),
                "right_eye_image": self._image_tensor(right_crop, (60, 60)),
                "head_pose_angles": np.ascontiguousarray([[pose[0], pose[1], 0]], dtype=np.float32),
            },
        )["gaze_vector"].reshape(-1)
        norm = float(np.linalg.norm(gaze_output))
        if not math.isfinite(norm) or norm < 1e-8 or not np.all(np.isfinite(gaze_output)):
            result["gaze_status"] = "invalid_model_output"
            return [result]

        gaze = gaze_output / norm
        roll_radians = math.radians(float(pose[2]))
        cosine, sine = math.cos(roll_radians), math.sin(roll_radians)
        gaze[0], gaze[1] = (
            gaze[0] * cosine + gaze[1] * sine,
            -gaze[0] * sine + gaze[1] * cosine,
        )
        angles = gaze_angles_deg(gaze)
        result.update(
            gaze_status="estimated",
            gaze_vector_model_xyz=[round(float(value), 5) for value in gaze],
            gaze_angles_deg=[round(value, 2) for value in angles],
        )
        return [result]
