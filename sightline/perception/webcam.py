"""Local webcam capture and per-frame perception for the laptop demo."""
from __future__ import annotations

import base64
import sys
import threading
from pathlib import Path
import time
from collections import deque
from typing import Protocol

import cv2
import numpy as np


class WebcamUnavailable(RuntimeError):
    pass


class WebcamProcessor(Protocol):
    gaze_enabled: bool
    mode: str
    gaze_estimation: str

    def prepare(self) -> None: ...
    def detect(self, frame_bgr: np.ndarray) -> list[dict]: ...


class WebcamFaceDetector:
    gaze_enabled = False
    mode = "face_presence_only"
    gaze_estimation = "not_available_without_gaze_models"

    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            raise RuntimeError(
                "OpenCV frontal-face cascade is missing; install opencv-python-headless<5"
            )
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load OpenCV face cascade: {cascade_path}")
        self._lock = threading.Lock()

    def prepare(self) -> None:
        return

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("webcam frame must be a three-channel BGR image")

        height, width = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        detection_width = min(width, 320)
        detection_height = max(1, round(height * detection_width / width))
        if detection_width != width:
            gray = cv2.resize(
                gray,
                (detection_width, detection_height),
                interpolation=cv2.INTER_AREA,
            )
        scale_x = width / detection_width
        scale_y = height / detection_height
        with self._lock:
            boxes = self._cascade.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(max(18, round(36 / scale_x)), max(18, round(36 / scale_y))),
            )

        faces = []
        for x, y, box_width, box_height in sorted(
            boxes, key=lambda box: int(box[2]) * int(box[3]), reverse=True
        )[:12]:
            x, y = round(int(x) * scale_x), round(int(y) * scale_y)
            box_width, box_height = round(int(box_width) * scale_x), round(int(box_height) * scale_y)
            faces.append(
                {
                    "box_px": [int(x), int(y), int(box_width), int(box_height)],
                    "center_normalized": [
                        round((float(x) + float(box_width) / 2) / width, 4),
                        round((float(y) + float(box_height) / 2) / height, 4),
                    ],
                }
            )
        return faces


class LocalWebcam:
    def __init__(
        self,
        detector: WebcamProcessor,
        device_index: int = 0,
        idle_timeout_s: float = 5.0,
    ) -> None:
        self._detector = detector
        self._device_index = device_index
        self._idle_timeout_s = idle_timeout_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._first_frame = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._latest: dict | None = None
        self._last_error: str | None = None
        self._last_request = 0.0
        self._sequence = 0
        self._capture_times: deque[float] = deque(maxlen=20)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def mode(self) -> str:
        return self._detector.mode

    @property
    def gaze_enabled(self) -> bool:
        return self._detector.gaze_enabled

    @property
    def model_name(self) -> str | None:
        return getattr(self._detector, "model_name", None)

    @property
    def inference_device(self) -> str | None:
        return getattr(self._detector, "device", None)

    def start(self) -> bool:
        with self._lock:
            if self._running:
                return False
            try:
                self._detector.prepare()
            except Exception as exc:
                raise WebcamUnavailable(f"Webcam inference could not initialize: {exc}") from exc
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            capture = cv2.VideoCapture(self._device_index, backend)
            if not capture.isOpened():
                capture.release()
                raise WebcamUnavailable(
                    f"Could not open webcam device {self._device_index}; check that it is connected and not in use"
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._stop.clear()
            self._first_frame.clear()
            self._latest = None
            self._last_error = None
            self._last_request = time.monotonic()
            self._sequence = 0
            self._capture_times.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(capture,),
                name="sightline-local-webcam",
                daemon=True,
            )
            self._thread.start()

        if not self._first_frame.wait(timeout=15):
            self.stop()
            raise WebcamUnavailable("Webcam opened but did not produce a frame within 15 seconds")
        with self._lock:
            error = self._last_error
            running = self._running
        if error:
            self.stop()
            raise WebcamUnavailable(error)
        if not running:
            raise WebcamUnavailable("Webcam capture stopped before its first frame")
        return True

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            if thread is None:
                self._running = False
                self._latest = None
                return
            self._stop.set()

        if thread is not threading.current_thread():
            thread.join(timeout=5)
        if thread.is_alive():
            raise WebcamUnavailable("Timed out while stopping webcam capture")
        with self._lock:
            self._thread = None
            self._running = False
            self._latest = None

    def latest_frame(self) -> dict | None:
        with self._lock:
            if not self._running or self._latest is None:
                return None
            self._last_request = time.monotonic()
            return dict(self._latest)

    def _capture_loop(self, capture: cv2.VideoCapture) -> None:
        try:
            while not self._stop.is_set():
                loop_started = time.perf_counter()
                with self._lock:
                    if time.monotonic() - self._last_request > self._idle_timeout_s:
                        break
                read_started = time.perf_counter()
                ok, frame = capture.read()
                capture_read_ms = round((time.perf_counter() - read_started) * 1000, 2)
                if not ok:
                    with self._lock:
                        self._last_error = "Could not read a frame from the webcam"
                    break

                height, width = frame.shape[:2]
                scale = min(640 / width, 480 / height, 1.0)
                if scale < 1:
                    frame = cv2.resize(
                        frame,
                        (round(width * scale), round(height * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                height, width = frame.shape[:2]
                started = time.perf_counter()
                faces = self._detector.detect(frame)
                processing_ms = round((time.perf_counter() - started) * 1000, 2)
                encode_started = time.perf_counter()
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72]
                )
                encoding_ms = round((time.perf_counter() - encode_started) * 1000, 2)
                if not encoded_ok:
                    with self._lock:
                        self._last_error = "Could not encode the webcam preview frame"
                    break

                now = time.monotonic()
                with self._lock:
                    self._sequence += 1
                    self._capture_times.append(now)
                    fps = 0.0
                    if len(self._capture_times) > 1:
                        elapsed = self._capture_times[-1] - self._capture_times[0]
                        fps = (len(self._capture_times) - 1) / elapsed if elapsed > 0 else 0.0
                    self._latest = {
                        "schema_version": "sightline.webcam.v1",
                        "frame_seq": self._sequence,
                        "capture_fps": round(fps, 1),
                        "processing_ms": processing_ms,
                        "capture_read_ms": capture_read_ms,
                        "encoding_ms": encoding_ms,
                        "loop_ms": round((time.perf_counter() - loop_started) * 1000, 2),
                        "frame_size_px": [width, height],
                        "mode": self._detector.mode,
                        "gaze_estimation": self._detector.gaze_estimation,
                        "inference_device": getattr(self._detector, "device", None),
                        "faces": faces,
                        "preview_jpeg_base64": base64.b64encode(encoded).decode("ascii"),
                    }
                self._first_frame.set()
        except Exception as exc:
            with self._lock:
                self._last_error = f"Webcam processing failed: {exc}"
        finally:
            capture.release()
            with self._lock:
                self._running = False
                self._latest = None
                self._thread = None
            self._first_frame.set()
