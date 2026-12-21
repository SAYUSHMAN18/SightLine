import time

import numpy as np

from sightline.perception.webcam import LocalWebcam


class FakeCapture:
    def __init__(self):
        self.settings = {}
        self.released = False

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.settings[prop] = value
        return True

    def read(self):
        time.sleep(0.005)
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    gaze_enabled = False
    gaze_estimation = "not_available_without_gaze_models"
    mode = "face_presence_only"

    def prepare(self):
        pass

    def detect(self, frame):
        return []


def test_webcam_requests_low_latency_capture_and_reports_stage_timings(monkeypatch):
    import sightline.perception.webcam as webcam_module

    capture = FakeCapture()
    monkeypatch.setattr(webcam_module.cv2, "VideoCapture", lambda *_: capture)
    webcam = LocalWebcam(FakeDetector())
    webcam.start()
    try:
        frame = webcam.latest_frame()
        assert frame is not None
        assert capture.settings[webcam_module.cv2.CAP_PROP_FPS] == 30
        assert capture.settings[webcam_module.cv2.CAP_PROP_BUFFERSIZE] == 1
        for key in ("capture_read_ms", "processing_ms", "encoding_ms", "loop_ms"):
            assert isinstance(frame[key], float)
            assert frame[key] >= 0
    finally:
        webcam.stop()
    assert capture.released
