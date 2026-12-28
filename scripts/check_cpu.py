"""Offline CPU check. No camera, file uploads or server required."""

import os
import time

import numpy as np

from sightline.perception.openvino_gaze import OpenVINOGazeEstimator


def main():
    model = OpenVINOGazeEstimator(device="CPU", evaluate_iris=os.getenv("SIGHTLINE_IRIS","1")=="1")
    start = time.perf_counter()
    model.prepare()
    print(f"Verified and compiled {4 + int(model.iris_enabled)} models on {model.device} in {time.perf_counter()-start:.1f} s.")
    # A blank frame alone would exercise only the face detector. Run the
    # remaining networks directly with generated inputs as a separate check.
    patch = np.full((1, 3, 60, 60), 127, np.float32)
    for name, inputs in (
        ("landmarks", {"data": patch}),
        ("head_pose", {"data": patch}),
        ("gaze", {"left_eye_image": patch, "right_eye_image": patch,
                  "head_pose_angles": np.zeros((1, 3), np.float32)}),
    ):
        outputs = model._infer(name, inputs)
        if not outputs or not all(np.isfinite(x).all() for x in outputs.values()):
            raise RuntimeError(f"Invalid output from {name}")
    blank = np.zeros((480, 640, 3), np.uint8)
    if model.iris:
        model.iris.predict(blank, np.array([[220,210],[255,210],[350,210],[385,210]], float))
        print("Iris and eyelid model ran on two generated eye crops.")
    else:
        print("Basic mode. Iris and blink signals are disabled or missing.")
    model.detect(blank)
    elapsed = []
    for _ in range(20):
        start = time.perf_counter()
        if model.detect(blank):
            raise RuntimeError("Unexpected detection on blank frame")
        elapsed.append((time.perf_counter() - start) * 1000)
    print(f"CPU check passed. Blank-frame detection median {np.median(elapsed):.1f} ms.")
    print("Generated inputs only. Use the 15 s camera check for live speed and Validate for mapping error.")


if __name__ == "__main__":
    main()
