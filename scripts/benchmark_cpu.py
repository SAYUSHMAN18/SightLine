"""Compare warmed CPU paths on one local test image without starting a server."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from openvino import Core

from sightline.perception.eye_exports import expectation
from sightline.perception.openvino_gaze import OpenVINOGazeEstimator
from sightline.perception.weights import verify_weight


def mobileone_runner(path, crop):
    """Isolated timing experiment. Never select an unreviewed checkpoint for live input."""
    if os.getenv("SIGHTLINE_ENV", "development") != "development":
        raise RuntimeError("MobileOne benchmark is development-only")
    core = Core()
    path = verify_weight("yakhyo-mobileone-s0", path, require_cleared=False)
    graph = core.read_model(str(path))
    if (len(graph.inputs) != 1 or list(graph.input().shape) != [1, 3, 448, 448]
            or {p.any_name for p in graph.outputs} != {"yaw", "pitch"}
            or any(list(p.shape) != [1, 90] for p in graph.outputs)):
        raise ValueError("Unexpected MobileOne interface")
    net = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": min(4, os.cpu_count() or 1)})
    request = net.create_infer_request()
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)

    def run():
        rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (448, 448))
        batch = (rgb.astype(np.float32) / 255. - mean) / std
        outputs = request.infer([np.ascontiguousarray(batch.transpose(2, 0, 1)[None])])
        return [expectation(outputs[k]) for k in ("yaw", "pitch")]

    return run


def main():
    if os.getenv("SIGHTLINE_ENV", "development") != "development":
        raise RuntimeError("Run only in development")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Public test image or one consenting adult")
    parser.add_argument("--mobileone", type=Path, help="Local MobileOne S0 ONNX release for crop timing")
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args()
    if not 10 <= args.runs <= 1000:
        parser.error("Use 10 to 1000 runs")
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error("Cannot open test image")
    h, w = frame.shape[:2]
    scale = min(640 / w, 480 / h, 1.)
    frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
    basic = OpenVINOGazeEstimator(device="CPU")
    detail = OpenVINOGazeEstimator(device="CPU", evaluate_iris=True)
    faces = basic.detect(frame)
    if len(faces) != 1 or faces[0]["gaze_status"] != "estimated":
        parser.error("Use one clearly visible face")
    if not detail.iris_enabled:
        parser.error("Missing iris model")
    x, y, width, height = faces[0]["box_px"]
    jobs = {"basic_frame": lambda: basic.detect(frame), "iris_frame": lambda: detail.detect(frame)}
    if args.mobileone:
        jobs["mobileone_crop_only"] = mobileone_runner(args.mobileone, frame[y:y+height, x:x+width])
    times = {k: [] for k in jobs}
    for i in range(args.runs + 5):
        for name in (list(jobs) if i % 2 else list(reversed(jobs))):
            start = time.perf_counter()
            result = jobs[name]()
            elapsed = 1000. * (time.perf_counter() - start)
            if name.endswith("_frame") and (len(result) != 1 or result[0]["gaze_status"] != "estimated"):
                raise RuntimeError(f"Missing estimate in {name}")
            if i >= 5:
                times[name].append(elapsed)
    print(json.dumps({"runs": args.runs, "size": list(frame.shape[1::-1]),
                      "timing_ms": {name: dict(zip(("median", "p95"), np.percentile(t, [50, 95]).round(2).tolist()))
                                    for name, t in times.items()}}, indent=2))


if __name__ == "__main__":
    main()
