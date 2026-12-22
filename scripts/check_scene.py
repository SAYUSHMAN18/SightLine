"""Run the five pinned scene networks locally on a generated test pattern."""

import os
import time

import numpy as np

from sightline.perception.openvino_gaze import OpenVINOGazeEstimator
from sightline.perception.scene_models import SceneModels


def main():
    if os.environ.get("SIGHTLINE_ENV", "development") != "development":
        raise RuntimeError("This diagnostic requires a local development environment")
    import av

    start = time.perf_counter()
    models = SceneModels(os.environ["SIGHTLINE_SCENE_DIR"], production=False)
    eyes = OpenVINOGazeEstimator(os.environ.get("SIGHTLINE_OPENVINO_MODEL_DIR"), device="CPU")
    eyes.prepare()
    pattern = np.random.default_rng(42).integers(0, 256, (320, 320, 3), dtype=np.uint8)
    eyes.detect(pattern)
    boxes = models.detector(pattern)
    print("OpenVINO prepared. RF-DETR ran. Boxes on test pattern", len(boxes))
    points, conf = models.pose(pattern, [0, 0, 320, 320])
    depth = models.depth(pattern)
    maps, prob = models.gaze_target(pattern, {1: [96, 16, 180, 112]})
    for name, value, expected in (
        ("DWPose points", points, (133, 2)),
        ("DWPose confidence", conf, (133,)),
        ("Depth Anything", depth, (320, 320)),
        ("DINOv2 and Gaze-LLE", maps[1], (64, 64)),
    ):
        if value.shape != expected or not np.isfinite(value).all():
            raise RuntimeError(f"Unexpected {name} output")
        print(name, value.shape)
    if not 0 <= prob[1] <= 1:
        raise RuntimeError("Invalid in-frame probability")
    print(f"Scene smoke test passed in {time.perf_counter()-start:.1f}s. PyAV {av.__version__}.")
    print("Generated input only. This check measures neither accuracy nor release readiness.")


if __name__ == "__main__":
    main()
