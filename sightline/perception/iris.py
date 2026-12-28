"""CPU-only eye detail for local evaluation. All positions use source pixels."""
from __future__ import annotations

import cv2
import numpy as np

from .weights import verify_weight

MODEL = "mediapipe-iris-landmark"
FILE = "iris_landmark.tflite"
SIDE = 64
GRID_Y, GRID_X = np.mgrid[:SIDE, :SIDE].astype(np.float32)


def _pupil(gray, center, radius, native_scale):
    """Dark centroid inside the inferred iris. Abstain on tiny, uniform or split regions."""
    if radius * native_scale < 3.0:
        return None
    x, y = center
    inside = (GRID_X - x) ** 2 + (GRID_Y - y) ** 2 <= (radius * .78) ** 2
    values = gray[inside]
    if values.size < 24:
        return None
    low, high = np.percentile(values, [10, 80])
    if high - low < 9:
        return None
    mask = (inside & (gray <= low + (high - low) * .28)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[k, cv2.CC_STAT_AREA]
    if (area < 4 or area < mask.sum() * .65 or area > values.size * .58
            or np.linalg.norm(centers[k] - center) > radius * .48):
        return None
    return centers[k]


def describe_eye(rgb, lids, iris, to_frame):
    """Both patches have the same orientation. Output can be missing for either eye."""
    if not (np.isfinite(lids).all() and np.isfinite(iris).all()):
        return None
    axis = lids[8] - lids[0]
    span = float(np.linalg.norm(axis))
    if not 13 <= span <= 47:
        return None
    normal = np.array([-axis[1], axis[0]]) / span
    aperture = float(np.mean((lids[3:6] - lids[11:14]) @ normal)) / span
    center = iris[0]
    radius = float(np.median(np.linalg.norm(iris[1:] - center, axis=1)))
    if not (-.05 <= aperture <= .68 and 2 <= radius <= 14
            and (center >= 3).all() and (center <= 61).all()
            and np.linalg.norm(center - (lids[0] + lids[8]) / 2) < .6 * span):
        return None

    def project(point):
        return (to_frame[:, :2] @ point + to_frame[:, 2]).round(2).tolist()

    result = {"openness": round(max(0., aperture), 4), "iris_px": None, "pupil_px": None}
    if aperture >= .15:
        result["iris_px"] = project(center)
        scale = float(np.linalg.norm(to_frame[:, 0]))
        pupil = _pupil(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), center, radius, scale)
        if pupil is not None:
            result["pupil_px"] = project(pupil)
    return result


class IrisEstimator:
    """One batched inference for two oriented crops, serialized by the gaze estimator."""

    def __init__(self, core, path):
        verified = verify_weight(MODEL, path, require_cleared=False)
        graph = core.read_model(str(verified))
        graph.reshape([2, SIDE, SIDE, 3])
        compiled = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 2})
        self.request = compiled.create_infer_request()

    def predict(self, frame, corners):
        pairs = sorted(corners[:4].reshape(2, 2, 2), key=lambda pair: pair[:, 0].mean())
        mid = [pair.mean(axis=0) for pair in pairs]
        axis = mid[1] - mid[0]
        dist = float(np.linalg.norm(axis))
        if dist < 16:
            return None
        u = axis / dist
        v = np.array([-u[1], u[0]])
        crops, transforms = [], []
        for i, pair in enumerate(pairs):
            width = float(np.linalg.norm(pair[0] - pair[1]))
            if width < 8 or width > .8 * dist:
                return None
            # The right-hand image crop is mirrored into the model's training orientation.
            linear = np.column_stack((u if i == 0 else -u, v)) * (2.3 * width / SIDE)
            matrix = np.column_stack((linear, mid[i] - linear.sum(axis=1) * 31.5)).astype(float)
            patch = cv2.warpAffine(frame, matrix, (SIDE, SIDE),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
            crops.append(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
            transforms.append(matrix)
        raw = self.request.infer([np.asarray(crops, np.float32) / 255.0])
        # This TFLite graph flattens both samples into one output row after reshaping.
        lids = raw["output_eyes_contours_and_brows"].reshape(2, 71, 3)[:, :, :2]
        iris = raw["output_iris"].reshape(2, 5, 3)[:, :, :2]
        eyes = [describe_eye(crops[i], lids[i], iris[i], transforms[i]) for i in range(2)]
        if any(eye is None for eye in eyes):
            return None
        return eyes
