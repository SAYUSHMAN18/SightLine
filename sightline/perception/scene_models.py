"""Offline inference for the experimental scene bundle. No model-hub execution."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .weights import MANIFEST, WeightsRejected, sha256_file, verify_weight

SCENE_LOCK = MANIFEST.with_name("scene.lock.json")
COMPONENTS = (
    "rf-detr-coco",
    "dinov2-vit-b14",
    "gaze-lle-decoder",
    "depth-anything-v2-small",
    "dwpose-wholebody",
)


def verified_paths(root, *, production=True):
    """Check auxiliary files as well as the five weight entries before any model is parsed."""
    root = Path(root).resolve(strict=True)
    records = json.loads(SCENE_LOCK.read_text(encoding="utf-8"))
    found = {}
    manifest = {item["name"]: item for item in json.loads(MANIFEST.read_text())["weights"]}
    for item in records:
        path = (root / item["file"]).resolve(strict=True)
        name = item["model"]
        if name not in COMPONENTS or not path.is_relative_to(root) or path.stat().st_size != item["size"]:
            raise WeightsRejected(f"Invalid scene asset {name}")
        if path.suffix == ".json":
            if sha256_file(path) != item["sha256"]:
                raise WeightsRejected(f"Modified configuration for {name}")
        else:
            if item["sha256"] != manifest[name]["sha256"] or item["file"] != manifest[name]["filename"]:
                raise WeightsRejected(f"Inconsistent manifest entry for {name}")
            if name in found:
                raise WeightsRejected("Duplicate model")
            found[name] = verify_weight(name, path, require_cleared=production)
    if set(found) != set(COMPONENTS):
        raise WeightsRejected("Incomplete scene bundle")
    return found


class PersonDetector:
    def __init__(self, core, path):
        graph = core.read_model(path)
        graph.reshape([1, 3, 384, 384])
        self.model = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 3})

    def __call__(self, rgb, threshold=0.5):
        height, width = rgb.shape[:2]
        batch = cv2.resize(rgb, (384, 384)).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        result = self.model([np.ascontiguousarray(batch)])
        # This export uses COCO's 1-based person index and normalized cx,cy,w,h.
        scores = 1 / (1 + np.exp(-np.clip(result["logits"][0, :, 1], -60, 60)))
        boxes = result["pred_boxes"][0]
        output = []
        for i in np.argsort(-scores):
            if scores[i] < threshold or len(output) >= 6:
                break
            cx, cy, w, h = boxes[i]
            xyxy = np.clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 0, 1) * np.array(
                [width, height, width, height]
            )
            if np.isfinite(scores[i]) and np.isfinite(xyxy).all() and min(xyxy[2:] - xyxy[:2]) >= 16:
                output.append((xyxy, float(scores[i])))
        return output


class WholeBody:
    def __init__(self, core, path):
        graph = core.read_model(path)
        graph.reshape([1, 3, 384, 288])
        self.model = core.compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 3})

    def __call__(self, rgb, box):
        x0, y0, x1, y1 = box
        center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        scale = max((x1 - x0) / 288, (y1 - y0) / 384) * 1.25
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid person box")
        offset = center - np.array([144, 192]) * scale
        inverse = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]], np.float32)
        crop = cv2.warpAffine(rgb, inverse, (288, 384), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        crop = (crop.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32)) / np.array(
            [58.395, 57.12, 57.375], np.float32
        )
        out = self.model([np.ascontiguousarray(crop.transpose(2, 0, 1)[None])])
        x, y = out["simcc_x"][0], out["simcc_y"][0]
        coords = np.column_stack([x.argmax(1), y.argmax(1)]) * (scale / 2) + offset
        confidence = np.minimum(x.max(1), y.max(1))
        valid = ((coords >= 0) & (coords < np.array([rgb.shape[1], rgb.shape[0]]))).all(axis=1)
        return coords, np.where(valid & np.isfinite(confidence), np.clip(confidence, 0, 1), 0)


class MetricDepth:
    def __init__(self, path):
        from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

        self.net = DepthAnythingForDepthEstimation.from_pretrained(
            path.parent, local_files_only=True, use_safetensors=True
        ).eval()
        if self.net.config.depth_estimation_type != "metric":
            raise ValueError("Metric depth required")
        self.processor = DPTImageProcessor.from_pretrained(path.parent, local_files_only=True)

    def __call__(self, rgb):
        import torch

        # Limit the token grid on portrait/ultrawide media without changing the aspect ratio.
        h, w = rgb.shape[:2]
        longest = min(756, round(518 * max(w, h) / min(w, h)))
        size = {
            "height": max(56, round(h * longest / max(w, h) / 14) * 14),
            "width": max(56, round(w * longest / max(w, h) / 14) * 14),
        }
        with torch.inference_mode():
            batch = self.processor(images=rgb, return_tensors="pt", size=size, keep_aspect_ratio=False)
            prediction = self.net(**batch).predicted_depth[0].cpu().numpy()
        if not np.isfinite(prediction).all() or np.any(prediction < 0):
            raise ValueError("Invalid metric depth")
        return cv2.resize(prediction, (w, h), interpolation=cv2.INTER_LINEAR)


class GazeTarget:
    """Shared DINOv2 ViT-B/14 features and a strict Gaze-LLE v1 in/out decoder."""

    def __init__(self, backbone, checkpoint):
        import torch
        from timm.models.vision_transformer import Block
        from torch import nn
        from transformers import Dinov2Model

        self.encoder = Dinov2Model.from_pretrained(
            backbone.parent, local_files_only=True, use_safetensors=True
        ).eval()
        decoder = nn.Module()
        decoder.register_buffer("pos_embed", torch.empty(256, 32, 32))
        decoder.linear = nn.Conv2d(768, 256, 1)
        decoder.head_token = nn.Embedding(1, 256)
        decoder.inout_token = nn.Embedding(1, 256)
        decoder.transformer = nn.Sequential(
            *(Block(dim=256, num_heads=8, qkv_bias=False) for _ in range(3))
        )
        decoder.heatmap_head = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 2, 2), nn.Conv2d(256, 1, 1, bias=False), nn.Sigmoid()
        )
        decoder.inout_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1), nn.Sigmoid()
        )
        decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.decoder = decoder.eval()

    def __call__(self, rgb, heads):
        import torch
        from torchvision.transforms import functional as TF

        if not heads:
            return {}, {}
        h, w = rgb.shape[:2]
        prompts = torch.zeros(len(heads), 1, 32, 32)
        for index, bbox in enumerate(heads.values()):
            x0, y0, x1, y1 = np.rint(np.clip(np.asarray(bbox) / [w, h, w, h], 0, 1) * 32).astype(int)
            prompts[index, 0, y0:y1, x0:x1] = 1
        with torch.inference_mode():
            norm = TF.normalize(TF.to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            image = TF.resize(norm, [448, 448], antialias=True).unsqueeze(0)
            tokens = self.encoder(pixel_values=image).last_hidden_state[:, 1:]
            d = self.decoder
            scene = d.linear(tokens.transpose(1, 2).reshape(1, 768, 32, 32)) + d.pos_embed
            contextual = scene + prompts * d.head_token.weight.view(1, 256, 1, 1)
            queries = contextual.flatten(2).transpose(1, 2)
            io = d.inout_token.weight.unsqueeze(0).expand(len(heads), -1, -1)
            decoded = d.transformer(torch.cat((io, queries), dim=1))
            prob = d.inout_head(decoded[:, 0]).flatten().numpy()
            maps = d.heatmap_head(decoded[:, 1:].transpose(1, 2).reshape(-1, 256, 32, 32))[:, 0].numpy()
        if not np.isfinite(maps).all() or not np.isfinite(prob).all():
            raise ValueError("Invalid gaze heatmap")
        return dict(zip(heads, maps)), dict(zip(heads, prob.tolist()))


class SceneModels:
    """Shared read-only networks. Per-session tracking belongs to SceneSession."""

    def __init__(self, root, *, production=True, eye_provider="intel"):
        from .eye_exports import ExportedEye

        assets = verified_paths(root, production=production)
        self.eye = None if eye_provider == "intel" else ExportedEye(root, eye_provider)
        import openvino as ov
        import torch

        torch.set_num_threads(3)
        self.lock = Lock()
        core = ov.Core()
        self.detector = PersonDetector(core, assets["rf-detr-coco"])
        self.pose = WholeBody(core, assets["dwpose-wholebody"])
        self.depth = MetricDepth(assets["depth-anything-v2-small"])
        self.gaze_target = GazeTarget(assets["dinov2-vit-b14"], assets["gaze-lle-decoder"])
