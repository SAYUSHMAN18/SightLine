"""Evaluation harness + release-gate evaluator (PRD Sec 11.2).

IMPORTANT: on synthetic scenes this validates the *geometry/fusion/FSM plumbing* only. The real gates need
real model outputs on GazeFollow / VAT / ETH-XGaze / Gaze360 and the stratified clinic/retail set (Phase 1-2).

PRD AMBIGUITY: "Head-Hit Precision (18-Zone Core) >= 88%" is not formally defined. We implement
  precision = TP / (TP + FP) over predicted head-group hits (Z01/Z02), where TP = predicted head hit on the
  ground-truth target person while the ground-truth target zone is head-group, and report recall alongside.
Confirm the definition with the ML lead before M2."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from .. import constants as C
from ..core.geometry import geodesic_angle
from ..core.one_euro import SphericalOneEuroFilter
from ..pipeline.engine import SightLinePipeline
from ..pipeline.scenarios import AttentionScene

HEAD_ZONES = {"Z01", "Z02"}


@dataclass
class GateResult:
    name: str
    value: float | None
    threshold: str
    passed: bool | None  # None = cannot be evaluated here
    note: str = ""


def head_hit_precision(noise_deg: float = 1.0, seeds=range(5), seconds_per_target: float = 1.2) -> dict:
    tp = fp = fn = 0
    zone_ok = zone_tot = 0
    for sd in seeds:
        sc = AttentionScene(noise_deg=noise_deg, seed=sd, seconds_per_target=seconds_per_target)
        pipe = SightLinePipeline(
            "eval",
            sc.K,
            (1920, 1080),
            {"policy_tag": "eval", "consent_ref_id": None, "age_context_minor": False},
        )
        for f in sc.frames():
            s = pipe.process(f)["subjects"][0]
            gt_head = f.truth[0]["zone_key"] == "face"
            h = s["hit"] if s["eye_state"] in ("fixation", "smooth_pursuit") else None
            pred_head = bool(h and h["zone_id"] in HEAD_ZONES and h["target_person_id"] == 1)
            tp += pred_head and gt_head
            fp += pred_head and not gt_head
            fn += (not pred_head) and gt_head
            if h and h["zone_id"]:
                zone_tot += 1
                tz = f.truth[0]["zone_key"]
                zone_ok += (h["body_part_zone"] == tz) or (tz == "face" and h["zone_id"] in HEAD_ZONES)
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "zone_agreement": zone_ok / max(zone_tot, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def static_jitter_rms_deg(
    noise_deg: float = 1.2, seconds: float = 20.0, fps: float = 30.0, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    f = SphericalOneEuroFilter()
    truth = np.array([0.1, -0.05, 0.99])
    truth /= np.linalg.norm(truth)
    outs = []
    for i in range(int(seconds * fps)):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        ang = math.radians(rng.normal(0, noise_deg))
        raw = truth * math.cos(ang) + np.cross(axis, truth) * math.sin(ang)
        outs.append(f.step(raw, i / fps))
    return math.degrees(math.sqrt(np.mean([geodesic_angle(v, truth) ** 2 for v in outs[int(2 * fps) :]])))


def evaluate_gates(noise_deg: float = 1.0) -> list[GateResult]:
    hh = head_hit_precision(noise_deg)
    jit = static_jitter_rms_deg()
    return [
        GateResult(
            "Head-Hit Precision",
            hh["precision"],
            f">= {C.GATE_HEAD_HIT_PRECISION}",
            hh["precision"] >= C.GATE_HEAD_HIT_PRECISION,
            f"SYNTHETIC ONLY (noise {noise_deg} deg); recall {hh['recall']:.3f}; not the real gate",
        ),
        GateResult(
            "Static angular jitter RMS (deg)",
            jit,
            f"< {C.GATE_JITTER_RMS_DEG}",
            jit < C.GATE_JITTER_RMS_DEG,
            "valid for the filter given 1.2 deg raw noise; real clip needed for sign-off",
        ),
        GateResult(
            "3D gaze angular MAE (ETH-XGaze/Gaze360)",
            None,
            "<= baseline + 0.2 deg",
            None,
            "needs trained eye-vector weights + datasets",
        ),
        GateResult(
            "Scene-target AUC / L2 (GazeFollow/VAT)",
            None,
            "no regression > 0.5% AUC",
            None,
            "needs labeled data and a measured baseline for the pinned scene bundle",
        ),
        GateResult(
            "Cloud p95 latency",
            None,
            f"< {C.CLOUD_SLA_P95_MS} ms",
            None,
            "needs RTX 4090 / L40S + TensorRT engines",
        ),
        GateResult("Edge p95 latency", None, f"<= {C.EDGE_SLA_P95_MS} ms", None, "needs Jetson Orin NX"),
        GateResult("24 h VRAM soak", None, "0 MB leak", None, "needs GPU"),
        GateResult(
            "Disk-write privacy audit",
            None,
            "0 bytes raw RGB",
            None,
            "needs strace/eBPF on a real run; code path never writes frames",
        ),
        GateResult(
            "Stratified fairness gap",
            None,
            "bound set with ethics reviewers",
            None,
            "needs Tier-3 Indian-context data (Phase 4)",
        ),
    ]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release", action="store_true", help="Require all gates including real-data results"
    )
    args = parser.parse_args()
    res = evaluate_gates()
    print(json.dumps([asdict(r) for r in res], indent=2))
    # Synthetic precision is a regression check, never release evidence.
    if args.release and any(r.passed is None or "SYNTHETIC ONLY" in r.note for r in res):
        return 2
    evaluated = [r for r in res if r.passed is not None]
    return 0 if all(r.passed for r in evaluated) else 1


if __name__ == "__main__":
    raise SystemExit(main())
