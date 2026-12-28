"""Repeatable CPU benchmark for the bounded Creative QA synthetic pipeline."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.creative_fixtures import make_phase2_mp4, make_product_reference
from sightline.creative_qa.contracts import Brief
from sightline.creative_qa.phase2 import analyze_phase2
from sightline.creative_qa.technical import analyze


def percentile(values, fraction):
    return round(float(np.percentile(values, fraction * 100)), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.runs <= 50:
        parser.error("--runs must be between 1 and 50")

    timings = []
    technical_timings = []
    rss_mb = None
    for run in range(args.runs):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="creative-benchmark-") as folder:
            folder = Path(folder)
            reference = make_product_reference(folder / "reference.png")
            clip = make_phase2_mp4(folder / f"fixture-{run}.mp4", reference)

            brief = Brief(
                width=640,
                height=360,
                min_seconds=1,
                max_seconds=90,
                check_lip_sync=False,
            )
            started = time.perf_counter()
            technical = analyze(clip, brief)
            technical_timings.append(time.perf_counter() - started)

            started = time.perf_counter()
            analyze_phase2(
                clip,
                Brief(
                    product_reference_ids=[],
                    transcribe_speech=False,
                    check_lip_sync=False,
                ),
                [],
            )
            timings.append(time.perf_counter() - started)

    report = {
        "environment": "synthetic-cpu",
        "runs": args.runs,
        "cpu_count": __import__("os").cpu_count(),
        "technical_seconds": {
            "p50": percentile(technical_timings, 0.50),
            "p95": percentile(technical_timings, 0.95),
            "max": round(max(technical_timings), 2),
        },
        "optional_phase2_seconds": {
            "p50": percentile(timings, 0.50),
            "p95": percentile(timings, 0.95),
            "max": round(max(timings), 2),
        },
        "peak_rss_mb": rss_mb,
        "evidence_status": "synthetic_only",
        "technical_decision": technical["decision"],
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
