"""Validate the local Creative QA release profile and runtime dependencies."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

PROFILE = (
    Path(__file__).resolve().parents[1]
    / "sightline"
    / "creative_qa"
    / "release_profile.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    packages = {
        "pyav": "av",
        "opencv_python_headless": "opencv-python-headless",
        "numpy": "numpy",
    }
    mismatches = []
    for name, distribution in packages.items():
        pinned = profile["pinned_dependencies"][name]
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != pinned:
            mismatches.append({"component": name, "pinned": pinned, "actual": actual})
    report = {
        "profile": str(PROFILE),
        "release": profile["release"],
        "bundle": profile["bundle"],
        "cpu_only": profile["cpu_only"],
        "mismatches": mismatches,
        "evidence_status": "implementation_complete_external_benchmarks_pending",
    }
    print(json.dumps(report, indent=2))
    if mismatches:
        return 1
    if args.release and profile["detectors"]["lip_sync"] != "experimental_heuristic":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
