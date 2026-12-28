"""Validate a governed real-data Shelf benchmark manifest and all frame hashes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sightline.shelf.benchmark import (
    ShelfBenchmarkError,
    validate_benchmark_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        manifest = validate_benchmark_manifest(args.manifest)
    except ShelfBenchmarkError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "benchmark_id": manifest.benchmark_id,
                "benchmark_version": manifest.benchmark_version,
                "data_origin": manifest.data_origin,
                "participant_count": manifest.participant_count,
                "frame_count": manifest.frame_count,
                "consent_verified": manifest.consent_verified,
                "license_spdx": manifest.license_spdx,
                "validated": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
