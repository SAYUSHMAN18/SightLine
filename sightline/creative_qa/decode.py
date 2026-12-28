"""Single-job decoder process."""

import json
from pathlib import Path
import sys

import av

from .contracts import Brief, BUNDLE
from .phase4 import analyze_lip_sync
from .phase2 import analyze_phase2
from .technical import InvalidMedia, analyze


def main():
    request = json.loads(sys.stdin.read(65536))
    brief = Brief.model_validate(request["rules"])
    requested_bundle = request.get("bundle", BUNDLE)
    phase4_bundle = requested_bundle == BUNDLE
    try:
        result = analyze(
            Path(sys.argv[1]),
            brief,
            include_timeline_check=phase4_bundle,
        )
        phase2_checks = analyze_phase2(
            Path(sys.argv[1]),
            brief,
            request.get("references", []),
            result["timeline"]["audio_start_minus_video_ms"] or 0,
        )
        result["checks"].extend(phase2_checks)
        if phase4_bundle and brief.check_lip_sync:
            result["checks"].append(analyze_lip_sync(Path(sys.argv[1]), brief))
        if requested_bundle != BUNDLE:
            result["bundle"] = requested_bundle
        if any(check["status"] == "fail" for check in result["checks"]):
            result["decision"] = "fail"
        elif any(
            check["status"] in {"review", "not_assessable"}
            for check in result["checks"]
        ):
            result["decision"] = "review"
    except (InvalidMedia, av.FFmpegError):
        return 2
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
