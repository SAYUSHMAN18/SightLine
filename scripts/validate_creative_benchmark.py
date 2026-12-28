"""Validate a Creative QA benchmark manifest before it can be frozen."""

import argparse
import hashlib
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = args.manifest.parent
    errors = []
    if manifest.get("approved_for_training") is not True:
        if manifest.get("approved_for_training") is not False:
            errors.append("approved_for_training must be explicit")
    if manifest.get("reviewer_count", 0) < 2:
        errors.append("at least two reviewers are required")
    for split in ("campaign", "speaker", "sku"):
        if manifest.get(f"{split}_split") not in {"campaign", "speaker", "sku", split}:
            errors.append(f"missing {split}_split")
    for artifact in manifest.get("artifacts", []):
        path = (base / artifact["path"]).resolve()
        if not path.is_file() or not path.is_relative_to(base.resolve()):
            errors.append(f"missing or escaping artifact: {artifact['path']}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != artifact.get("sha256"):
            errors.append(f"checksum mismatch: {artifact['path']}")
    report = {"valid": not errors, "manifest": str(args.manifest), "errors": errors}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if errors or args.release and not manifest.get("artifacts") else 0


if __name__ == "__main__":
    raise SystemExit(main())
