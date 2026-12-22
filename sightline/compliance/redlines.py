"""Static guard for the PRD Sec 3.2 red lines (App B-02/B-03): no face recognition, no emotion/affect scoring.
Scans python/C/CUDA/JS source for banned capability identifiers. Run in CI; extend the list, never shrink it."""
from __future__ import annotations
import re, sys
from pathlib import Path

BANNED = [r"face[_ ]?(embedding|print|recogni)", r"re[_-]?identif\w*_embedding", r"watch[_ ]?list", r"\bemotion\w*", r"\bvalence\b",
          r"\barousal\b", r"\bsentiment\b", r"micro[_-]?expression", r"deceit|deception[_ ]detect", r"\bfacenet\b|\barcface\b"]
SKIP = {"redlines.py"}
EXTS = {".py", ".cu", ".cuh", ".js", ".html", ".json", ".txt", ".yml", ".yaml"}


def scan(root: str) -> list[tuple[str, int, str]]:
    hits = []
    for p in Path(root).rglob("*"):
        if set(p.parts) & {".git", ".venv", "venv", "node_modules", "tests", ".pytest_cache"}:
            continue
        if p.suffix not in EXTS or p.name in SKIP:
            continue
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if "redline-ok" in line:
                continue                                           # explicit, greppable, reviewed exemption (e.g. a negative attestation)
            if line.lstrip().startswith(("#", "//", "*", "\"\"\"")) and "NO " in line.upper():
                continue                                           # prose that states the prohibition
            for pat in BANNED:
                if re.search(pat, line, re.I):
                    hits.append((str(p), i, line.strip()[:120]))
    return hits


def main(argv=None) -> int:
    root = (argv or sys.argv[1:] or ["."])[0]
    hits = scan(root)
    for h in hits:
        print("RED-LINE:", *h)
    print("RED-LINE GUARD:", "FAIL" if hits else "PASS")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
