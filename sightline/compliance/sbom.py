"""License / weight-lineage SBOM gate (PRD Sec 10, FR-03, R-03, App B-09/B-10).
Fails the build on: AGPL-3.0 / GPL-3 linked components, banned packages (Ultralytics), NC-licensed weights,
Depth Anything V2 anything other than Small, unpinned/unknown weight hashes (release mode)."""
from __future__ import annotations
import argparse, json, re, sys
from dataclasses import dataclass, field
from pathlib import Path

BANNED_PACKAGES = {"ultralytics", "yolov5", "yolov8", "ultralytics-thop"}
BANNED_LICENSE_PATTERNS = [r"\bAGPL", r"\bGPL-?3", r"GNU Affero", r"CC-BY-NC", r"\bNon-?Commercial\b", r"\bCC-BY-NC-SA"]
DEPTH_ANYTHING_OK_VARIANT = "small"


@dataclass
class Finding:
    severity: str          # BLOCK | WARN
    component: str
    reason: str


@dataclass
class Report:
    findings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "BLOCK" for f in self.findings)


def _bad_license(lic: str) -> bool:
    return any(re.search(p, lic or "", re.I) for p in BANNED_LICENSE_PATTERNS)


def check_packages(packages: list[dict]) -> list[Finding]:
    out = []
    for p in packages:
        name = (p.get("name") or "").lower()
        if name in BANNED_PACKAGES:
            out.append(Finding("BLOCK", name, "banned package (AGPL-3.0 Ultralytics lineage)"))
        if _bad_license(p.get("license", "")):
            out.append(Finding("BLOCK", name, f"disallowed license: {p.get('license')}"))
    return out


def check_weights(weights: list[dict], release: bool) -> list[Finding]:
    out = []
    for w in weights:
        n = w.get("name", "?")
        sha = w.get("sha256", "")
        if _bad_license(w.get("license", "")) or w.get("nc", False):
            out.append(Finding("BLOCK", n, f"non-commercial / copyleft weight lineage ({w.get('license')})"))
        if release and w.get("license") not in {"MIT","Apache-2.0"}:
            out.append(Finding("BLOCK",n,"missing or unapproved weight licence"))
        if "depth" in n.lower() and "anything" in n.lower():
            m = re.search(r"(small|base|large|giant|vits|vitb|vitl|vitg)", n.lower())
            variant = m.group(1) if m else ""
            if variant not in ("small", "vits"):
                out.append(Finding("BLOCK", n, "Depth Anything V2 non-Small variants are CC-BY-NC-4.0 (only Small is Apache-2.0)"))
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            out.append(Finding("BLOCK" if release else "WARN", n, "weight SHA-256 not pinned (placeholder / missing)"))
        if w.get("audit_required") and not w.get("audit_cleared"):
            out.append(Finding("BLOCK" if release else "WARN", n, "licence/lineage audit required by PRD Sec 10.1 not yet cleared"))
    return out


def to_cyclonedx(packages: list[dict], weights: list[dict]) -> dict:
    comps = [{"type": "library", "name": p["name"], "version": p.get("version", ""),
              "licenses": [{"license": {"name": p.get("license", "UNKNOWN")}}]} for p in packages]
    comps += [{"type": "machine-learning-model", "name": w["name"], "licenses": [{"license": {"name": w.get("license", "UNKNOWN")}}],
               **({"hashes": [{"alg": "SHA-256", "content": w["sha256"]}]}
                  if re.fullmatch(r"[0-9a-f]{64}", w.get("sha256", "")) else {})} for w in weights]
    return {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1, "components": comps}


def run(manifest_path: str, release: bool = False) -> Report:
    m = json.loads(Path(manifest_path).read_text())
    rep = Report(check_packages(m.get("packages", [])) + check_weights(m.get("weights", []), release))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SightLine SBOM / licence gate")
    ap.add_argument("manifest"); ap.add_argument("--release", action="store_true", help="unpinned hashes / uncleared audits are BLOCK")
    ap.add_argument("--cyclonedx", help="write CycloneDX JSON here")
    a = ap.parse_args(argv)
    rep = run(a.manifest, a.release)
    for f in rep.findings:
        print(f"[{f.severity}] {f.component}: {f.reason}")
    if a.cyclonedx:
        m = json.loads(Path(a.manifest).read_text())
        Path(a.cyclonedx).write_text(json.dumps(to_cyclonedx(m.get("packages", []), m.get("weights", [])), indent=2))
    print("SBOM GATE:", "PASS" if rep.ok else "FAIL")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
