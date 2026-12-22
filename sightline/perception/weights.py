"""Hash-verified weight loading (PRD Sec 10.2: 'CI asserts exact SHA-256 weight checksums against an allowlist manifest').
Refuses to load any file whose hash is not pinned in the manifest, so a config flip to Depth-Anything Base/Large can't ship."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "compliance" / "weights_manifest.json"


class WeightsRejected(RuntimeError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify_weight(name: str, path: str | Path, manifest_path: str | Path = MANIFEST, require_cleared: bool = True) -> Path:
    m = json.loads(Path(manifest_path).read_text())
    ent = next((w for w in m["weights"] if w["name"] == name), None)
    if ent is None:
        raise WeightsRejected(f"{name!r} is not in the weight allowlist")
    if ent.get("nc") or "NC" in ent.get("license", "").upper().replace("-", "").replace("NCOMM", "NC"):
        raise WeightsRejected(f"{name!r}: non-commercial licence")
    if not ent.get("sha256"):
        raise WeightsRejected(f"{name!r}: no pinned SHA-256 in manifest (run scripts/pin_weights.py after legal review)")
    if require_cleared and ent.get("audit_required") and not ent.get("audit_cleared"):
        raise WeightsRejected(f"{name!r}: licence/lineage audit not cleared")
    if require_cleared and ent.get("license") not in {"MIT","Apache-2.0"}:
        raise WeightsRejected(f"{name!r}: weight licence not approved")
    got = sha256_file(path)
    if got != ent["sha256"]:
        raise WeightsRejected(f"{name!r}: hash mismatch (got {got[:12]}..., pinned {ent['sha256'][:12]}...)")
    return Path(path)
