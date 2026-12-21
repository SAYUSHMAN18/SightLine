"""Pin a weight file into the manifest AFTER legal has cleared its lineage:
   python -m scripts.pin_weights <name> <file> [--cleared]"""
import argparse, json
from sightline.perception.weights import MANIFEST, sha256_file

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("file"); ap.add_argument("--cleared", action="store_true")
    a = ap.parse_args(); m = json.loads(MANIFEST.read_text())
    ent = next(w for w in m["weights"] if w["name"] == a.name)
    ent["sha256"] = sha256_file(a.file)
    if a.cleared:
        ent["audit_cleared"] = True
    MANIFEST.write_text(json.dumps(m, indent=2) + "\n"); print(a.name, ent["sha256"])
