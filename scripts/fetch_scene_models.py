"""Fetch the locked model files into an external directory, without executing repository code."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

LOCK = Path(__file__).resolve().parents[1] / "sightline" / "compliance" / "scene.lock.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obtain(root, item, offline):
    path = root / item["file"]
    if path.exists():
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"Mismatch for {path}. Quarantine the damaged file before retrying.")
        print("Verified", item["file"], flush=True)
        return
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(item["url"], timeout=120) as response, temp.open("wb") as out:
                while chunk := response.read(1024**2):
                    if out.tell() + len(chunk) > item["size"]:
                        raise ValueError("oversize response")
                    out.write(chunk)
            if temp.stat().st_size != item["size"] or digest(temp) != item["sha256"]:
                raise ValueError("integrity check failed")
            temp.replace(path)
            print("Installed", item["file"], flush=True)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(lambda item: obtain(args.directory, item, args.offline), json.loads(LOCK.read_text()))
        )


if __name__ == "__main__":
    main()
