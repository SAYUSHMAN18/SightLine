"""Download pinned Apache-2.0 Open Model Zoo gaze models."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


MODEL_VERSION = "2023.0"
MODEL_NAMES = (
    "face-detection-retail-0004",
    "facial-landmarks-35-adas-0002",
    "head-pose-estimation-adas-0001",
    "gaze-estimation-adas-0002",
)
MODEL_SHA384 = {
    "face-detection-retail-0004": {
        "xml": ("a7f8d1d41998503c4f3cdd8c12275f04f1736e5142127edcb4c76c3e17188499390574095a5b2a9dd78d3d0f77d02034", 143827),
        "bin": ("394185d3e42c34d7f9d43229ec8f5755c07e19fd6469d23883e71707fdd8eb66d90cbd62248db90ff3ba1c94adac599b", 1176544),
    },
    "facial-landmarks-35-adas-0002": {
        "xml": ("91f2e878037b0e5ec3c9c5d9ce6486d1ee131cb9db892acaed04e422e30ea860c08e5ee09907b8df9538e2c504c13182", 361619),
        "bin": ("78a517ec959e245311b5f1dc123a6e3123eb07000df1a37375fafbbbe3add942b247fb904bf5888a4f612d9679832759", 9190590),
    },
    "head-pose-estimation-adas-0001": {
        "xml": ("b92f6721a43f87fc5b7edda1d062cd05c97452c8990aa9517da5c959d9cdf4a75a05d3897d6b2bf5bab3dc530ac57947", 78824),
        "bin": ("ff57525f97d3d837baf03344802a195b504148f8fc818844c15a89a9f742e770d411113685ec3f648417299bf443dde2", 3823816),
    },
    "gaze-estimation-adas-0002": {
        "xml": ("840d76c3bc0693f5d10966dfa7cac193519227bfe4762d12d124f24395e3490bf54ec409a09c1e4f962e53900d8b6a14", 99255),
        "bin": ("6b54573b16ef8a3ca0acf53b26a35215eba250024677081b37fa531a79b69d2dceb4d25dfd863439383e002f2162c81f", 3764742),
    },
}


def _sha384(path: Path) -> str:
    digest = hashlib.sha384()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(model_name: str, extension: str, model_dir: Path) -> Path:
    expected_hash, expected_size = MODEL_SHA384[model_name][extension]
    target_dir = model_dir / model_name / "FP16"
    target = target_dir / f"{model_name}.{extension}"
    if target.exists():
        if target.stat().st_size != expected_size or _sha384(target) != expected_hash:
            raise RuntimeError(f"Existing model file failed integrity check: {target}")
        return target

    target_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    url = (
        "https://storage.openvinotoolkit.org/repositories/open_model_zoo/"
        f"{MODEL_VERSION}/models_bin/1/{model_name}/FP16/{model_name}.{extension}"
    )
    digest = hashlib.sha384()
    size = 0
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != expected_size:
            raise RuntimeError(f"Unexpected size for {target.name}: {size} bytes")
        if digest.hexdigest() != expected_hash:
            raise RuntimeError(f"SHA-384 verification failed for {target.name}")
        os.replace(partial, target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return target


def fetch_iris(model_dir: Path) -> Path:
    """Optional development asset. Never replace a mismatched local model."""
    from sightline.perception.iris import FILE, MODEL
    from sightline.perception.weights import verify_weight

    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / FILE
    if path.exists():
        return verify_weight(MODEL, path, require_cleared=False)
    with tempfile.TemporaryDirectory(dir=model_dir) as scratch:
        partial = Path(scratch) / FILE
        with urlopen("https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite", timeout=60) as response:
            data = response.read(2640569)
        if len(data) != 2640568:
            raise RuntimeError("Unexpected iris model size")
        partial.write_bytes(data)
        verify_weight(MODEL, partial, require_cleared=False)
        os.link(partial, path)
    return path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-iris", action="store_true", help="Also install the development iris model")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=project_root / "models" / "openvino",
        help="Directory for verified model files (default: models/openvino)",
    )
    args = parser.parse_args()
    for model_name in MODEL_NAMES:
        for extension in ("xml", "bin"):
            target = _download(model_name, extension, args.model_dir)
            print(f"Verified {target}")
    if args.with_iris:
        print(f"Verified {fetch_iris(args.model_dir)}")


if __name__ == "__main__":
    main()
