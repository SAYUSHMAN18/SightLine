import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app
from sightline.shelf.benchmark import (
    ShelfBenchmarkError,
    ShelfBenchmarkManifest,
    validate_benchmark_manifest,
)
from sightline.shelf.browser_runtime import (
    BrowserRuntimeError,
    validate_browser_runtime,
)


SECRET = "test-shelf-governance-" + "x" * 32
WEBHOOK_SECRET = "w" * 32


def _manifest(tmp_path, *, synthetic=False):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"real-participant-frame-placeholder")
    import hashlib
    return {
        "benchmark_id": "benchmark-1",
        "benchmark_version": "1.0",
        "data_origin": "consented_participant",
        "consent_verified": True,
        "license_spdx": "CC-BY-NC-4.0",
        "participant_count": 30,
        "frame_count": 1,
        "synthetic_data_used": synthetic,
        "frames": [
            {
                "relative_path": "frame.jpg",
                "sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
            }
        ],
    }


def test_benchmark_manifest_rejects_synthetic_and_unverified_consent(tmp_path):
    synthetic = tmp_path / "synthetic.json"
    synthetic.write_text(json.dumps(_manifest(tmp_path, synthetic=True)), encoding="utf-8")
    with pytest.raises(ShelfBenchmarkError, match="Invalid benchmark manifest"):
        validate_benchmark_manifest(synthetic)

    missing_consent = _manifest(tmp_path)
    missing_consent["consent_verified"] = False
    missing = tmp_path / "missing-consent.json"
    missing.write_text(json.dumps(missing_consent), encoding="utf-8")
    with pytest.raises(ShelfBenchmarkError, match="verified consent"):
        validate_benchmark_manifest(missing)


def test_benchmark_manifest_validates_hash_and_rejects_checksum_change(tmp_path):
    manifest = _manifest(tmp_path)
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_benchmark_manifest(path)
    assert result.benchmark_id == "benchmark-1"

    (tmp_path / "frame.jpg").write_bytes(b"changed")
    with pytest.raises(ShelfBenchmarkError, match="checksum mismatch"):
        validate_benchmark_manifest(path)


def test_benchmark_manifest_rejects_unknown_license():
    with pytest.raises(ValidationError):
        ShelfBenchmarkManifest(
            benchmark_id="benchmark",
            benchmark_version="1",
            data_origin="licensed_public",
            consent_verified=True,
            license_spdx="UNKNOWN",
            participant_count=1,
            frame_count=1,
            frames=[],
        )


def test_benchmark_manifest_rejects_non_spdx_license_expression(tmp_path):
    manifest = _manifest(tmp_path)
    manifest["license_spdx"] = "made-up-license"
    path = tmp_path / "invalid-license.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ShelfBenchmarkError, match="SPDX"):
        validate_benchmark_manifest(path)


def test_browser_runtime_manifest_fails_closed_without_cleared_asset(tmp_path):
    manifest = tmp_path / "runtime.json"
    manifest.write_text(
        json.dumps(
            {
                "runtime_type": "browser-wasm",
                "model_id": "test-model",
                "model_version": "1",
                "wasm_relative_path": "test.wasm",
                "wasm_sha256": "0" * 64,
                "audit_required": True,
                "audit_cleared": False,
                "license_spdx": "Apache-2.0",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(BrowserRuntimeError, match="not audit-cleared"):
        validate_browser_runtime(manifest)


def test_browser_runtime_rejects_non_spdx_license_expression(tmp_path):
    wasm = tmp_path / "test.wasm"
    wasm.write_bytes(b"wasm")
    import hashlib

    manifest = tmp_path / "runtime.json"
    manifest.write_text(
        json.dumps(
            {
                "runtime_type": "browser-wasm",
                "model_id": "test-model",
                "model_version": "1",
                "wasm_relative_path": "test.wasm",
                "wasm_sha256": hashlib.sha256(wasm.read_bytes()).hexdigest(),
                "audit_required": True,
                "audit_cleared": True,
                "license_spdx": "made-up-license",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(BrowserRuntimeError, match="SPDX"):
        validate_browser_runtime(manifest)


def test_browser_runtime_status_endpoint_reports_unavailable(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            environment="development",
        )
    )
    with TestClient(app) as client:
        response = client.get("/v2/shelf/browser-runtime/status")

    assert response.status_code == 200
    assert response.json()["available"] is False
    assert "No cleared browser/WASM" in response.json()["reason"]
