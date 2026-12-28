"""Governance contract for repeatable real-person Shelf benchmark datasets."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .licensing import validate_spdx_expression


class BenchmarkFrame(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    relative_path: str = Field(min_length=1, max_length=1024)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ShelfBenchmarkManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    benchmark_id: str = Field(min_length=1, max_length=128)
    benchmark_version: str = Field(min_length=1, max_length=128)
    data_origin: Literal["consented_participant", "licensed_public"]
    consent_verified: bool
    license_spdx: str = Field(min_length=1, max_length=128)
    participant_count: int = Field(ge=1)
    frame_count: int = Field(ge=1)
    synthetic_data_used: bool = False
    frames: list[BenchmarkFrame] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_governance(self) -> ShelfBenchmarkManifest:
        if self.synthetic_data_used:
            raise ValueError("Shelf benchmarks cannot include synthetic data")
        if self.data_origin == "consented_participant" and not self.consent_verified:
            raise ValueError("consented participant benchmarks require verified consent")
        if self.license_spdx.upper() in {"UNKNOWN", "NONE", "UNLICENSED"}:
            raise ValueError("benchmark data requires an explicit SPDX license")
        validate_spdx_expression(self.license_spdx)
        if len(self.frames) != self.frame_count:
            raise ValueError("frame_count must match the number of governed frame entries")
        return self


class ShelfBenchmarkError(RuntimeError):
    pass


def validate_benchmark_manifest(
    manifest_path: str | Path,
) -> ShelfBenchmarkManifest:
    import json

    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = ShelfBenchmarkManifest.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ShelfBenchmarkError(f"Invalid benchmark manifest: {exc}") from exc

    root = path.parent
    for frame in manifest.frames:
        relative = Path(frame.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ShelfBenchmarkError("Benchmark frame paths must stay inside the manifest directory")
        file_path = (root / relative).resolve()
        if root not in file_path.parents:
            raise ShelfBenchmarkError("Benchmark frame paths escape the manifest directory")
        if not file_path.is_file():
            raise ShelfBenchmarkError(f"Missing benchmark frame: {frame.relative_path}")
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if digest != frame.sha256:
            raise ShelfBenchmarkError(
                f"Benchmark frame checksum mismatch: {frame.relative_path}"
            )
    return manifest
