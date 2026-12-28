"""Fail-closed manifest and checksum gate for browser/WASM Shelf inference."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .licensing import validate_spdx_expression


class BrowserRuntimeManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    runtime_type: Literal["browser-wasm"]
    model_id: str = Field(min_length=1, max_length=128)
    model_version: str = Field(min_length=1, max_length=128)
    wasm_relative_path: str = Field(
        min_length=1,
        max_length=1024,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*\.wasm$",
    )
    wasm_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    audit_required: Literal[True] = True
    audit_cleared: bool
    license_spdx: str = Field(min_length=1, max_length=128)

    @field_validator("license_spdx")
    @classmethod
    def valid_spdx_expression(cls, value: str) -> str:
        validate_spdx_expression(value)
        return value


class BrowserRuntimeError(RuntimeError):
    pass


def validate_browser_runtime(
    manifest_path: str | Path,
) -> tuple[BrowserRuntimeManifest, Path]:
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = BrowserRuntimeManifest.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise BrowserRuntimeError(f"Invalid browser runtime manifest: {exc}") from exc
    if not manifest.audit_cleared:
        raise BrowserRuntimeError("Browser runtime model is not audit-cleared")
    if manifest.license_spdx.upper() in {"UNKNOWN", "NONE", "UNLICENSED"}:
        raise BrowserRuntimeError("Browser runtime model requires an explicit SPDX license")
    relative = Path(manifest.wasm_relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise BrowserRuntimeError("Browser runtime WASM path must stay inside the manifest directory")
    root = path.parent
    wasm_path = (root / relative).resolve()
    if root not in wasm_path.parents:
        raise BrowserRuntimeError("Browser runtime WASM path escapes the manifest directory")
    if not wasm_path.is_file():
        raise BrowserRuntimeError("Browser runtime WASM asset is missing")
    digest = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    if digest != manifest.wasm_sha256:
        raise BrowserRuntimeError("Browser runtime WASM checksum mismatch")
    return manifest, wasm_path
