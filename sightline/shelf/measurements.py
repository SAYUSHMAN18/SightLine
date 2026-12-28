"""Versioned gaze measurement contract and explicit study quality policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GazeEvent(BaseModel):
    """One gaze estimate normalized to the rendered study area."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "$id": "urn:sightline:shelf:gaze-event:1.0",
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "allOf": [
                {
                    "if": {
                        "properties": {"tracking_status": {"const": "valid"}},
                        "required": ["tracking_status"],
                    },
                    "then": {
                        "required": [
                            "x",
                            "y",
                            "confidence",
                            "uncertainty_x",
                            "uncertainty_y",
                            "calibration_id",
                        ],
                        "properties": {
                            "invalid_reason": {"type": "null"},
                        },
                    },
                },
                {
                    "if": {
                        "properties": {"tracking_status": {"const": "invalid"}},
                        "required": ["tracking_status"],
                    },
                    "then": {
                        "required": ["invalid_reason"],
                        "properties": {
                            "x": {"type": "null"},
                            "y": {"type": "null"},
                            "invalid_reason": {"type": "string", "minLength": 1},
                        },
                    },
                },
            ],
        },
    )

    schema_version: Literal["1.0"]
    sequence: int = Field(ge=0, strict=True)
    capture_time_ms: float = Field(ge=0)
    inference_time_ms: float = Field(ge=0)
    x: float | None = Field(default=None, ge=0.0, le=1.0)
    y: float | None = Field(default=None, ge=0.0, le=1.0)
    tracking_status: Literal["valid", "invalid"]
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_x: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_y: float | None = Field(default=None, ge=0.0, le=1.0)
    calibration_id: str | None = Field(default=None, min_length=1, max_length=128)
    model_version: str = Field(min_length=1, max_length=128)
    device_profile: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9._-]*$",
    )
    invalid_reason: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9_]*$",
    )

    @model_validator(mode="after")
    def validate_status_fields(self) -> GazeEvent:
        if self.tracking_status == "valid":
            required = (
                self.x,
                self.y,
                self.confidence,
                self.uncertainty_x,
                self.uncertainty_y,
                self.calibration_id,
            )
            if any(value is None for value in required) or self.invalid_reason is not None:
                raise ValueError(
                    "valid measurements require coordinates, quality values and calibration, "
                    "and cannot include an invalid reason"
                )
        elif self.x is not None or self.y is not None or self.invalid_reason is None:
            raise ValueError(
                "invalid measurements require missing coordinates and a specific invalid reason"
            )
        return self


class GazeQualityPolicy(BaseModel):
    """Thresholds frozen with a study; the code does not invent accuracy cutoffs."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    policy_version: str = Field(min_length=1, max_length=128)
    minimum_confidence: float = Field(ge=0.0, le=1.0)
    maximum_uncertainty_x: float = Field(ge=0.0, le=1.0)
    maximum_uncertainty_y: float = Field(ge=0.0, le=1.0)
    maximum_gap_ms: float = Field(gt=0.0)
    minimum_visit_ms: float = Field(gt=0.0)


@dataclass(frozen=True)
class GazeQuality:
    category: Literal["usable", "low_quality", "rejected"]
    reasons: tuple[str, ...]


def classify_gaze_event(event: GazeEvent, policy: GazeQualityPolicy) -> GazeQuality:
    if event.tracking_status == "invalid":
        if event.invalid_reason is None:
            return GazeQuality("rejected", ("invalid_measurement_missing_reason",))
        return GazeQuality("rejected", (event.invalid_reason,))

    if (
        event.confidence is None
        or event.uncertainty_x is None
        or event.uncertainty_y is None
    ):
        return GazeQuality("rejected", ("incomplete_valid_measurement",))

    reasons: list[str] = []
    if event.confidence < policy.minimum_confidence:
        reasons.append("confidence_below_policy")
    if event.uncertainty_x > policy.maximum_uncertainty_x:
        reasons.append("horizontal_uncertainty_above_policy")
    if event.uncertainty_y > policy.maximum_uncertainty_y:
        reasons.append("vertical_uncertainty_above_policy")
    if reasons:
        return GazeQuality("low_quality", tuple(reasons))
    return GazeQuality("usable", ())
