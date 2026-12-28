import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError
from pydantic import ValidationError

from sightline.shelf.analytics import AreaOfInterest, calculate_aoi_dwell
from sightline.shelf.measurements import (
    GazeEvent,
    GazeQualityPolicy,
    classify_gaze_event,
)


def _event(
    sequence: int,
    capture_time_ms: float,
    x: float | None = 0.25,
    y: float | None = 0.25,
    *,
    tracking_status: str = "valid",
    confidence: float | None = 0.9,
    uncertainty_x: float | None = 0.02,
    uncertainty_y: float | None = 0.03,
    invalid_reason: str | None = None,
) -> GazeEvent:
    return GazeEvent(
        schema_version="1.0",
        sequence=sequence,
        capture_time_ms=capture_time_ms,
        inference_time_ms=30.0,
        x=x,
        y=y,
        tracking_status=tracking_status,
        confidence=confidence,
        uncertainty_x=uncertainty_x,
        uncertainty_y=uncertainty_y,
        calibration_id="cal_001" if tracking_status == "valid" else None,
        model_version="gaze-web-1.0",
        device_profile="balanced",
        invalid_reason=invalid_reason,
    )


def _policy() -> GazeQualityPolicy:
    return GazeQualityPolicy(
        policy_version="study-1",
        minimum_confidence=0.7,
        maximum_uncertainty_x=0.1,
        maximum_uncertainty_y=0.1,
        maximum_gap_ms=200.0,
        minimum_visit_ms=100.0,
    )


def test_shelf_release_profile_is_cpu_first_and_fails_closed():
    project_root = Path(__file__).resolve().parents[1]
    profile = json.loads(
        (project_root / "sightline" / "shelf" / "release_profile.json").read_text(
            encoding="utf-8"
        )
    )

    assert profile["profile_id"] == "sightline-shelf-cpu"
    assert profile["runtime"]["gpu_required"] is False
    assert profile["runtime"]["camera_frame_uploads_allowed"] is False
    assert profile["production_ready"] is False
    assert profile["release_blockers"]
    manifest = (project_root / profile["dependency_manifest"]["path"]).read_text(
        encoding="utf-8"
    )
    assert "pydantic==2.14.4" in manifest


def test_gaze_event_uses_plan_versioned_contract():
    event = _event(12, 800.0)

    assert event.model_dump() == {
        "schema_version": "1.0",
        "sequence": 12,
        "capture_time_ms": 800.0,
        "inference_time_ms": 30.0,
        "x": 0.25,
        "y": 0.25,
        "tracking_status": "valid",
        "confidence": 0.9,
        "uncertainty_x": 0.02,
        "uncertainty_y": 0.03,
        "calibration_id": "cal_001",
        "model_version": "gaze-web-1.0",
        "device_profile": "balanced",
        "invalid_reason": None,
    }


def test_json_schema_enforces_valid_and_invalid_measurement_shapes():
    schema = GazeEvent.model_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    valid = _event(1, 10.0).model_dump()
    invalid = _event(
        2,
        20.0,
        None,
        None,
        tracking_status="invalid",
        confidence=0.3,
        uncertainty_x=0.4,
        uncertainty_y=0.2,
        invalid_reason="face_not_found",
    ).model_dump()

    validator.validate(valid)
    validator.validate(invalid)
    with pytest.raises(JSONSchemaValidationError):
        validator.validate({**valid, "tracking_status": "invalid"})


def test_invalid_measurement_requires_missing_coordinates_and_reason():
    invalid = _event(
        1,
        10.0,
        None,
        None,
        tracking_status="invalid",
        confidence=None,
        uncertainty_x=None,
        uncertainty_y=None,
        invalid_reason="face_not_found",
    )
    assert invalid.x is None
    assert invalid.invalid_reason == "face_not_found"

    with pytest.raises(ValidationError):
        _event(2, 20.0, tracking_status="invalid", invalid_reason=None)
    with pytest.raises(ValidationError):
        _event(3, 30.0, None, None)
    with pytest.raises(ValidationError):
        GazeEvent.model_validate({**invalid.model_dump(), "unreviewed_field": "ignored"})


def test_invalid_measurement_can_retain_quality_diagnostics():
    invalid = _event(
        4,
        40.0,
        None,
        None,
        tracking_status="invalid",
        confidence=0.3,
        uncertainty_x=0.4,
        uncertainty_y=0.2,
        invalid_reason="calibration_missing",
    )

    assert invalid.x is None
    assert invalid.confidence == 0.3
    assert invalid.uncertainty_x == 0.4


def test_measurement_quality_uses_explicit_study_policy():
    low_confidence = _event(1, 10.0, confidence=0.6)
    classification = classify_gaze_event(low_confidence, _policy())

    assert classification.category == "low_quality"
    assert classification.reasons == ("confidence_below_policy",)
    assert classify_gaze_event(_event(2, 20.0), _policy()).category == "usable"

    invalid = _event(
        3,
        30.0,
        None,
        None,
        tracking_status="invalid",
        confidence=None,
        uncertainty_x=None,
        uncertainty_y=None,
        invalid_reason="camera_unavailable",
    )
    rejected = classify_gaze_event(invalid, _policy())
    assert rejected.category == "rejected"
    assert rejected.reasons == ("camera_unavailable",)


def test_measurement_quality_reports_each_policy_violation():
    event = _event(1, 10.0, confidence=0.6, uncertainty_x=0.2, uncertainty_y=0.3)

    result = classify_gaze_event(event, _policy())

    assert result.category == "low_quality"
    assert result.reasons == (
        "confidence_below_policy",
        "horizontal_uncertainty_above_policy",
        "vertical_uncertainty_above_policy",
    )


def test_dwell_counts_only_adjacent_usable_samples_inside_the_same_aoi():
    aois = [
        AreaOfInterest(
            aoi_id="aoi-a",
            product_id="product-a",
            x=0.0,
            y=0.0,
            width=0.5,
            height=1.0,
            layout_revision="layout-1",
        ),
        AreaOfInterest(
            aoi_id="aoi-b",
            product_id="product-b",
            x=0.5,
            y=0.0,
            width=0.5,
            height=1.0,
            layout_revision="layout-1",
        ),
    ]
    events = [
        _event(1, 0.0),
        _event(2, 100.0),
        _event(3, 200.0),
        _event(4, 300.0, 0.75, 0.25),
        _event(5, 400.0, 0.75, 0.25),
    ]

    result = calculate_aoi_dwell(events, aois, _policy())

    assert result["product-a"].dwell_ms == 200.0
    assert result["product-a"].visible is True
    assert result["product-a"].first_visit_ms == 0.0
    assert result["product-a"].revisits == 0
    assert result["product-a"].attention_share == pytest.approx(2 / 3)
    assert result["product-b"].dwell_ms == 100.0
    assert result["product-b"].attention_share == pytest.approx(1 / 3)


def test_dwell_revisit_requires_a_separate_qualifying_visit():
    aois = [
        AreaOfInterest(
            aoi_id="aoi-a",
            product_id="product-a",
            x=0.0,
            y=0.0,
            width=0.5,
            height=1.0,
            layout_revision="layout-1",
        ),
        AreaOfInterest(
            aoi_id="aoi-b",
            product_id="product-b",
            x=0.5,
            y=0.0,
            width=0.5,
            height=1.0,
            layout_revision="layout-1",
        ),
    ]
    events = [
        _event(1, 0.0),
        _event(2, 100.0),
        _event(3, 200.0, 0.75, 0.25),
        _event(4, 300.0, 0.75, 0.25),
        _event(5, 400.0),
        _event(6, 500.0),
    ]

    result = calculate_aoi_dwell(events, aois, _policy())

    assert result["product-a"].qualifying_visits == 2
    assert result["product-a"].revisits == 1
    assert result["product-a"].first_visit_ms == 0.0


def test_invalid_low_quality_and_long_gap_samples_break_dwell_intervals():
    aoi = AreaOfInterest(
        aoi_id="aoi-a",
        product_id="product-a",
        x=0.0,
        y=0.0,
        width=1.0,
        height=1.0,
        layout_revision="layout-1",
    )
    invalid = _event(
        2,
        100.0,
        None,
        None,
        tracking_status="invalid",
        confidence=None,
        uncertainty_x=None,
        uncertainty_y=None,
        invalid_reason="face_not_found",
    )
    low_quality = _event(4, 400.0, confidence=0.2)
    events = [
        _event(1, 0.0),
        invalid,
        _event(3, 200.0),
        low_quality,
        _event(5, 700.0),
        _event(6, 950.0),
    ]

    result = calculate_aoi_dwell(events, [aoi], _policy())

    assert result["product-a"].dwell_ms == 0.0
    assert result["product-a"].visible is False
    assert result["product-a"].attention_share is None


def test_short_aoi_visit_contributes_dwell_but_is_not_qualifying_visibility():
    aoi = AreaOfInterest(
        aoi_id="aoi-a",
        product_id="product-a",
        x=0.0,
        y=0.0,
        width=1.0,
        height=1.0,
        layout_revision="layout-1",
    )

    result = calculate_aoi_dwell([_event(1, 0.0), _event(2, 50.0)], [aoi], _policy())

    assert result["product-a"].dwell_ms == 50.0
    assert result["product-a"].visible is False
    assert result["product-a"].first_visit_ms is None


def test_dwell_rejects_duplicate_or_out_of_order_samples_and_overlapping_aois():
    aoi = AreaOfInterest(
        aoi_id="aoi-a",
        product_id="product-a",
        x=0.0,
        y=0.0,
        width=0.7,
        height=1.0,
        layout_revision="layout-1",
    )
    overlapping = AreaOfInterest(
        aoi_id="aoi-b",
        product_id="product-b",
        x=0.5,
        y=0.0,
        width=0.5,
        height=1.0,
        layout_revision="layout-1",
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        calculate_aoi_dwell([_event(1, 0.0), _event(1, 100.0)], [aoi], _policy())
    with pytest.raises(ValueError, match="overlap"):
        calculate_aoi_dwell([_event(1, 0.0)], [aoi, overlapping], _policy())
