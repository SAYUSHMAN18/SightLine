import pytest
from uuid import uuid4

from sightline.creative_qa.contracts import Brief
from sightline.creative_qa.phase2 import analyze_phase2
from sightline.creative_qa.phase3 import analyze_phase3
from creative_fixtures import make_phase2_mp4, make_product_reference


def _detection(timestamp, *, shot=0, x=0.2, y=0.2, width=0.3, height=0.5):
    return {
        "reference_id": "approved-pack",
        "product": "SKU 42",
        "start_ms": timestamp,
        "end_ms": timestamp + 1000,
        "shot_id": shot,
        "bounds_normalized": {
            "x": x,
            "y": y,
            "width": width,
            "height": height,
        },
    }


def test_reveal_duration_uses_consecutive_samples_and_resets_at_cuts():
    brief = Brief(
        product_reference_ids=[uuid4()],
        minimum_product_reveal_seconds=1.5,
    )
    detections = [_detection(0), _detection(1000), _detection(2000)]
    (continuous,) = analyze_phase3(brief, detections, [], [])
    assert continuous["observed"]["qualified_reveals"][0]["duration_seconds"] == 2

    gaps = [_detection(0), _detection(1000), _detection(3000)]
    (gap_result,) = analyze_phase3(brief, gaps, [], [])
    assert gap_result["observed"]["qualified_reveals"] == []

    cut = [
        _detection(0),
        _detection(1000),
        _detection(2000, shot=1),
        _detection(3000, shot=1),
    ]
    (cut_result,) = analyze_phase3(brief, cut, [2000], [])
    assert cut_result["observed"]["qualified_reveals"] == []
    assert cut_result["observed"]["shot_boundaries_ms"] == [2000]


def test_reframe_integrity_reports_bounds_outside_configured_margin():
    brief = Brief(
        product_reference_ids=[uuid4()],
        reframe_safe_margin=0.05,
    )
    (check,) = analyze_phase3(
        brief,
        [_detection(0, x=-0.02)],
        [],
        [],
    )
    assert check["rule"] == "reframe_integrity"
    assert check["status"] == "review"
    assert len(check["observed"]["outside_safe_area"]) == 1


def test_caption_overlap_requires_consecutive_sample_evidence():
    brief = Brief(
        product_reference_ids=[uuid4()],
        max_caption_overlap_seconds=0.5,
        caption_region_top=0.6,
    )
    detections = [_detection(0), _detection(1000)]
    observations = [
        {
            "start_ms": timestamp,
            "lines": [
                {
                    "text": "SPECIAL OFFER",
                    "bounds_normalized": {
                        "x": 0.25,
                        "y": 0.66,
                        "width": 0.2,
                        "height": 0.04,
                    },
                }
            ],
        }
        for timestamp in (0, 1000)
    ]
    (check,) = analyze_phase3(brief, detections, [], observations)
    assert check["status"] == "review"
    assert check["observed"]["exceeding_intervals"][0]["duration_seconds"] == 1

    (missing_ocr,) = analyze_phase3(
        brief,
        detections,
        [],
        [],
        ocr_error="Missing Tesseract language data: hin",
    )
    assert missing_ocr["status"] == "not_assessable"


def test_phase3_brief_requires_product_references():
    with pytest.raises(ValueError, match="Movement checks require"):
        Brief(minimum_product_reveal_seconds=2)


def test_cpu_sampled_cut_breaks_reveal_and_flags_reframe(tmp_path):
    reference_path = make_product_reference(tmp_path / "front.png")
    clip = make_phase2_mp4(
        tmp_path / "cut.mp4",
        reference_path,
        cut_after_frame=38,
        product_position=(0, 70),
    )
    reference_id = uuid4()
    brief = Brief(
        product_reference_ids=[reference_id],
        minimum_product_reveal_seconds=1.5,
        reframe_safe_margin=0.05,
    )
    checks = {
        check["rule"]: check
        for check in analyze_phase2(
            clip,
            brief,
            [
                {
                    "id": str(reference_id),
                    "name": "SKU 42",
                    "path": str(reference_path),
                }
            ],
        )
    }
    assert checks["product_reveal"]["observed"]["shot_boundaries_ms"]
    assert checks["product_reveal"]["observed"]["qualified_reveals"] == []
    assert checks["reframe_integrity"]["observed"]["outside_safe_area"]
