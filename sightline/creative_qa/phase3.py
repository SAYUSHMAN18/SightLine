"""Conservative product visibility and caption-overlap review cues."""

from .contracts import Brief

MAX_TRACK_GAP_MS = 1500
MIN_TRACK_IOU = 0.1


def analyze_phase3(
    brief: Brief,
    detections,
    shot_boundaries,
    ocr_observations,
    *,
    visual_error=None,
    ocr_error=None,
):
    checks = []
    if brief.minimum_product_reveal_seconds is not None:
        checks.append(
            _product_reveal_check(
                brief, detections, shot_boundaries, visual_error
            )
        )
    if brief.reframe_safe_margin is not None:
        checks.append(_reframe_check(brief, detections, visual_error))
    if brief.max_caption_overlap_seconds is not None:
        checks.append(
            _caption_overlap_check(
                brief,
                detections,
                ocr_observations,
                visual_error=visual_error,
                ocr_error=ocr_error,
            )
        )
    return checks


def _product_reveal_check(brief, detections, shot_boundaries, visual_error):
    expected = {
        "minimum_seconds": brief.minimum_product_reveal_seconds,
        "references": [str(value) for value in brief.product_reference_ids],
    }
    if visual_error:
        return _check(
            "product_reveal",
            "not_assessable",
            expected,
            None,
            reason=visual_error,
        )
    runs = _detection_runs(detections)
    qualified = [
        run
        for run in runs
        if run["duration_seconds"] >= brief.minimum_product_reveal_seconds
    ]
    reason = (
        "Candidate reveal intervals require visual confirmation"
        if qualified
        else "No candidate interval met the minimum using consecutive sampled frames"
    )
    if not detections:
        reason = "No approved-product candidate was detected in the sampled frames"
    return _check(
        "product_reveal",
        "review" if detections else "not_assessable",
        expected,
        {
            "candidate_runs": runs[:30],
            "qualified_reveals": qualified[:30],
            "sampled_matches": len(detections),
            "shot_boundaries_ms": shot_boundaries[:30],
        },
        reason=reason,
        evidence=qualified[:30],
    )


def _reframe_check(brief, detections, visual_error):
    expected = {
        "safe_margin": brief.reframe_safe_margin,
        "references": [str(value) for value in brief.product_reference_ids],
    }
    if visual_error:
        return _check(
            "reframe_integrity",
            "not_assessable",
            expected,
            None,
            reason=visual_error,
        )
    if not detections:
        return _check(
            "reframe_integrity",
            "not_assessable",
            expected,
            {"detections": 0, "outside_safe_area": []},
            reason="No approved-product candidate was available to evaluate",
        )
    margin = brief.reframe_safe_margin
    outside = [
        detection
        for detection in detections
        if not _inside_margin(detection["bounds_normalized"], margin)
    ]
    return _check(
        "reframe_integrity",
        "review",
        expected,
        {
            "detections": len(detections),
            "outside_safe_area": outside[:30],
        },
        reason=(
            "Review candidate bounds that exceed the configured safe area"
            if outside
            else "Candidate bounds are inside the safe area; confirm against the source"
        ),
        evidence=outside[:30],
    )


def _caption_overlap_check(
    brief, detections, ocr_observations, *, visual_error=None, ocr_error=None
):
    expected = {
        "maximum_seconds": brief.max_caption_overlap_seconds,
        "caption_region_top": brief.caption_region_top,
    }
    if visual_error:
        return _check(
            "caption_overlap",
            "not_assessable",
            expected,
            None,
            reason=visual_error,
        )
    if ocr_error:
        return _check(
            "caption_overlap",
            "not_assessable",
            expected,
            None,
            reason=ocr_error,
        )
    if not detections:
        return _check(
            "caption_overlap",
            "not_assessable",
            expected,
            {"overlaps": [], "intervals": []},
            reason="No approved-product candidate was available to evaluate",
        )

    by_timestamp = {}
    for detection in detections:
        by_timestamp.setdefault(detection["start_ms"], []).append(detection)
    overlaps = []
    for observation in ocr_observations:
        timestamp = observation["start_ms"]
        for line in observation.get("lines", []):
            caption_box = line["bounds_normalized"]
            if caption_box["y"] + caption_box["height"] / 2 < brief.caption_region_top:
                continue
            for detection in by_timestamp.get(timestamp, []):
                fraction = _overlap_fraction(
                    caption_box, detection["bounds_normalized"]
                )
                if fraction <= 0:
                    continue
                overlaps.append(
                    {
                        "start_ms": timestamp,
                        "end_ms": timestamp + 1000,
                        "reference_id": detection["reference_id"],
                        "product": detection["product"],
                        "text": line["text"],
                        "caption_bounds": caption_box,
                        "product_bounds": detection["bounds_normalized"],
                        "overlap_fraction": round(fraction, 3),
                        "shot_id": detection["shot_id"],
                    }
                )
    samples = {}
    for overlap in overlaps:
        key = (
            overlap["reference_id"],
            overlap["shot_id"],
            overlap["start_ms"],
        )
        previous = samples.get(key)
        if previous is None or overlap["overlap_fraction"] > previous["overlap_fraction"]:
            samples[key] = overlap
    intervals = _overlap_intervals(list(samples.values()))
    exceeded = [
        interval
        for interval in intervals
        if interval["duration_seconds"] > brief.max_caption_overlap_seconds
    ]
    return _check(
        "caption_overlap",
        "review",
        expected,
        {
            "overlaps": overlaps[:30],
            "intervals": intervals[:30],
            "exceeding_intervals": exceeded[:30],
        },
        reason=(
            "OCR/product overlap cues are sampled evidence for human review"
            if overlaps
            else "No overlap was detected in sampled caption-region text; review unsampled frames"
        ),
        evidence=overlaps[:30],
    )


def _detection_runs(detections):
    ordered = sorted(
        detections,
        key=lambda item: (
            item["reference_id"],
            item["shot_id"],
            item["start_ms"],
        ),
    )
    groups = []
    current = []
    for detection in ordered:
        if current:
            previous = current[-1]
            gap = detection["start_ms"] - previous["start_ms"]
            continues = (
                detection["reference_id"] == previous["reference_id"]
                and detection["shot_id"] == previous["shot_id"]
                and 0 < gap <= MAX_TRACK_GAP_MS
                and _box_iou(
                    detection["bounds_normalized"],
                    previous["bounds_normalized"],
                )
                >= MIN_TRACK_IOU
            )
            if not continues:
                groups.append(current)
                current = []
        current.append(detection)
    if current:
        groups.append(current)

    runs = []
    for group in groups:
        first, last = group[0], group[-1]
        runs.append(
            {
                "reference_id": first["reference_id"],
                "product": first["product"],
                "start_ms": first["start_ms"],
                "end_ms": last["start_ms"],
                "duration_seconds": round(
                    (last["start_ms"] - first["start_ms"]) / 1000, 3
                ),
                "samples": len(group),
                "start_bounds": first["bounds_normalized"],
                "end_bounds": last["bounds_normalized"],
                "shot_id": first["shot_id"],
            }
        )
    return sorted(runs, key=lambda run: (run["start_ms"], run["product"]))


def _overlap_intervals(overlaps):
    ordered = sorted(
        overlaps,
        key=lambda item: (
            item["reference_id"],
            item["shot_id"],
            item["start_ms"],
        ),
    )
    groups = []
    current = []
    for overlap in ordered:
        if current:
            previous = current[-1]
            gap = overlap["start_ms"] - previous["start_ms"]
            if (
                overlap["reference_id"] != previous["reference_id"]
                or overlap["shot_id"] != previous["shot_id"]
                or gap <= 0
                or gap > MAX_TRACK_GAP_MS
                or _box_iou(
                    overlap["product_bounds"], previous["product_bounds"]
                )
                < MIN_TRACK_IOU
            ):
                groups.append(current)
                current = []
        current.append(overlap)
    if current:
        groups.append(current)
    return [
        {
            "reference_id": group[0]["reference_id"],
            "product": group[0]["product"],
            "start_ms": group[0]["start_ms"],
            "end_ms": group[-1]["start_ms"],
            "duration_seconds": round(
                (group[-1]["start_ms"] - group[0]["start_ms"]) / 1000, 3
            ),
            "samples": len(group),
            "shot_id": group[0]["shot_id"],
        }
        for group in groups
    ]


def _inside_margin(bounds, margin):
    return (
        bounds["x"] >= margin
        and bounds["y"] >= margin
        and bounds["x"] + bounds["width"] <= 1 - margin
        and bounds["y"] + bounds["height"] <= 1 - margin
    )


def _overlap_fraction(first, second):
    left = max(first["x"], second["x"])
    top = max(first["y"], second["y"])
    right = min(first["x"] + first["width"], second["x"] + second["width"])
    bottom = min(first["y"] + first["height"], second["y"] + second["height"])
    intersection = max(0, right - left) * max(0, bottom - top)
    area = first["width"] * first["height"]
    return intersection / area if area > 0 else 0


def _box_iou(first, second):
    left = max(first["x"], second["x"])
    top = max(first["y"], second["y"])
    right = min(first["x"] + first["width"], second["x"] + second["width"])
    bottom = min(first["y"] + first["height"], second["y"] + second["height"])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (
        first["width"] * first["height"]
        + second["width"] * second["height"]
        - intersection
    )
    return intersection / union if union > 0 else 0


def _check(rule, status, expected, observed, *, reason=None, evidence=()):
    return {
        "rule": rule,
        "status": status,
        "expected": expected,
        "observed": observed,
        "intervals": [],
        "evidence": list(evidence),
        "reason": reason,
    }
