"""Conservative AOI dwell calculations over validated, versioned gaze events."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .measurements import GazeEvent, GazeQualityPolicy, classify_gaze_event


class AreaOfInterest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    aoi_id: str = Field(min_length=1, max_length=128)
    product_id: str = Field(min_length=1, max_length=128)
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)
    layout_revision: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_bounds(self) -> AreaOfInterest:
        if self.x + self.width > 1.0 + 1e-9 or self.y + self.height > 1.0 + 1e-9:
            raise ValueError("AOI must fit within normalized study-area bounds")
        return self


def generate_four_product_aois(
    layout_revision: str,
    product_ids: Sequence[str],
) -> tuple[AreaOfInterest, ...]:
    """Generate the actual 2x2 row-major bounds used by the Shelf renderer."""
    if len(layout_revision) < 1 or len(layout_revision) > 128:
        raise ValueError("layout revision must contain 1 to 128 characters")
    if len(product_ids) != 4:
        raise ValueError("a four-product shelf layout requires exactly four products")
    if len(set(product_ids)) != 4:
        raise ValueError("each four-product shelf position requires a unique product")
    aois = []
    for position, product_id in enumerate(product_ids):
        row, column = divmod(position, 2)
        aois.append(
            AreaOfInterest(
                aoi_id=f"position-{position + 1}",
                product_id=product_id,
                x=column * 0.5,
                y=row * 0.5,
                width=0.5,
                height=0.5,
                layout_revision=layout_revision,
            )
        )
    _validate_aois(list(aois))
    return tuple(aois)


@dataclass(frozen=True)
class AoiDwell:
    aoi_id: str
    product_id: str
    dwell_ms: float
    qualifying_visits: int
    first_visit_ms: float | None
    revisits: int
    visible: bool
    attention_share: float | None


def _validate_aois(aois: Sequence[AreaOfInterest]) -> None:
    if not aois:
        raise ValueError("at least one AOI is required")
    if len({aoi.aoi_id for aoi in aois}) != len(aois):
        raise ValueError("AOI identifiers must be unique")
    if len({aoi.product_id for aoi in aois}) != len(aois):
        raise ValueError("each product must have exactly one AOI")
    if len({aoi.layout_revision for aoi in aois}) != 1:
        raise ValueError("AOIs must share one layout revision")
    for index, left in enumerate(aois):
        for right in aois[index + 1 :]:
            overlap_width = min(left.x + left.width, right.x + right.width) - max(left.x, right.x)
            overlap_height = min(left.y + left.height, right.y + right.height) - max(left.y, right.y)
            if overlap_width > 1e-9 and overlap_height > 1e-9:
                raise ValueError("product AOIs cannot overlap")


def _contains(aoi: AreaOfInterest, x: float, y: float) -> bool:
    right = aoi.x + aoi.width
    bottom = aoi.y + aoi.height
    inside_x = aoi.x <= x and (x < right or (right >= 1.0 - 1e-9 and x == 1.0))
    inside_y = aoi.y <= y and (y < bottom or (bottom >= 1.0 - 1e-9 and y == 1.0))
    return inside_x and inside_y


def _aoi_for(event: GazeEvent, aois: Sequence[AreaOfInterest]) -> AreaOfInterest | None:
    if event.x is None or event.y is None:
        return None
    return next((aoi for aoi in aois if _contains(aoi, event.x, event.y)), None)


def calculate_aoi_dwell(
    events: Sequence[GazeEvent],
    aois: Sequence[AreaOfInterest],
    policy: GazeQualityPolicy,
) -> dict[str, AoiDwell]:
    """Count intervals only when both adjacent samples pass policy and share an AOI.

    Invalid, low-quality, out-of-AOI, reordered, duplicate, and overlong-gap
    samples never bridge or fill missing gaze intervals.
    """
    _validate_aois(aois)
    ordered_aois = tuple(sorted(aois, key=lambda aoi: aoi.product_id))
    previous_sequence = -1
    previous_time = -1.0
    for event in events:
        if event.sequence <= previous_sequence or event.capture_time_ms <= previous_time:
            raise ValueError("gaze sequence and capture times must be strictly increasing")
        previous_sequence = event.sequence
        previous_time = event.capture_time_ms

    dwell: dict[str, float] = {aoi.product_id: 0.0 for aoi in ordered_aois}
    visits: dict[str, int] = {aoi.product_id: 0 for aoi in ordered_aois}
    first_visit: dict[str, float | None] = {
        aoi.product_id: None for aoi in ordered_aois
    }
    active_product: str | None = None
    active_start_ms: float | None = None
    active_visit_ms = 0.0

    def finish_visit() -> None:
        nonlocal active_product, active_start_ms, active_visit_ms
        if (
            active_product is not None
            and active_start_ms is not None
            and active_visit_ms >= policy.minimum_visit_ms
        ):
            visits[active_product] += 1
            if first_visit[active_product] is None:
                first_visit[active_product] = active_start_ms
        active_product = None
        active_start_ms = None
        active_visit_ms = 0.0

    for previous, current in zip(events, events[1:]):
        gap_ms = current.capture_time_ms - previous.capture_time_ms
        previous_usable = classify_gaze_event(previous, policy).category == "usable"
        current_usable = classify_gaze_event(current, policy).category == "usable"
        previous_aoi = _aoi_for(previous, ordered_aois) if previous_usable else None
        current_aoi = _aoi_for(current, ordered_aois) if current_usable else None

        if (
            previous_usable
            and current_usable
            and previous.calibration_id == current.calibration_id
            and gap_ms <= policy.maximum_gap_ms
            and previous_aoi is not None
            and current_aoi is not None
            and previous_aoi.product_id == current_aoi.product_id
        ):
            product_id = current_aoi.product_id
            dwell[product_id] += gap_ms
            if active_product == product_id:
                active_visit_ms += gap_ms
            else:
                finish_visit()
                active_product = product_id
                active_start_ms = previous.capture_time_ms
                active_visit_ms = gap_ms
        else:
            finish_visit()
            if current_usable and current_aoi is not None:
                active_product = current_aoi.product_id
                active_start_ms = current.capture_time_ms

    finish_visit()
    total_dwell = sum(dwell.values())
    result: dict[str, AoiDwell] = {}
    for aoi in ordered_aois:
        product_dwell = round(dwell[aoi.product_id], 3)
        product_visits = visits[aoi.product_id]
        result[aoi.product_id] = AoiDwell(
            aoi_id=aoi.aoi_id,
            product_id=aoi.product_id,
            dwell_ms=product_dwell,
            qualifying_visits=product_visits,
            first_visit_ms=first_visit[aoi.product_id],
            revisits=max(0, product_visits - 1),
            visible=product_visits > 0,
            attention_share=(
                round(dwell[aoi.product_id] / total_dwell, 6) if total_dwell > 0 else None
            ),
        )
    return result
