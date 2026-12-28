"""Runtime-neutral tracker boundary for Shelf measurement producers."""
from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .measurements import GazeEvent

FrameT = TypeVar("FrameT")


class TrackerFrameContext(BaseModel):
    """Session-relative identity and calibration context for one local frame."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sequence: int = Field(ge=0, strict=True)
    capture_time_ms: float = Field(ge=0)
    calibration_id: str | None = Field(default=None, min_length=1, max_length=128)


@runtime_checkable
class GazeTracker(Protocol[FrameT]):
    """Async adapter contract; frame types remain local to their runtime."""

    async def initialize(self) -> None: ...

    async def process(
        self, frame: FrameT, context: TrackerFrameContext
    ) -> GazeEvent: ...

    async def close(self) -> None: ...


async def process_tracker_frame(
    tracker: GazeTracker[FrameT],
    frame: FrameT,
    context: TrackerFrameContext,
) -> GazeEvent:
    """Run one frame and reject output that cannot be tied to its input."""
    event = await tracker.process(frame, context)
    if not isinstance(event, GazeEvent):
        raise TypeError("tracker must return a validated GazeEvent")
    if (
        event.sequence != context.sequence
        or event.capture_time_ms != context.capture_time_ms
        or event.calibration_id != context.calibration_id
    ):
        raise ValueError("tracker event identity must match its frame context")
    return event
