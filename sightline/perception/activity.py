"""Conservative local activity labels derived from gaze and head-pose estimates."""

from __future__ import annotations

import math


class BlinkTracker:
    """Count only observed bilateral closures followed by a timely reopening."""

    _MIN_OPEN_SAMPLES = 3
    _MAX_SAMPLE_GAP_MS = 750
    _MAX_BLINK_MS = 800

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_ms: int | None = None
        self._open_samples: list[list[float]] = [[], []]
        self._baseline: list[float | None] = [None, None]
        self._closed_at: int | None = None
        self._expired = False

    def _clear_sequence(self) -> None:
        self._closed_at = None
        self._expired = False

    def _break_sequence(self) -> None:
        self._expired = self._closed_at is not None or self._expired
        self._closed_at = None

    def update(self, eyes, at_ms: int, *, open_candidate: bool) -> bool:
        if not isinstance(eyes, (list, tuple)) or len(eyes) != 2:
            self._break_sequence()
            self._last_ms = at_ms
            return False

        values = []
        for eye in eyes:
            openness = eye.get("openness") if isinstance(eye, dict) else None
            if (not isinstance(openness, (int, float)) or isinstance(openness, bool)
                    or not math.isfinite(openness) or not 0 <= openness <= .68):
                self._break_sequence()
                self._last_ms = at_ms
                return False
            values.append(float(openness))

        if self._last_ms is not None:
            gap = at_ms - self._last_ms
            if gap <= 0 or gap > self._MAX_SAMPLE_GAP_MS:
                self._break_sequence()
                if gap > 1500:
                    self._open_samples = [[], []]
                    self._baseline = [None, None]
        self._last_ms = at_ms

        if any(baseline is None for baseline in self._baseline):
            if open_candidate and all(value >= .15 for value in values):
                for index, value in enumerate(values):
                    if self._baseline[index] is None:
                        samples = self._open_samples[index]
                        samples.append(value)
                        if len(samples) >= self._MIN_OPEN_SAMPLES:
                            ordered = sorted(samples)
                            self._baseline[index] = ordered[len(ordered) // 2]
                if all(baseline is not None for baseline in self._baseline):
                    self._clear_sequence()
            return False

        baselines = [float(value) for value in self._baseline]
        closed = all(value <= max(.08, baseline * .60)
                     for value, baseline in zip(values, baselines))
        opened = all(value >= max(.13, baseline * .78)
                     for value, baseline in zip(values, baselines))

        if closed and not self._expired:
            if self._closed_at is None:
                self._closed_at = at_ms
            elif at_ms - self._closed_at > self._MAX_BLINK_MS:
                self._closed_at = None
                self._expired = True
        elif opened:
            blink = (
                not self._expired
                and self._closed_at is not None
                and 50 <= at_ms - self._closed_at <= self._MAX_BLINK_MS
            )
            self._clear_sequence()
            if open_candidate:
                for index, value in enumerate(values):
                    baseline = baselines[index]
                    self._baseline[index] = baseline * .98 + value * .02
            return blink
        elif self._closed_at is not None and at_ms - self._closed_at > self._MAX_BLINK_MS:
            self._closed_at = None
            self._expired = True

        return False


class ActivityTracker:
    def __init__(self) -> None:
        self._last_pose: tuple[float, float, float] | None = None
        self._last_pose_ms: int | None = None
        self._moving_until_ms = 0
        self._blinks = BlinkTracker()

    def update(self, faces: list[dict], at_ms: int) -> list[str]:
        if len(faces) != 1:
            self._last_pose = None
            self._last_pose_ms = None
            self._moving_until_ms = 0
            self._blinks.reset()
            return []

        face = faces[0]
        labels: set[str] = set()
        if face.get("gaze_status") == "eyes_closed":
            labels.add("eyes_closed")
        if self._blinks.update(
            face.get("eyes"), at_ms, open_candidate=face.get("gaze_status") == "estimated"
        ):
            labels.add("blink")

        angles = face.get("gaze_angles_deg")
        if face.get("gaze_status") == "estimated" and isinstance(angles, (list, tuple)) and len(angles) == 2:
            yaw = angles[0]
            if isinstance(yaw, (int, float)) and math.isfinite(yaw):
                if yaw <= -12:
                    labels.add("gaze_left")
                elif yaw >= 12:
                    labels.add("gaze_right")

        pose = face.get("head_pose_deg")
        current_pose = None
        if isinstance(pose, (list, tuple)) and len(pose) == 3 and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in pose
        ):
            current_pose = tuple(float(value) for value in pose)

        if current_pose is None:
            self._last_pose = None
            self._last_pose_ms = None
            self._moving_until_ms = 0
        else:
            if self._last_pose is not None and self._last_pose_ms is not None:
                elapsed_ms = at_ms - self._last_pose_ms
                if 0 < elapsed_ms <= 500:
                    delta = max(
                        abs((current - previous + 180) % 360 - 180)
                        for current, previous in zip(current_pose, self._last_pose)
                    )
                    if delta >= 5:
                        self._moving_until_ms = at_ms + 400
            if at_ms <= self._moving_until_ms:
                labels.add("head_moving")
            self._last_pose = current_pose
            self._last_pose_ms = at_ms

        return [
            label for label in ("eyes_closed", "blink", "gaze_left", "gaze_right", "head_moving")
            if label in labels
        ]
