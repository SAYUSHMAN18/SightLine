"""Volatile within-session tracker (FR-04, R-05). Integer ids live in RAM only; no appearance embeddings
(no re-identification across sessions or cameras, PRD red line #1). Constant-velocity + IoU/Hungarian association."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Track:
    pid: int
    box: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4))
    missed_ms: float = 0.0
    last_t: float = 0.0
    depth: float | None = None

    def predict(self, t_ms: float) -> np.ndarray:
        return self.box + self.vel * max(t_ms - self.last_t, 0.0) / 1000.0


class VolatileTracker:
    def __init__(self, iou_min: float = 0.2, expire_ms: float = 1500.0, on_event=None, depth_weight: float = 1.0, max_dz_m: float = 3.0):
        self.iou_min, self.expire_ms = iou_min, expire_ms
        self.depth_weight, self.max_dz = depth_weight, max_dz_m          # PLACEHOLDERS
        self.tracks: dict[int, Track] = {}
        self._next = 0
        self.on_event = on_event or (lambda e: None)

    def reset_session(self) -> None:
        """Ids expire permanently with the session (FR-04) - the counter restarts too, so ids carry no cross-session meaning."""
        self.tracks.clear(); self._next = 0

    def update(self, boxes: list[np.ndarray], t_ms: float, depths: list[float | None] | None = None) -> list[tuple[int, np.ndarray]]:
        """`depths`: metric depth of each detection (e.g. median depth at the person-box centre). When given, association also
        uses depth continuity (R-05): overlapping boxes at clearly different depths are different people."""
        depths = depths or [None] * len(boxes)
        ids = list(self.tracks)
        assigned: dict[int, int] = {}
        if ids and boxes:
            def pair_cost(i, j):
                tr, z = self.tracks[i], depths[j]
                ov = iou(tr.predict(t_ms), np.asarray(boxes[j], float))
                if ov < self.iou_min:
                    return 1e3
                if z is not None and tr.depth is not None:
                    dz = abs(z - tr.depth)
                    if dz > self.max_dz:
                        return 1e3                                   # same pixels, different depth => different person
                    return (1.0 - ov) + self.depth_weight * min(dz / self.max_dz, 1.0)
                return 1.0 - ov
            cost = np.array([[pair_cost(i, j) for j in range(len(boxes))] for i in ids])
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < 1e3:
                    assigned[c] = ids[r]
        out = []
        for j, b in enumerate(boxes):
            b = np.asarray(b, float)
            if j in assigned:
                tr = self.tracks[assigned[j]]
                dt = max(t_ms - tr.last_t, 1.0) / 1000.0
                tr.vel = 0.7 * tr.vel + 0.3 * (b - tr.box) / dt
                tr.box, tr.last_t, tr.missed_ms = b, t_ms, 0.0
                if depths[j] is not None:
                    tr.depth = depths[j] if tr.depth is None else 0.6 * tr.depth + 0.4 * depths[j]
            else:
                tr = Track(self._next, b, last_t=t_ms, depth=depths[j]); self.tracks[tr.pid] = tr; self._next += 1
            out.append((tr.pid, b))
        seen = {pid for pid, _ in out}
        for pid in list(self.tracks):
            if pid not in seen:
                tr = self.tracks[pid]; tr.missed_ms += max(t_ms - tr.last_t, 0.0); tr.last_t = t_ms
                if tr.missed_ms > self.expire_ms:
                    del self.tracks[pid]
                    self.on_event({"type": "track_expired", "person_id": pid})
        return out
