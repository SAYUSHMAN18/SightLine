"""Adaptive degradation governor L0-L4 (PRD Sec 9 / Fig 6), FR-16.

Escalate one tier after 3 consecutive overrun frames; >=85C jumps straight to L4.
De-escalate one tier only after >=5 s of sustained headroom (>=10% below the lower tier's
trigger and >=3C below its temp ceiling). Clock is injected so it is deterministic in tests."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
from .. import constants as C


@dataclass(frozen=True)
class TierPolicy:
    tier: int
    name: str
    detector: str            # "every_frame" | "every_2nd" | "head_box_only"
    eye_model: str           # "full" | "fp16_fast" | "active_only" | "head_pose_proxy"
    gazelle_cadence: int     # 0 = suspended
    depth: str               # "every_frame" | "cadence_2" | "cached_plane" | "disabled"
    depth_cadence: int
    dwpose: str              # "full_micro" | "zones18" | "cone_gated_div2" | "top1_active" | "bbox_only"
    micro_zones: bool
    uncertainty_mult: float


POLICIES = (
    TierPolicy(0, "Full Precision", "every_frame", "full", 1, "every_frame", 1, "full_micro", True, C.TIER_UNCERTAINTY_MULT[0]),
    TierPolicy(1, "Light Shed", "every_frame", "full", 1, "every_frame", 1, "zones18", False, C.TIER_UNCERTAINTY_MULT[1]),
    TierPolicy(2, "Medium Shed", "every_frame", "fp16_fast", 2, "cadence_2", 2, "cone_gated_div2", False, C.TIER_UNCERTAINTY_MULT[2]),
    TierPolicy(3, "Heavy Shed", "every_2nd", "active_only", 3, "cached_plane", 0, "top1_active", False, C.TIER_UNCERTAINTY_MULT[3]),
    TierPolicy(4, "Emergency Fallback", "head_box_only", "head_pose_proxy", 0, "disabled", 0, "bbox_only", False, C.TIER_UNCERTAINTY_MULT[4]),
)


def _band(value: float, bounds: tuple[float, ...]) -> int:
    """Tier implied by a metric: number of escalation boundaries it has reached."""
    return sum(1 for b in bounds if value >= b)


class DegradationGovernor:
    def __init__(self, on_transition: Optional[Callable[[dict], None]] = None,
                 on_sustained_alert: Optional[Callable[[dict], None]] = None):
        self.tier = 0
        self._over = 0
        self._headroom_since: Optional[float] = None
        self._high_since: Optional[float] = None
        self._alerted = False
        self.on_transition = on_transition or (lambda e: None)
        self.on_sustained_alert = on_sustained_alert or (lambda e: None)

    @property
    def policy(self) -> TierPolicy:
        return POLICIES[self.tier]

    @staticmethod
    def required_tier(gpu_util_pct: float, temp_c: float, latency_ms: float) -> int:
        return max(_band(gpu_util_pct, C.LADDER_GPU_UTIL_PCT), _band(temp_c, C.LADDER_TEMP_C),
                   _band(latency_ms, C.LADDER_LATENCY_MS))

    @staticmethod
    def _has_headroom_below(tier: int, gpu: float, temp: float, lat: float) -> bool:
        """Can we sit comfortably at tier-1? Boundary index tier-1 is the (tier-1 -> tier) trigger."""
        i = tier - 1
        return (gpu <= C.LADDER_GPU_UTIL_PCT[i] * (1 - C.LADDER_RECOVER_UTIL_MARGIN)
                and lat <= C.LADDER_LATENCY_MS[i] * (1 - C.LADDER_RECOVER_UTIL_MARGIN)
                and temp <= C.LADDER_TEMP_C[i] - C.LADDER_RECOVER_TEMP_MARGIN_C)

    def update(self, now_s: float, *, gpu_util_pct: float, temp_c: float, latency_ms: float) -> int:
        req = self.required_tier(gpu_util_pct, temp_c, latency_ms)
        # thermal hard trip: skip the ladder entirely
        if temp_c >= C.LADDER_TEMP_C[3] and self.tier != 4:
            self._set(4, now_s, "thermal_hard_trip", gpu_util_pct, temp_c, latency_ms)
            self._over = 0
        elif req > self.tier:
            self._over += 1
            self._headroom_since = None
            if self._over >= C.LADDER_ESCALATE_FRAMES:
                self._set(self.tier + 1, now_s, "overrun", gpu_util_pct, temp_c, latency_ms)
                self._over = 0
        else:
            self._over = 0
            if self.tier > 0 and self._has_headroom_below(self.tier, gpu_util_pct, temp_c, latency_ms):
                if self._headroom_since is None:
                    self._headroom_since = now_s
                elif now_s - self._headroom_since >= C.LADDER_RECOVER_SECONDS:
                    self._set(self.tier - 1, now_s, "recovered", gpu_util_pct, temp_c, latency_ms)
            else:
                self._headroom_since = None
        # sustained L3/L4 alert
        if self.tier >= 3:
            if self._high_since is None:
                self._high_since = now_s
            elif not self._alerted and now_s - self._high_since > C.LADDER_ALERT_PERSIST_S:
                self._alerted = True
                self.on_sustained_alert({"type": "degradation_sustained", "tier": f"L{self.tier}",
                                         "persisted_s": now_s - self._high_since})
        else:
            self._high_since, self._alerted = None, False
        return self.tier

    def _set(self, new: int, now_s: float, reason: str, gpu: float, temp: float, lat: float) -> None:
        old, self.tier = self.tier, new
        self._headroom_since = None
        if new < 3:
            self._high_since, self._alerted = None, False
        self.on_transition({"type": "tier_transition", "from": f"L{old}", "to": f"L{new}", "reason": reason,
                            "t": now_s, "gpu_util_pct": gpu, "temp_c": temp, "latency_ms": lat})
