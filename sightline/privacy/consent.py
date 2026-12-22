"""DPDP Section 9 child-context consent gate (FR-22, App B-04).

Registry interface: real deployments must back `ConsentStore` with a *verifiable* parental-consent
system. This module enforces the gate; it does not (and cannot) verify consent itself."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

REF_RE = re.compile(r"^cns_[0-9a-f]{8}$")
POLICY_MINOR = "dpdp_sec9_minor_verified"
POLICY_ADULT = "dpdp_adult_notice"


class ConsentError(Exception):
    pass


@dataclass
class ConsentRecord:
    ref_id: str
    stream_id: str
    expires_at: float | None = None
    revoked: bool = False


@dataclass
class ConsentStore:
    _records: dict = field(default_factory=dict)

    def register(self, ref_id: str, stream_id: str, expires_at: float | None = None) -> ConsentRecord:
        if not REF_RE.fullmatch(ref_id):
            raise ConsentError("consent_ref_id must match cns_<8 hex>")
        if ref_id in self._records:
            raise ConsentError("reference already used; issue a new reference")
        if len(self._records) >= 4096:
            raise ConsentError("consent registry at capacity")
        rec = ConsentRecord(ref_id, stream_id, expires_at)
        self._records[ref_id] = rec
        return rec

    def revoke(self, ref_id: str) -> None:
        if ref_id in self._records:
            self._records[ref_id].revoked = True

    def is_valid(self, ref_id: str | None, stream_id: str, now: float | None = None) -> bool:
        rec = self._records.get(ref_id or "")
        now = time.time() if now is None else now
        return bool(
            rec
            and not rec.revoked
            and rec.stream_id == stream_id
            and (rec.expires_at is None or rec.expires_at > now)
        )


def gate_stream_activation(
    stream_id: str,
    age_context_minor: bool,
    consent_ref_id: str | None,
    store: ConsentStore,
    now: float | None = None,
) -> dict:
    """Returns the `consent_context` block for telemetry or raises ConsentError (stream must NOT start)."""
    if age_context_minor:
        if not store.is_valid(consent_ref_id, stream_id, now):
            raise ConsentError(
                "minor-flagged stream requires a valid, unrevoked, unexpired consent_ref_id for this stream"
            )
        return {"policy_tag": POLICY_MINOR, "consent_ref_id": consent_ref_id, "age_context_minor": True}
    return {"policy_tag": POLICY_ADULT, "consent_ref_id": consent_ref_id, "age_context_minor": False}
