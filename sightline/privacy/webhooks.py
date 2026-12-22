"""HMAC-SHA256 signed webhooks with replay protection, rotating secrets and retry backoff (FR-20, App B-07)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Callable, Sequence

from .. import constants as C


def sign(raw_body: bytes, secret: str, ts: int | None = None) -> str:
    ts = int(time.time()) if ts is None else int(ts)
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + raw_body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify(
    raw_body: bytes,
    sig_header: str,
    secrets: str | Sequence[str],
    max_skew_s: int = C.WEBHOOK_REPLAY_WINDOW_S,
    now: float | None = None,
) -> bool:
    """PRD Listing 12.2, extended to accept several active secrets (rotation overlap) and multiple v1= entries."""
    secrets = [secrets] if isinstance(secrets, str) else list(secrets)
    pairs = [item.split("=", 1) for item in sig_header.split(",") if "=" in item]
    ts_str = next((v for k, v in pairs if k == "t"), "")
    sigs = [v for k, v in pairs if k == "v1"]
    if not ts_str.isascii() or not ts_str.isdigit() or len(ts_str) > 12 or not sigs:
        return False
    if any(not value.isascii() or len(value) != 64 for value in sigs):
        return False
    if abs((time.time() if now is None else now) - int(ts_str)) > max_skew_s:
        return False
    payload = f"{ts_str}.".encode() + raw_body
    ok = False
    for s in secrets:  # no early exit: constant-ish time over all candidates
        exp = hmac.new(s.encode(), payload, hashlib.sha256).hexdigest()
        for got in sigs:
            ok |= hmac.compare_digest(exp, got)
    return ok


class SecretRing:
    """Rotating signing secrets: sign with `current`, receivers accept `current` + `previous` during overlap."""

    def __init__(self, current: str):
        self.current, self.previous = current, None

    def rotate(self, new_secret: str) -> None:
        self.previous, self.current = self.current, new_secret

    def retire_previous(self) -> None:
        self.previous = None

    def active(self) -> list[str]:
        return [s for s in (self.current, self.previous) if s]


def deliver(
    url: str,
    event: dict,
    secret: str,
    post: Callable[[str, bytes, dict], int],
    retries: int = 5,
    base_delay_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """POST with exponential backoff. `post(url, body, headers) -> http status`. Retries on 5xx/429/exceptions only."""
    body = json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
    last = None
    for attempt in range(retries + 1):
        hdr = {
            "Content-Type": "application/json",
            "X-SightLine-Signature": sign(body, secret),
        }  # re-sign: fresh timestamp
        try:
            last = post(url, body, hdr)
            if 200 <= last < 300:
                return {"delivered": True, "attempts": attempt + 1, "status": last}
            if 400 <= last < 500 and last != 429:
                return {"delivered": False, "attempts": attempt + 1, "status": last}
        except Exception as e:  # noqa: BLE001 - network errors are retryable
            last = repr(e)
        if attempt < retries:
            sleep(base_delay_s * (2**attempt))
    return {"delivered": False, "attempts": retries + 1, "status": last}
