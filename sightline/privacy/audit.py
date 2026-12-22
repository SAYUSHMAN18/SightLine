"""365-day SHA-256 hash-chained audit log with offline verifier (FR-21, Sec 14.2, App B-05).

hash_n = SHA256(hash_{n-1} || timestamp || actor || action || payload_digest)    (PRD Sec 14.2)

Detects: modified, reordered and mid-chain deleted entries (chain + contiguous seq).
Tail truncation (deleting the newest entries) cannot be detected by a chain alone; pass the externally
anchored `expected_head`/`expected_count` (HMAC-signed checkpoint, shipped off-box) to verifier to catch it.
The log stores config/consent/access events only - never frames, crops or embeddings."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

GENESIS = "0" * 64
RETENTION_S = 365 * 86400


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entry_hash(prev: str, ts: float, actor: str, action: str, payload_digest: str) -> str:
    return hashlib.sha256(
        "|".join([prev, repr(float(ts)), actor, action, payload_digest]).encode()
    ).hexdigest()


@dataclass
class VerifyResult:
    ok: bool
    entries: int
    error: str | None = None
    broken_at_seq: int | None = None
    head: str | None = None


class AuditLog:
    def __init__(self, path: str | os.PathLike, clock=time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._head = 0, GENESIS
        self._size = self.path.stat().st_size if self.path.exists() else 0
        if self._size:
            result = verify_chain(self.path)
            if not result.ok:
                raise ValueError(f"invalid audit chain at entry {result.broken_at_seq}")
            for rec in self._read():
                self._seq, self._head = rec["seq"], rec["hash"]

    def verify(self, head=None, count=None):
        with self._lock:
            return verify_chain(self.path, head, count)

    def ready(self):
        with self._lock:
            try:
                if self._size and not self.path.exists():
                    return False
                with self.path.open("ab") as file:
                    return file.tell() == self._size
            except OSError:
                return False

    def export(self):
        with self._lock:
            return self.path.read_text(encoding="utf-8") if self.path.exists() else ""

    def _read(self):
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    @property
    def head(self) -> str:
        return self._head

    def append(self, actor: str, action: str, payload: dict | None = None) -> dict:
        payload = payload or {}
        with self._lock:
            if not self.ready():
                raise OSError("audit file unavailable or externally changed")
            ts = self._clock()
            pd = _digest(payload)
            rec = {
                "seq": self._seq + 1,
                "ts": ts,
                "actor": actor,
                "action": action,
                "payload_digest": pd,
                "prev": self._head,
                "hash": entry_hash(self._head, ts, actor, action, pd),
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
                self._size = f.tell()
            self._seq, self._head = rec["seq"], rec["hash"]
            return rec

    def checkpoint(self, key: bytes) -> dict:
        """HMAC-signed (count, head) to store off-box so tail truncation is detectable."""
        with self._lock:
            msg = f"{self._seq}:{self._head}".encode()
            return {
                "count": self._seq,
                "head": self._head,
                "sig": hmac.new(key, msg, hashlib.sha256).hexdigest(),
            }

    def prune(self, now: float | None = None) -> int:
        """Drop entries older than 365 days; the first kept entry's `prev` becomes the new anchor so the
        remaining chain still verifies. Returns number pruned."""
        now = self._clock() if now is None else now
        with self._lock:
            if not self._size:
                return 0
            if not self.verify(self._head, self._seq).ok:
                raise ValueError("refusing to prune damaged audit log")
            recs = list(self._read())
            keep = [r for r in recs if now - r["ts"] <= RETENTION_S]
            pruned = len(recs) - len(keep)
            if pruned:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, prefix=".audit-", delete=False
                ) as f:
                    tmp = Path(f.name)
                    for r in keep:
                        f.write(json.dumps(r, sort_keys=True) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
                self._size = self.path.stat().st_size
                if not keep:
                    self._seq, self._head = 0, GENESIS
            return pruned


def verify_chain(
    path: str | os.PathLike, expected_head: str | None = None, expected_count: int | None = None
) -> VerifyResult:
    p = Path(path)
    if not p.exists():
        ok = expected_head in (None, GENESIS) and expected_count in (None, 0)
        return VerifyResult(ok, 0, None if ok else "missing anchored log", head=GENESIS)
    prev, seq, n = None, None, 0
    with open(p, "rb") as f:
        for line in f:
            try:
                r = json.loads(line.decode("utf-8"))
                if (
                    not line.endswith(b"\n")
                    or not isinstance(r, dict)
                    or set(r) != {"seq", "actor", "action", "ts", "hash", "prev", "payload_digest"}
                ):
                    raise ValueError
                if (
                    type(r["seq"]) != int
                    or r["seq"] < 1
                    or type(r["ts"]) not in (int, float)
                    or not math.isfinite(r["ts"])
                ):
                    raise ValueError
                if not all(isinstance(r[k], str) for k in ("actor", "action")):
                    raise ValueError
                if not all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("prev", "hash", "payload_digest")):
                    raise ValueError
                if (r["seq"] == 1) != (r["prev"] == GENESIS):
                    raise ValueError
            except (TypeError, ValueError, OverflowError, RecursionError):
                return VerifyResult(False, n, "malformed entry", (seq or 0) + 1)
            if prev is None:
                prev, seq = r["prev"], r["seq"] - 1  # pruned logs start at an anchor
            if r["seq"] != seq + 1:
                return VerifyResult(
                    False, n, f"sequence gap/reorder (expected {seq + 1}, got {r['seq']})", r["seq"]
                )
            if r["prev"] != prev:
                return VerifyResult(False, n, "prev-hash mismatch (deleted/reordered)", r["seq"])
            if entry_hash(r["prev"], r["ts"], r["actor"], r["action"], r["payload_digest"]) != r["hash"]:
                return VerifyResult(False, n, "hash mismatch (modified)", r["seq"])
            prev, seq, n = r["hash"], r["seq"], n + 1
    head = prev if prev is not None else GENESIS
    if expected_head is not None and head != expected_head:
        return VerifyResult(
            False, n, "head differs from anchored checkpoint (tail truncated or appended)", seq, head
        )
    if expected_count is not None and (seq or 0) != expected_count:
        return VerifyResult(False, n, "entry count differs from anchored checkpoint", seq, head)
    return VerifyResult(True, n, head=head)


def main(
    argv=None,
) -> int:  # offline verifier CLI: python -m sightline.privacy.audit LOG [--head H] [--count N]
    import argparse

    ap = argparse.ArgumentParser(description="Verify a SightLine hash-chained audit log")
    ap.add_argument("log")
    ap.add_argument("--head")
    ap.add_argument("--count", type=int)
    a = ap.parse_args(argv)
    r = verify_chain(a.log, a.head, a.count)
    print(json.dumps(r.__dict__, indent=2))
    return 0 if r.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
