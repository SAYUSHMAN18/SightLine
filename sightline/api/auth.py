"""HS256 JWT + RBAC (FR-19, R-10); production enterprise identity still requires SSO or mTLS."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from secrets import token_urlsafe

import jwt

SCOPES = {
    "stream:read",
    "stream:write",
    "shelf:read",
    "shelf:write",
    "admin",
}


def issue(
    secret: str,
    sub: str,
    scopes: list[str],
    ttl_s: int = 3600,
    jti: str | None = None,
    now: float | None = None,
    identity_issuer: str = "sightline-dev",
) -> str:
    now = int(time.time() if now is None else now)
    head, body = (
        {"alg": "HS256", "typ": "JWT"},
        {
            "sub": sub,
            "scopes": scopes,
            "iat": now,
            "exp": now + ttl_s,
            "jti": jti or token_urlsafe(24),
            "identity_issuer": identity_issuer,
        },
    )
    return jwt.encode(body, secret, algorithm="HS256", headers=head)


class AuthError(Exception):
    pass


class AuthUnavailable(AuthError):
    pass


class SQLiteRevocationStore:
    """Durable single-host token revocations; stores only hashes of token IDs."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = None
        try:
            self._connection = sqlite3.connect(
                self.path, timeout=2, isolation_level=None, check_same_thread=False
            )
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA busy_timeout=2000")
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS token_revocations "
                "(jti_hash TEXT PRIMARY KEY, expires_at REAL NOT NULL) WITHOUT ROWID"
            )
            if os.name != "nt":
                os.chmod(self.path, 0o600)
        except sqlite3.Error as exc:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            raise AuthUnavailable("revocation state unavailable") from exc

    @staticmethod
    def _hash_jti(jti: str) -> str:
        return hashlib.sha256(jti.encode("utf-8")).hexdigest()

    def is_revoked(self, jti: str, now: float) -> bool:
        with self._lock:
            if self._connection is None:
                raise AuthUnavailable("revocation state unavailable")
            try:
                row = self._connection.execute(
                    "SELECT 1 FROM token_revocations WHERE jti_hash = ? AND expires_at > ?",
                    (self._hash_jti(jti), now),
                ).fetchone()
                return row is not None
            except sqlite3.Error as exc:
                raise AuthUnavailable("revocation state unavailable") from exc

    def revoke(self, jti: str, expires_at: float, now: float) -> None:
        with self._lock:
            if self._connection is None:
                raise AuthUnavailable("revocation state unavailable")
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._connection.execute("DELETE FROM token_revocations WHERE expires_at <= ?", (now,))
                self._connection.execute(
                    "INSERT OR REPLACE INTO token_revocations (jti_hash, expires_at) VALUES (?, ?)",
                    (self._hash_jti(jti), expires_at),
                )
                self._connection.commit()
            except sqlite3.Error as exc:
                try:
                    self._connection.rollback()
                except sqlite3.Error:
                    pass
                raise AuthUnavailable("revocation state unavailable") from exc

    def ready(self) -> bool:
        with self._lock:
            if self._connection is None:
                return False
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._connection.execute("SELECT 1 FROM token_revocations LIMIT 1").fetchone()
                self._connection.rollback()
                return self.path.is_file()
            except sqlite3.Error:
                try:
                    self._connection.rollback()
                except sqlite3.Error:
                    pass
                return False

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


class Authenticator:
    def __init__(self, secret: str, revocation_store: SQLiteRevocationStore | None = None):
        self.secret = secret
        self.revoked: set[str] = set()
        self.revocation_store = revocation_store

    def is_revoked(self, jti: str, now: float | None = None) -> bool:
        if jti in self.revoked:
            return True
        if self.revocation_store is None:
            return False
        return self.revocation_store.is_revoked(jti, time.time() if now is None else now)

    def revoke(self, token: str, now: float | None = None) -> dict:
        claims = self.verify(token, now=now)
        at = time.time() if now is None else now
        if self.revocation_store is None:
            self.revoked.add(claims["jti"])
        else:
            self.revocation_store.revoke(claims["jti"], claims["exp"], at)
        return claims

    def ready(self) -> bool:
        return self.revocation_store is None or self.revocation_store.ready()

    def close(self) -> None:
        if self.revocation_store is not None:
            self.revocation_store.close()

    def verify(self, token: str, need: str | None = None, now: float | None = None) -> dict:
        if not isinstance(token, str) or not token or len(token) > 4096:
            raise AuthError("malformed token")
        try:
            claims = jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                options={
                    "require": ["sub", "scopes", "iat", "exp", "jti"],
                    "verify_aud": False,
                    "verify_exp": False,
                    "verify_iat": False,
                    "verify_nbf": False,
                },
            )
        except (jwt.PyJWTError, TypeError, ValueError) as e:
            raise AuthError("malformed token") from e
        if (
            not isinstance(claims, dict)
            or not all(isinstance(claims.get(k), str) and 0 < len(claims[k]) <= 256 for k in ("sub", "jti"))
            or not isinstance(claims.get("scopes"), list)
            or not all(isinstance(scope, str) for scope in claims["scopes"])
        ):
            raise AuthError("invalid claims")
        at = time.time() if now is None else now
        for key in ("exp", "iat", "nbf"):
            if key == "nbf" and key not in claims:
                continue
            value = claims.get(key)
            if type(value) not in (float, int) or not 0 <= value < 1e12 or not math.isfinite(value):
                raise AuthError("invalid timestamp")
        if claims.get("nbf", 0) > at or claims["iat"] > at + 30:
            raise AuthError("not active")
        if claims["exp"] <= at:
            raise AuthError("expired")
        if self.is_revoked(claims["jti"], at):
            raise AuthError("revoked")
        sc = set(claims.get("scopes", []))
        if need and need not in sc and "admin" not in sc:
            raise AuthError(f"missing scope {need}")
        return claims
