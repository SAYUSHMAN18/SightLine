"""Minimal HS256 JWT + RBAC (FR-19, R-10). Use a vetted JWT library + mTLS/SSO in production (Enterprise tier);
this keeps the reference server dependency-free and fully testable."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import time

SCOPES = {"stream:read", "stream:write", "admin"}


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    decoded = base64.b64decode(s + "=" * (-len(s) % 4), altchars=b"-_", validate=True)
    if _b64(decoded) != s:
        raise AuthError("invalid token encoding")
    return decoded


def issue(
    secret: str,
    sub: str,
    scopes: list[str],
    ttl_s: int = 3600,
    jti: str | None = None,
    now: float | None = None,
) -> str:
    now = int(time.time() if now is None else now)
    head, body = (
        {"alg": "HS256", "typ": "JWT"},
        {"sub": sub, "scopes": scopes, "iat": now, "exp": now + ttl_s, "jti": jti or sub},
    )
    signing = f"{_b64(json.dumps(head).encode())}.{_b64(json.dumps(body).encode())}"
    return signing + "." + _b64(hmac.new(secret.encode(), signing.encode(), hashlib.sha256).digest())


class AuthError(Exception):
    pass


class Authenticator:
    def __init__(self, secret: str):
        self.secret = secret
        self.revoked: set[str] = set()  # instant revoke (B-14)

    def verify(self, token: str, need: str | None = None, now: float | None = None) -> dict:
        if not token or len(token) > 4096:
            raise AuthError("malformed token")
        try:
            h, b, sig = token.split(".")
            if json.loads(_unb64(h)).get("alg") != "HS256":
                raise AuthError("alg")
            exp_sig = hmac.new(self.secret.encode(), f"{h}.{b}".encode(), hashlib.sha256).digest()
            if not hmac.compare_digest(exp_sig, _unb64(sig)):
                raise AuthError("signature")
            claims = json.loads(_unb64(b))
        except AuthError:
            raise
        except Exception as e:  # noqa: BLE001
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
        if claims.get("jti") in self.revoked:
            raise AuthError("revoked")
        sc = set(claims.get("scopes", []))
        if need and need not in sc and "admin" not in sc:
            raise AuthError(f"missing scope {need}")
        return claims
