import base64
import hashlib
import hmac
import json
import sqlite3
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from sightline.api.auth import (
    AuthError,
    AuthUnavailable,
    Authenticator,
    SQLiteRevocationStore,
    issue,
)
from sightline.api.server import Settings, create_app

SECRET = "j" * 32
WEBHOOK_SECRET = "w" * 32


def _legacy_token(secret, claims):
    encode = lambda value: base64.urlsafe_b64encode(
        json.dumps(value, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()
    signing = f"{encode({'alg': 'HS256', 'typ': 'JWT'})}.{encode(claims)}"
    signature = hmac.new(secret.encode(), signing.encode(), hashlib.sha256).digest()
    return f"{signing}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"


def test_pyjwt_rejects_algorithm_confusion_and_accepts_existing_tokens():
    now = int(time.time())
    claims = {
        "sub": "operator",
        "scopes": ["stream:read"],
        "iat": now,
        "exp": now + 60,
        "jti": "legacy-token",
    }
    auth = Authenticator(SECRET)

    assert auth.verify(_legacy_token(SECRET, claims))["sub"] == "operator"
    with pytest.raises(AuthError):
        auth.verify(jwt.encode(claims, SECRET + "x" * 16, algorithm="HS384"))
    with pytest.raises(AuthError):
        auth.verify(jwt.encode(claims, key="", algorithm="none"))


def test_sqlite_revocation_persists_and_expires(tmp_path):
    path = tmp_path / "auth-state.sqlite3"
    token = issue(SECRET, "operator", ["stream:read"], ttl_s=300, jti="revocation-test", now=1000)
    auth = Authenticator(SECRET, SQLiteRevocationStore(path))

    claims = auth.revoke(token, now=1001)
    auth.close()

    reopened = SQLiteRevocationStore(path)
    assert reopened.is_revoked(claims["jti"], now=1200)
    assert not reopened.is_revoked(claims["jti"], now=1300)
    with sqlite3.connect(path) as db:
        stored_hash = db.execute("SELECT jti_hash FROM token_revocations").fetchone()[0]
    assert stored_hash == hashlib.sha256(b"revocation-test").hexdigest()

    restarted_auth = Authenticator(SECRET, reopened)
    with pytest.raises(AuthError, match="revoked"):
        restarted_auth.verify(token, now=1200)
    with pytest.raises(AuthError, match="expired"):
        restarted_auth.verify(token, now=1300)
    restarted_auth.close()


def test_revoking_one_token_does_not_revoke_other_tokens_for_same_subject(tmp_path):
    auth = Authenticator(SECRET, SQLiteRevocationStore(tmp_path / "auth-state.sqlite3"))
    first = issue(SECRET, "operator", ["stream:read"])
    second = issue(SECRET, "operator", ["stream:read"])

    assert auth.verify(first)["jti"] != auth.verify(second)["jti"]
    auth.revoke(first)
    with pytest.raises(AuthError, match="revoked"):
        auth.verify(first)
    assert auth.verify(second)["sub"] == "operator"
    auth.close()


def test_revocation_api_persists_across_restart_and_audits_only_digest(tmp_path):
    settings = Settings(
        jwt_secret=SECRET,
        webhook_secret=WEBHOOK_SECRET,
        audit_path=str(tmp_path / "audit.jsonl"),
        environment="production",
    )
    admin = issue(SECRET, "admin", ["admin"], jti="admin-session")
    viewer = issue(SECRET, "viewer", ["stream:read"], jti="viewer-session")
    admin_headers = {"Authorization": f"Bearer {admin}"}
    viewer_headers = {"Authorization": f"Bearer {viewer}"}
    target = issue(SECRET, "operator", ["stream:read"], jti="target-session")
    target_headers = {"Authorization": f"Bearer {target}"}

    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        assert client.post(
            "/v2/auth/revoke", json={"token": target}, headers=viewer_headers
        ).status_code == 403
        response = client.post(
            "/v2/auth/revoke", json={"token": target}, headers=admin_headers
        )
        assert response.status_code == 200
        assert response.json() == {"revoked": True}
        assert client.get("/v2/system/health", headers=target_headers).status_code == 401

    audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert target not in audit
    assert "target-session" not in audit
    assert "auth.token_revoke" in audit

    restarted = create_app(settings)
    with TestClient(restarted) as client:
        assert client.get("/readyz").status_code == 200
        assert client.get("/v2/system/health", headers=target_headers).status_code == 401


def test_revocation_store_failure_fails_closed(tmp_path):
    store = SQLiteRevocationStore(tmp_path / "auth-state.sqlite3")
    auth = Authenticator(SECRET, store)
    token = issue(SECRET, "viewer", ["stream:read"], jti="state-failure")
    store.close()

    assert not auth.ready()
    with pytest.raises(AuthUnavailable):
        auth.verify(token)


def test_api_returns_unavailable_when_revocation_state_is_closed(tmp_path):
    app = create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            environment="production",
        )
    )
    admin = issue(SECRET, "admin", ["admin"])
    with TestClient(app) as client:
        app.state.ctx["auth"].close()
        headers = {"Authorization": f"Bearer {admin}"}
        assert client.get("/readyz").status_code == 503
        assert client.get("/v2/system/health", headers=headers).status_code == 503
