import pytest

from scripts.serve import load_settings
from sightline.api.server import create_app


def test_app_requires_explicit_configuration():
    with pytest.raises(ValueError, match="explicit Settings are required"):
        create_app()


def test_development_settings_generate_ephemeral_secrets_and_token():
    settings, token = load_settings({"SIGHTLINE_ENV": "development"})

    assert len(settings.jwt_secret.encode("utf-8")) >= 32
    assert len(settings.webhook_secret.encode("utf-8")) >= 32
    assert token


def test_production_requires_secrets_and_durable_audit_path():
    with pytest.raises(RuntimeError, match="production requires"):
        load_settings({"SIGHTLINE_ENV": "production"})

    env = {
        "SIGHTLINE_ENV": "production",
        "SIGHTLINE_JWT_SECRET": "j" * 32,
        "SIGHTLINE_WEBHOOK_SECRET": "w" * 32,
    }
    with pytest.raises(RuntimeError, match="SIGHTLINE_AUDIT"):
        load_settings(env)


def test_production_rejects_weak_secrets_and_never_prints_admin_token():
    env = {
        "SIGHTLINE_ENV": "production",
        "SIGHTLINE_JWT_SECRET": "short",
        "SIGHTLINE_WEBHOOK_SECRET": "w" * 32,
        "SIGHTLINE_AUDIT": "/var/lib/sightline/audit.jsonl",
    }
    with pytest.raises(RuntimeError, match="SIGHTLINE_JWT_SECRET must be at least 32 bytes"):
        load_settings(env)

    env["SIGHTLINE_JWT_SECRET"] = "j" * 32
    settings, token = load_settings(env)
    assert settings.environment == "production"
    assert token is None

    app = create_app(settings)
    assert app.docs_url is None
    assert app.redoc_url is None
    assert app.openapi_url is None
