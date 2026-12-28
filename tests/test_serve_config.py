import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.serve as serve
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


def test_production_rejects_weak_secrets_and_never_prints_admin_token(tmp_path):
    env = {
        "SIGHTLINE_ENV": "production",
        "SIGHTLINE_JWT_SECRET": "short",
        "SIGHTLINE_WEBHOOK_SECRET": "w" * 32,
        "SIGHTLINE_AUDIT": str(tmp_path / "audit.jsonl"),
    }
    with pytest.raises(RuntimeError, match="SIGHTLINE_JWT_SECRET must be at least 32 bytes"):
        load_settings(env)

    env["SIGHTLINE_JWT_SECRET"] = "j" * 32
    env["SIGHTLINE_AUTH_STATE"] = str(tmp_path / "auth-state.sqlite3")
    settings, token = load_settings(env)
    assert settings.environment == "production"
    assert settings.auth_state_path == env["SIGHTLINE_AUTH_STATE"]
    assert token is None

    app = create_app(settings)
    try:
        assert app.docs_url is None
        assert app.redoc_url is None
        assert app.openapi_url is None
    finally:
        app.state.ctx["auth"].close()


def test_sarvam_key_is_loaded_from_environment_without_appearing_in_settings_repr():
    key = "test-only-sarvam-key"

    settings, _ = load_settings(
        {"SIGHTLINE_ENV": "development", "SARVAM_API_KEY": "  " + key + "  "}
    )

    assert settings.sarvam_api_key == key
    assert key not in repr(settings)


def test_dotenv_key_loads_and_process_environment_takes_precedence(tmp_path, monkeypatch):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("SARVAM_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(serve, "ENV_FILE", dotenv_file)
    monkeypatch.setenv("SIGHTLINE_ENV", "development")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    settings, _ = load_settings()
    assert settings.sarvam_api_key == "dotenv-key"

    monkeypatch.setenv("SARVAM_API_KEY", "process-key")
    settings, _ = load_settings()
    assert settings.sarvam_api_key == "process-key"


def test_development_admin_token_is_not_printed_when_port_is_unavailable(tmp_path):
    with socket.socket() as occupied_socket:
        occupied_socket.bind(("127.0.0.1", 0))
        occupied_socket.listen()
        port = occupied_socket.getsockname()[1]
        env = os.environ.copy()
        env.update(
            {
                "HOST": "127.0.0.1",
                "PORT": str(port),
                "SIGHTLINE_ENV": "development",
                "SIGHTLINE_AUDIT": str(tmp_path / "audit.jsonl"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        result = subprocess.run(
            [sys.executable, "-m", "scripts.serve"],
            cwd=Path(__file__).parents[1],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "bind" in output.lower()
    assert "ADMIN TOKEN" not in output
