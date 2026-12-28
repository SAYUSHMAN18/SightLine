"""Dev server: python -m scripts.serve -> prints the admin JWT after startup."""

import os
import ssl
from pathlib import Path
from secrets import token_urlsafe
from typing import Mapping

import uvicorn
from dotenv import load_dotenv

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app
from sightline.perception.openvino_gaze import model_assets_available


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_settings(env: Mapping[str, str] | None = None) -> tuple[Settings, str | None]:
    if env is None:
        load_dotenv(dotenv_path=ENV_FILE, override=False)
    config = os.environ if env is None else env
    mode = config.get("SIGHTLINE_ENV", "development").strip().lower()
    if mode not in {"development", "production"}:
        raise RuntimeError("SIGHTLINE_ENV must be 'development' or 'production'")

    jwt_secret = config.get("SIGHTLINE_JWT_SECRET")
    webhook_secret = config.get("SIGHTLINE_WEBHOOK_SECRET")
    audit_path = config.get("SIGHTLINE_AUDIT")
    admin_token = None

    if mode == "production":
        missing = [
            name
            for name, value in (
                ("SIGHTLINE_JWT_SECRET", jwt_secret),
                ("SIGHTLINE_WEBHOOK_SECRET", webhook_secret),
                ("SIGHTLINE_AUDIT", audit_path),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(f"production requires: {', '.join(missing)}")
        for name, value in (
            ("SIGHTLINE_JWT_SECRET", jwt_secret),
            ("SIGHTLINE_WEBHOOK_SECRET", webhook_secret),
        ):
            if len(value.encode("utf-8")) < 32:
                raise RuntimeError(f"{name} must be at least 32 bytes")
    else:
        jwt_secret = jwt_secret or token_urlsafe(32)
        webhook_secret = webhook_secret or token_urlsafe(32)
        audit_path = audit_path or "./audit.jsonl"
        admin_token = issue(jwt_secret, "admin", ["admin"])

    model_dir = config.get("SIGHTLINE_OPENVINO_MODEL_DIR")
    if mode == "development" and env is None and not model_dir:
        default_dir = Path(__file__).resolve().parents[1] / "models" / "openvino"
        if model_assets_available(default_dir):
            model_dir = str(default_dir)

    settings = Settings(
        jwt_secret=jwt_secret,
        webhook_secret=webhook_secret,
        audit_path=audit_path,
        auth_state_path=config.get("SIGHTLINE_AUTH_STATE") or None,
        shelf_account_state_path=config.get("SIGHTLINE_SHELF_ACCOUNTS_STATE") or None,
        shelf_catalog_state_path=config.get("SIGHTLINE_SHELF_CATALOG_STATE") or None,
        browser_runtime_manifest_path=config.get(
            "SIGHTLINE_BROWSER_RUNTIME_MANIFEST"
        ) or None,
        shelf_database_url=config.get("SHELF_DATABASE_URL", "").strip() or None,
        sarvam_api_key=config.get("SARVAM_API_KEY", "").strip() or None,
        environment=mode,
        openvino_model_dir=model_dir,
        evaluate_iris=mode == "development" and config.get("SIGHTLINE_IRIS", "1") == "1",
        enable_video_batch=config.get("SIGHTLINE_ENABLE_VIDEO_BATCH", "0") == "1",
        scene_eye=config.get("SIGHTLINE_SCENE_EYE", "intel"),
        scene_dir=config.get("SIGHTLINE_SCENE_DIR") or None,
        enable_live=config.get("SIGHTLINE_ENABLE_LIVE", "0") == "1",
        webhook_hosts=tuple(
            host.strip().lower()
            for host in config.get("SIGHTLINE_WEBHOOK_HOSTS", "").split(",")
            if host.strip()
        ),
    )
    return settings, admin_token


def tls_options(env):
    cert=env.get("SIGHTLINE_TLS_CERT")
    key=env.get("SIGHTLINE_TLS_KEY")
    ca=env.get("SIGHTLINE_CLIENT_CA")
    if not (cert or key or ca):
        return {}
    if not cert or not key:
        raise RuntimeError("TLS requires both SIGHTLINE_TLS_CERT and SIGHTLINE_TLS_KEY")

    def tls_context(config,default_factory):
        context=default_factory()
        context.minimum_version=ssl.TLSVersion.TLSv1_3
        return context

    return dict(ssl_certfile=cert,ssl_keyfile=key,ssl_ca_certs=ca,
                ssl_cert_reqs=ssl.CERT_REQUIRED if ca else ssl.CERT_NONE,
                ssl_context_factory=tls_context)


class _TokenReportingServer(uvicorn.Server):
    def __init__(self, config, admin_token):
        super().__init__(config)
        self.admin_token = admin_token

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started and self.admin_token:
            print("ADMIN TOKEN (development only, valid 1h):", self.admin_token, flush=True)


if __name__ == "__main__":
    settings, admin_token = load_settings()
    app = create_app(settings)
    host = os.environ.get("HOST", "127.0.0.1")
    if settings.environment == "development" and host not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError("development server must bind to loopback")
    tls=tls_options(os.environ)
    if (host not in {"127.0.0.1","localhost","::1"} and not tls
            and os.environ.get("SIGHTLINE_BEHIND_TLS_PROXY")!="1"):
        raise RuntimeError("Configure TLS or explicitly declare a private TLS-terminated ingress")
    config = uvicorn.Config(
        app,
        host=host,
        port=int(os.environ.get("PORT", 8000)),
        proxy_headers=False,
        access_log=False,
        ws="websockets-sansio",
        ws_max_size=640 * 480 * 4 + 4,
        ws_max_queue=2,
        ws_per_message_deflate=False,
        limit_concurrency=64,
        **tls,
    )
    _TokenReportingServer(config, admin_token).run()
