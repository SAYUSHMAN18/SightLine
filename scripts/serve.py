"""Dev server: python -m scripts.serve  -> prints admin JWT; open http://localhost:8000/ (paste token)."""
import os
from pathlib import Path
from secrets import token_urlsafe
from typing import Mapping

import uvicorn

from sightline.api.server import create_app, Settings
from sightline.api.auth import issue
from sightline.perception.openvino_gaze import model_assets_available


def load_settings(env: Mapping[str, str] | None = None) -> tuple[Settings, str | None]:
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
            name for name, value in (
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
    if env is None and not model_dir:
        default_dir = Path(__file__).resolve().parents[1] / "models" / "openvino"
        if model_assets_available(default_dir):
            model_dir = str(default_dir)

    settings = Settings(
        jwt_secret=jwt_secret,
        webhook_secret=webhook_secret,
        audit_path=audit_path,
        environment=mode,
        openvino_model_dir=model_dir,
    )
    return settings, admin_token


if __name__ == "__main__":
    settings, admin_token = load_settings()
    if admin_token:
        print("ADMIN TOKEN (development only, valid 1h):", admin_token)
    app = create_app(settings)
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
