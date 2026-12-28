"""Serve the Creative QA operator app and API."""

import os

import uvicorn
from scripts.serve import _TokenReportingServer, load_settings, tls_options
from sightline.creative_qa.api import create_creative_app
from sightline.creative_qa.jobs import connect
from sightline.creative_qa.storage import PrivateMedia


def main():
    settings, token = load_settings()
    dsn = os.getenv("CREATIVE_APP_DSN")
    store = os.getenv("CREATIVE_MEDIA_ROOT")
    if not dsn or not store:
        raise SystemExit("Set CREATIVE_APP_DSN and CREATIVE_MEDIA_ROOT.")
    with connect(dsn) as db:
        if (
            db.execute("SELECT current_user AS role").fetchone()["role"]
            != "creative_qa_app"
        ):
            raise SystemExit("Use the restricted creative_qa_app role.")
        applied = db.execute(
            "SELECT version FROM creative.schema_migrations ORDER BY version"
        ).fetchall()
        if         [row["version"] for row in applied] != ["0001", "0002", "0003", "0004"]:
            raise SystemExit("Apply the matching Creative QA migrations first.")
    host = os.getenv("CREATIVE_HOST", "127.0.0.1")
    port = int(os.getenv("CREATIVE_PORT", "8013"))
    production = settings.environment == "production"
    tls = tls_options(os.environ)
    if host not in {"127.0.0.1", "localhost", "::1"} and (
        not production or not tls and os.getenv("SIGHTLINE_BEHIND_TLS_PROXY") != "1"
    ):
        raise SystemExit(
            "Public listening requires production configuration and a TLS endpoint or private ingress."
        )
    auth_state = os.getenv("CREATIVE_AUTH_STATE")
    if production and not auth_state:
        raise SystemExit("Configure CREATIVE_AUTH_STATE on durable storage.")
    app = create_creative_app(
        dsn,
        PrivateMedia(store),
        secret=settings.jwt_secret,
        auth_state=auth_state,
        production=production,
    )
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        ws="none",
        access_log=False,
        proxy_headers=False,
        limit_concurrency=48,
        **tls,
    )
    _TokenReportingServer(config, token).run()


if __name__ == "__main__":
    main()
