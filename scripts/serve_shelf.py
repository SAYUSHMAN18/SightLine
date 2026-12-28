"""CPU Shelf server. Exposes the Shelf application and its same-origin assets."""

import os

import uvicorn
from starlette.responses import PlainTextResponse
from scripts.serve import _TokenReportingServer, load_settings, tls_options
from sightline.api.server import create_app


class ShelfApplication:
    assets = {
        "/static/" + name
        for name in (
            "shelf.css",
            "shelf.js",
            "shelf-participant.js",
            "shelf-lab.html",
            "shelf-lab.js",
            "shelf-model.js",
        )
    }

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http":
            if path == "/":
                from starlette.responses import RedirectResponse

                await RedirectResponse("/shelf")(scope, receive, send)
                return
            if not (
                path in ("/shelf", "/shelf/participant", "/healthz", "/readyz")
                or path.startswith("/v2/shelf/")
                or path in self.assets
            ):
                await PlainTextResponse("Unknown Shelf route", 404)(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)


def main():
    settings, token = load_settings()
    if not settings.shelf_database_url:
        raise SystemExit("Set SHELF_DATABASE_URL to the migrated Shelf database.")
    from scripts.check_shelf_database import check_database

    try:
        check_database(settings.shelf_database_url)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        raise SystemExit(
            "Shelf database startup check failed. Check dependencies, migrations, connection and grants."
        ) from None
    settings.enable_live = False
    settings.openvino_model_dir = None
    settings.scene_dir = None
    settings.evaluate_iris = False
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8012"))
    tls = tls_options(os.environ)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        if settings.environment != "production" or (
            not tls and os.environ.get("SIGHTLINE_BEHIND_TLS_PROXY") != "1"
        ):
            raise SystemExit(
                "Public listening requires production settings and TLS or a private TLS ingress."
            )
    print(f"SightLine Shelf listening on {host} port {port}", flush=True)
    config = uvicorn.Config(
        ShelfApplication(create_app(settings)),
        host=host,
        port=port,
        ws="none",
        access_log=False,
        proxy_headers=False,
        limit_concurrency=96,
        **tls,
    )
    _TokenReportingServer(config, token).run()


if __name__ == "__main__":
    main()
