import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from uuid import uuid4

import pytest
import uvicorn
from sightline.api.auth import issue
from sightline.api.server import Settings, create_app
from sightline.shelf.accounts import PostgreSQLShelfAccountStore
from scripts.serve_shelf import ShelfApplication


@pytest.mark.skipif(
    not os.getenv("SHELF_BROWSER_TEST") or not os.getenv("SHELF_TEST_DSN"),
    reason="requires disposable PostgreSQL, Node and Playwright",
)
def test_cpu_browser_study(tmp_path):
    dsn = os.environ["SHELF_TEST_DSN"]
    org = PostgreSQLShelfAccountStore(dsn).create_organization(
        "test-" + uuid4().hex, "Studio", "browser-test", "owner"
    )
    secret = uuid4().hex * 2
    app = create_app(
        Settings(
            jwt_secret=secret,
            webhook_secret=uuid4().hex * 2,
            audit_path=str(tmp_path / "audit.jsonl"),
            shelf_database_url=dsn,
        )
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(ShelfApplication(app), access_log=False, log_level="warning")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            env = dict(
                os.environ,
                SHELF_TEST_ORIGIN=f"http://127.0.0.1:{port}",
                SHELF_TEST_ORG=org.id,
                SHELF_TEST_TOKEN=issue(
                    secret,
                    "owner",
                    ["shelf:read", "shelf:write"],
                    identity_issuer="browser-test",
                ),
            )
            subprocess.run(
                ["node", str(Path(__file__).with_name("shelf_browser.cjs"))],
                env=env,
                check=True,
                timeout=120,
            )
        finally:
            server.should_exit = True
            thread.join(10)
