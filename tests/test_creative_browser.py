"""Browser upload and review against a real API and CPU worker."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

import pytest
import uvicorn
from creative_fixtures import make_phase2_mp4, make_product_reference
from sightline.api.auth import issue
from sightline.creative_qa.api import create_creative_app
from sightline.creative_qa.storage import PrivateMedia


@pytest.mark.skipif(
    not os.getenv("CREATIVE_TEST_CHROMIUM") or not os.getenv("CREATIVE_TEST_APP_DSN"),
    reason="requires disposable PostgreSQL and Chromium",
)
def test_browser_creative_upload_review(tmp_path, monkeypatch):
    secret = uuid4().hex * 2
    store = PrivateMedia(tmp_path / "private")
    app = create_creative_app(os.environ["CREATIVE_TEST_APP_DSN"], store, secret=secret)
    reference = make_product_reference(tmp_path / "front.png")
    clip = make_phase2_mp4(tmp_path / "phase2.mp4", reference)
    tesseract = shutil.which("tesseract")
    if not tesseract:
        pytest.skip("requires Tesseract CPU OCR")
    whisper = tmp_path / "fake-whisper.py"
    whisper.write_text(
        """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
if "-ng" not in args or args[args.index("-t") + 1] != "2":
    raise SystemExit(3)
audio = Path(args[args.index("-f") + 1])
if not audio.read_bytes().startswith(b"RIFF"):
    raise SystemExit(4)
output = Path(args[args.index("-of") + 1]).with_suffix(".json")
output.write_text(json.dumps({
    "result": {"language": "en"},
    "transcription": [{
        "timestamps": {"from": "00:00:00.500", "to": "00:00:02.000"},
        "text": "Keep your skin hydrated",
    }],
}))
""",
        encoding="utf-8",
    )
    model = tmp_path / "fixture-model.bin"
    model.write_bytes(b"test-only placeholder model")
    monkeypatch.setenv("CREATIVE_WHISPER_CLI", str(whisper))
    monkeypatch.setenv("CREATIVE_WHISPER_MODEL", str(model))
    monkeypatch.setenv("CREATIVE_TESSERACT_PATH", tesseract)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False)
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        worker = subprocess.Popen(
            [sys.executable, "-B", "-m", "scripts.creative_worker"],
            env=dict(
                os.environ,
                CREATIVE_WORKER_DSN=os.environ["CREATIVE_TEST_WORKER_DSN"],
                CREATIVE_MEDIA_ROOT=str(store.root),
            ),
        )
        try:
            for _ in range(120):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            env = dict(
                os.environ,
                CREATIVE_TEST_ORIGIN=f"http://127.0.0.1:{port}",
                CREATIVE_TEST_CLIP=str(clip),
                CREATIVE_TEST_REFERENCE=str(reference),
                CREATIVE_TEST_TOKEN=issue(secret, "browser", ["admin"]),
                CREATIVE_TEST_SLUG="browser-" + uuid4().hex,
            )
            subprocess.run(
                ["node", str(Path(__file__).with_name("creative_browser.cjs"))],
                env=env,
                check=True,
                timeout=85,
            )
        finally:
            worker.terminate()
            worker.wait(10)
            server.should_exit = True
            thread.join(10)
