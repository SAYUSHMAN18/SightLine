from fastapi.testclient import TestClient

from sightline.api.auth import issue
from sightline.api.server import Settings, create_app


SECRET = "test-shelf-renderer-" + "x" * 32
WEBHOOK_SECRET = "w" * 32


def make_app(tmp_path):
    return create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret=WEBHOOK_SECRET,
            audit_path=str(tmp_path / "audit.jsonl"),
            environment="development",
        )
    )


def test_virtual_shelf_static_pages_are_available(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        studio = client.get("/shelf")
        participant = client.get("/shelf/participant")
        studio_css = client.get("/static/shelf.css")
        studio_js = client.get("/static/shelf.js")

    assert studio.status_code == 200
    assert participant.status_code == 200
    assert studio_css.status_code == 200
    assert studio_js.status_code == 200

    studio_html = studio.text
    assert studio_html.count('class="packs"') == 1
    assert "Package 0" not in studio_html
    assert "Create a findability study" in studio_html
    assert "Create private invitation" in studio_html

    participant_html = participant.text
    assert "I am 18 or older and consent" in participant_html
    assert "Withdraw from study" in participant_html


def test_studio_assets_do_not_require_camera_or_microphone(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        studio_js = client.get("/static/shelf.js").text
        participant_js = client.get("/static/shelf-participant.js").text

    assert "getUserMedia" not in studio_js
    assert "getUserMedia" not in participant_js
    assert "audio" not in participant_js.lower()
    assert "/v2/shelf/participate/" in participant_js
