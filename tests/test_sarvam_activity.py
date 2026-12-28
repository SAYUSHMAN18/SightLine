import asyncio
import base64
import json
import sys
import types

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sightline.api import server
from sightline.api.auth import issue
from sightline.api.server import Settings
from sightline.ai.sarvam import SCENE_CELLS, SarvamCallError

SECRET = "test-sarvam-auth-" + "x" * 32
EVENTS = [
    {"kind": "gaze_left", "at_seconds": 3},
    {"kind": "head_moving", "at_seconds": 5},
]
SCENE_REGIONS = [
    {"cell": cell, "description": "A visible object."} for cell in SCENE_CELLS
]
SCENE_RESULT = {"summary": "A room with a person near a table.", "regions": SCENE_REGIONS}


def jpeg_data_url(width=64, height=48):
    success, encoded = cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))
    assert success
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def make_app(tmp_path, *, api_key=None):
    return server.create_app(
        Settings(
            jwt_secret=SECRET,
            webhook_secret="w" * 32,
            audit_path=str(tmp_path / "audit.jsonl"),
            sarvam_api_key=api_key,
        )
    )


def admin_headers():
    token = issue(SECRET, "operator", ["stream:write"])
    return {"Authorization": "Bearer " + token}


def reader_headers():
    token = issue(SECRET, "viewer", ["stream:read"])
    return {"Authorization": "Bearer " + token}


def fake_sdk(monkeypatch):
    package = types.ModuleType("sarvamai")

    class FakeClient:
        def __init__(self, **kwargs):
            self.configuration = kwargs

    package.AsyncSarvamAI = FakeClient
    monkeypatch.setitem(sys.modules, "sarvamai", package)


def test_explanation_requires_configured_key_and_explicit_external_processing(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        capabilities = client.get(
            "/v2/system/capabilities", headers=reader_headers()
        ).json()
        response = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": True, "events": EVENTS},
            headers=admin_headers(),
        )
        missing_consent = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": False, "events": EVENTS},
            headers=admin_headers(),
        )
        unauthenticated = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": True, "events": EVENTS},
        )

    assert capabilities["activity_explanation"]["enabled"] is False
    assert capabilities["scene_explanation"]["enabled"] is False
    assert capabilities["scene_explanation"]["reason"] == "SARVAM_API_KEY is not configured"
    assert response.status_code == 503
    assert response.json()["detail"] == "SARVAM_API_KEY is not configured"
    assert missing_consent.status_code == 422
    assert unauthenticated.status_code == 401


def test_explanation_sends_only_bounded_event_labels_and_allows_immediate_retry(
    tmp_path, monkeypatch
):
    fake_sdk(monkeypatch)
    sent_events = []

    async def fake_summary(client, events):
        sent_events.append(events)
        return "The estimates show a brief leftward gaze and head movement."

    monkeypatch.setattr(server, "summarize_activity", fake_summary)
    with TestClient(make_app(tmp_path, api_key="not-a-real-key")) as client:
        headers = admin_headers()
        response = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": True, "events": EVENTS},
            headers=headers,
        )
        limited = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": True, "events": EVENTS},
            headers=headers,
        )

    assert response.status_code == 200
    assert response.json() == {
        "summary": "The estimates show a brief leftward gaze and head movement.",
        "model": "sarvam-105b-conversations",
        "camera_frames_sent": 0,
    }
    assert sent_events == [EVENTS, EVENTS]
    assert limited.status_code == 200
    audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "activity.sarvam_explain" in audit
    assert "gaze_left" not in audit


def test_sarvam_sdk_request_contains_text_events_only(monkeypatch):
    error_module = types.ModuleType("sarvamai.core.api_error")

    class ApiError(Exception):
        pass

    error_module.ApiError = ApiError
    core_module = types.ModuleType("sarvamai.core")
    core_module.__path__ = []
    package = types.ModuleType("sarvamai")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "sarvamai", package)
    monkeypatch.setitem(sys.modules, "sarvamai.core", core_module)
    monkeypatch.setitem(sys.modules, "sarvamai.core.api_error", error_module)
    request = {}

    class Chat:
        async def completions_v2(self, **kwargs):
            request.update(kwargs)
            message = types.SimpleNamespace(content="A brief estimated leftward gaze.")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    client = types.SimpleNamespace(chat=Chat())
    result = asyncio.run(server.summarize_activity(client, EVENTS))

    assert result == "A brief estimated leftward gaze."
    assert request["model"] == "sarvam-105b-conversations"
    assert "image_url" not in json.dumps(request)
    assert json.loads(request["messages"][1]["content"]) == {"events": EVENTS}
    assert request["request_options"] == {"timeout_in_seconds": 12.0, "max_retries": 0}


def test_scene_explanation_requires_opt_in_and_sends_one_bounded_image(tmp_path, monkeypatch):
    fake_sdk(monkeypatch)
    image_data_url = jpeg_data_url()
    sent_images = []

    async def fake_scene_summary(client, data_url):
        sent_images.append(data_url)
        return SCENE_RESULT

    monkeypatch.setattr(server, "summarize_scene", fake_scene_summary)
    with TestClient(make_app(tmp_path, api_key="not-a-real-key")) as client:
        headers = admin_headers()
        capabilities = client.get(
            "/v2/system/capabilities", headers=reader_headers()
        ).json()
        consent = {"external_processing_confirmed": True, "image_data_url": image_data_url}
        response = client.post("/v2/scene/explain", json=consent, headers=headers)
        retried = client.post("/v2/scene/explain", json=consent, headers=headers)
        missing_consent = client.post(
            "/v2/scene/explain",
            json={"external_processing_confirmed": False, "image_data_url": image_data_url},
            headers=headers,
        )
        invalid_image = client.post(
            "/v2/scene/explain",
            json={"external_processing_confirmed": True, "image_data_url": "data:image/jpeg;base64,YQ=="},
            headers=headers,
        )
        oversized = client.post(
            "/v2/scene/explain",
            json={"external_processing_confirmed": True, "image_data_url": jpeg_data_url(641, 480)},
            headers=headers,
        )
        unauthenticated = client.post("/v2/scene/explain", json=consent)

    assert capabilities["scene_explanation"]["enabled"] is True
    assert capabilities["scene_explanation"]["model"] == "glm5.3-flash"
    assert response.status_code == 200
    assert response.json() == {
        **SCENE_RESULT,
        "model": "glm5.3-flash",
        "camera_frames_sent": 1,
        "sightline_stored_frames": 0,
    }
    assert sent_images == [image_data_url, image_data_url]
    assert retried.status_code == 200
    assert missing_consent.status_code == 422
    assert invalid_image.status_code == 422
    assert oversized.status_code == 413
    assert unauthenticated.status_code == 401
    audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "scene.sarvam_explain" in audit
    assert image_data_url not in audit


def test_scene_explanation_fails_fast_while_another_request_is_running(
    tmp_path, monkeypatch
):
    fake_sdk(monkeypatch)
    app = make_app(tmp_path, api_key="not-a-real-key")
    with TestClient(app) as client:
        app.state.ctx["state"]["sarvam_in_flight"] = True
        response = client.post(
            "/v2/scene/explain",
            json={
                "external_processing_confirmed": True,
                "image_data_url": jpeg_data_url(),
            },
            headers=admin_headers(),
        )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.json()["detail"] == (
        "Sarvam is processing another explanation; retry shortly"
    )


def test_sarvam_capability_reports_missing_sdk_without_exposing_key(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_sarvam_sdk_available", lambda: False)
    with TestClient(make_app(tmp_path, api_key="not-a-real-key")) as client:
        capabilities = client.get(
            "/v2/system/capabilities", headers=reader_headers()
        ).json()

    assert capabilities["scene_explanation"] == {
        "enabled": False,
        "configured": True,
        "reason": "Sarvam SDK is unavailable",
        "provider": None,
        "model": None,
        "requires_explicit_confirmation": True,
        "camera_frames_sent_per_request": 1,
    }


def test_sarvam_client_initialization_failure_is_sanitized_and_closes_transport(
    tmp_path, monkeypatch
):
    package = types.ModuleType("sarvamai")
    transports = []

    class BrokenClient:
        def __init__(self, *, httpx_client, **kwargs):
            transports.append(httpx_client)
            raise TypeError("unsafe key details must not be returned")

    package.AsyncSarvamAI = BrokenClient
    monkeypatch.setitem(sys.modules, "sarvamai", package)
    with TestClient(make_app(tmp_path, api_key="not-a-real-key")) as client:
        response = client.post(
            "/v2/activity/explain",
            json={"external_processing_confirmed": True, "events": EVENTS},
            headers=admin_headers(),
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Sarvam SDK client initialization failed; check SDK compatibility and configuration"
    )
    assert "unsafe key details" not in response.text
    assert "not-a-real-key" not in response.text
    assert len(transports) == 1 and transports[0].is_closed


@pytest.mark.parametrize(
    ("error", "expected_status", "detail"),
    [
        (
            SarvamCallError(401, kind="provider"),
            503,
            "Sarvam authentication failed (HTTP 401)",
        ),
        (
            SarvamCallError(403, kind="provider"),
            503,
            "Sarvam rejected the configured key or model access (HTTP 403)",
        ),
        (
            SarvamCallError(404, kind="provider"),
            502,
            "Sarvam model or API route was not found (HTTP 404)",
        ),
        (
            SarvamCallError(422, kind="provider"),
            502,
            "Sarvam rejected the request (HTTP 422)",
        ),
        (
            SarvamCallError(503, kind="provider"),
            502,
            "Sarvam service returned HTTP 503",
        ),
        (
            SarvamCallError(kind="connection"),
            503,
            "Could not connect to Sarvam",
        ),
        (
            SarvamCallError(),
            502,
            "Sarvam returned an unexpected response",
        ),
    ],
)
def test_scene_explanation_reports_safe_actionable_provider_errors(
    tmp_path, monkeypatch, error, expected_status, detail
):
    fake_sdk(monkeypatch)

    async def fail_scene_summary(client, data_url):
        raise error

    monkeypatch.setattr(server, "summarize_scene", fail_scene_summary)
    with TestClient(make_app(tmp_path, api_key="not-a-real-key")) as client:
        response = client.post(
            "/v2/scene/explain",
            json={
                "external_processing_confirmed": True,
                "image_data_url": jpeg_data_url(),
            },
            headers=admin_headers(),
        )

    assert response.status_code == expected_status
    assert detail in response.json()["detail"]
    assert "not-a-real-key" not in response.text


def test_sarvam_scene_request_uses_inline_image_and_validates_all_regions(monkeypatch):
    error_module = types.ModuleType("sarvamai.core.api_error")

    class ApiError(Exception):
        pass

    error_module.ApiError = ApiError
    core_module = types.ModuleType("sarvamai.core")
    core_module.__path__ = []
    package = types.ModuleType("sarvamai")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "sarvamai", package)
    monkeypatch.setitem(sys.modules, "sarvamai.core", core_module)
    monkeypatch.setitem(sys.modules, "sarvamai.core.api_error", error_module)
    request = {}
    content = json.dumps(SCENE_RESULT)

    class Chat:
        async def completions_v2(self, **kwargs):
            request.update(kwargs)
            message = types.SimpleNamespace(content=content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    client = types.SimpleNamespace(chat=Chat())
    image_data_url = jpeg_data_url()
    result = asyncio.run(server.summarize_scene(client, image_data_url))

    assert result == SCENE_RESULT
    assert request["model"] == "glm5.3-flash"
    assert request["reasoning_effort"] == "low"
    assert request["max_tokens"] <= 400
    prompt = request["messages"][0]["content"].lower()
    assert "at most 12 words" in prompt
    assert "mental state" in prompt
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    user_content = request["messages"][1]["content"]
    assert user_content[1] == {
        "type": "image_url",
        "image_url": {"url": image_data_url},
    }
    assert request["request_options"] == {"timeout_in_seconds": 12.0, "max_retries": 0}

    request.clear()
    invalid_content = json.dumps({"summary": "A view.", "regions": SCENE_REGIONS[:-1]})

    class InvalidChat:
        async def completions_v2(self, **kwargs):
            message = types.SimpleNamespace(content=invalid_content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    with pytest.raises(SarvamCallError):
        asyncio.run(server.summarize_scene(types.SimpleNamespace(chat=InvalidChat()), image_data_url))

    long_result = {
        "summary": "S" * 500,
        "regions": [
            {"cell": cell, "description": "D" * 300} for cell in SCENE_CELLS
        ],
    }

    class LongChat:
        async def completions_v2(self, **kwargs):
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(long_result))
                    )
                ]
            )

    bounded = asyncio.run(server.summarize_scene(types.SimpleNamespace(chat=LongChat()), image_data_url))
    assert len(bounded["summary"]) == 320
    assert all(len(region["description"]) == 160 for region in bounded["regions"])

    class FencedListChat:
        async def completions_v2(self, **kwargs):
            fenced = "```json\n" + json.dumps(SCENE_RESULT) + "\n```"
            message = types.SimpleNamespace(
                content=[{"type": "text", "text": fenced}]
            )
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=message)]
            )

    fenced = asyncio.run(
        server.summarize_scene(
            types.SimpleNamespace(chat=FencedListChat()),
            image_data_url,
        )
    )
    assert fenced == SCENE_RESULT
