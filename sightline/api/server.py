"""SightLine reference API server (PRD Sec 12): WS telemetry + REST control/privacy/batch/webhook endpoints.
Run behind TLS 1.3 (uvicorn --ssl-*, or an ingress); mTLS is an Enterprise-tier ingress concern."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import importlib.util
import json
import logging
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import token_urlsafe
from typing import Annotated, Literal
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .. import constants as C
from ..ai.sarvam import SarvamCallError, summarize_activity, summarize_scene
from ..core.calibration import calibrate_intrinsics
from ..core.degradation import DegradationGovernor
from ..perception.gaze_calibration import fit_gaze_calibration
from ..perception.openvino_gaze import (
    OpenVINOGazeEstimator,
    model_assets_available,
)
from ..perception.scene_models import COMPONENTS
from ..perception.video import MAX_BYTES, sample_clip
from ..perception.webcam import LocalWebcam, WebcamFaceDetector, WebcamUnavailable
from ..pipeline.engine import SightLinePipeline
from ..pipeline.scenarios import AttentionScene
from ..privacy import webhooks as wh
from ..privacy.audit import AuditLog
from ..privacy.consent import ConsentError, ConsentStore, gate_stream_activation
from ..shelf.accounts import (
    LazySQLiteShelfAccountStore,
    PostgreSQLShelfAccountStore,
    ShelfAccountStoreError,
    UnavailableShelfAccountStore,
)
from ..shelf.catalog import (
    LazySQLiteShelfCatalogStore,
    ShelfCatalogConflict,
    ShelfCatalogError,
    ShelfCatalogNotFound,
    UnavailableShelfCatalogStore,
)
from ..shelf.catalog_postgres import PostgreSQLShelfCatalogStore
from ..shelf.browser_runtime import BrowserRuntimeError, validate_browser_runtime
from ..shelf.measurements import GazeQualityPolicy
from .auth import Authenticator, AuthError, AuthUnavailable, SQLiteRevocationStore
from .live import credentials, install_live

DASH = Path(__file__).resolve().parent.parent / "dashboard"
log = logging.getLogger(__name__)


StreamID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Dimension = Annotated[int, Field(gt=0, le=8192)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class BatchSpec(Payload):
    source: Literal["synthetic"]
    targets: int = Field(default=3, ge=1, le=8, strict=True)
    seed: int = Field(default=0, ge=0, le=2**32 - 1, strict=True)


class StreamCreate(Payload):
    stream_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    age_context_minor: bool = False
    consent_ref_id: str | None = Field(default=None, pattern="^cns_[a-f0-9]{8}$")
    source: Literal["synthetic"] = "synthetic"


class CalibrationIn(Payload):
    stream_id: StreamID
    image_size: tuple[Dimension, Dimension]
    obj_points: list[list[tuple[float, float, float]]] | None = None
    img_points: list[list[tuple[float, float]]] | None = None
    K: list[list[float]] | None = None
    D: list[float] | None = None
    reproj_error_px: float | None = Field(default=None, ge=0)  # precomputed (e.g. by the on-device wizard)


class ConsentIn(Payload):
    ref_id: str
    stream_id: StreamID
    expires_at: float | None = None


class WebhookIn(Payload):
    url: str = Field(max_length=1024)


class TokenRevocationIn(Payload):
    token: str = Field(min_length=1, max_length=4096)


class ShelfOrganizationCreateIn(Payload):
    slug: str = Field(min_length=3, max_length=63, pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str = Field(min_length=1, max_length=200)


class ShelfOrganizationMemberIn(Payload):
    identity_issuer: str = Field(min_length=1, max_length=512)
    identity_subject: str = Field(min_length=1, max_length=512)
    role: Literal["owner", "admin", "researcher", "viewer"]
    display_name: str | None = Field(default=None, max_length=200)


class ShelfStudyCreateIn(Payload):
    name: str = Field(min_length=1, max_length=200)
    quality_policy: dict = Field()


class ShelfStudyUpdateIn(Payload):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    status: Literal["draft", "active", "paused", "completed", "archived"] | None = None
    quality_policy: dict | None = None


class ShelfProductCreateIn(Payload):
    name: str = Field(min_length=1, max_length=200)
    brand: str | None = Field(default=None, max_length=200)
    metadata: dict = Field(default_factory=dict)
    image_object_key: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,1023}$",
    )
    image_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    @model_validator(mode="after")
    def reject_public_image_url(self) -> ShelfProductCreateIn:
        if self.image_object_key and self.image_object_key.lower().startswith(
            ("http://", "https://")
        ):
            raise ValueError("image_object_key must be a private object key, not a URL")
        return self


class ShelfStudyProductIn(Payload):
    product_id: str = Field(min_length=1, max_length=64)
    position: int = Field(ge=1, le=4, strict=True)


class GazeCalibrationPoint(Payload):
    yaw_deg: float
    pitch_deg: float
    target_x: float = Field(ge=0.0, le=1.0)
    target_y: float = Field(ge=0.0, le=1.0)


class GazeCalibrationIn(Payload):
    points: list[GazeCalibrationPoint] = Field(max_length=100)
    model_type: Literal["linear", "quadratic"] = "quadratic"


class ActivityEvent(Payload):
    kind: Literal["eyes_closed", "blink", "gaze_left", "gaze_right", "head_moving"]
    at_seconds: int = Field(ge=0, le=60, strict=True)


class ActivityExplainIn(Payload):
    external_processing_confirmed: Literal[True]
    events: list[ActivityEvent] = Field(min_length=1, max_length=20)


class SceneExplainIn(Payload):
    external_processing_confirmed: Literal[True]
    image_data_url: str = Field(
        min_length=64,
        max_length=700_000,
        pattern=r"^data:image/jpeg;base64,[A-Za-z0-9+/]+={0,2}$",
    )


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    if not data.startswith(b"\xff\xd8"):
        return None
    frame_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    index = 2
    while index + 4 <= len(data):
        if data[index] != 0xFF:
            return None
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            return None
        marker = data[index]
        index += 1
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(data):
            return None
        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2 or index + segment_length > len(data):
            return None
        if marker in frame_markers:
            if segment_length < 7:
                return None
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return width, height
        if marker == 0xDA:
            return None
        index += segment_length
    return None


def _decode_scene_image(data_url: str) -> tuple[bytes, int, int]:
    try:
        image_bytes = base64.b64decode(data_url.partition(",")[2], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, "Invalid JPEG image encoding") from exc
    if not image_bytes or len(image_bytes) > 512_000:
        raise HTTPException(413, "Scene image must be at most 512 KB")
    dimensions = _jpeg_dimensions(image_bytes)
    if dimensions is None:
        raise HTTPException(422, "Scene image is not a valid JPEG")
    width, height = dimensions
    if not (32 <= width <= 640 and 32 <= height <= 480):
        raise HTTPException(413, "Scene image must be between 32x32 and 640x480")
    try:
        decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(422, "Scene image could not be decoded") from exc
    if decoded is None or decoded.shape[1] != width or decoded.shape[0] != height:
        raise HTTPException(422, "Scene image could not be decoded")
    return image_bytes, width, height


def _sarvam_sdk_available() -> bool:
    if sys.modules.get("sarvamai") is not None:
        return True
    try:
        return importlib.util.find_spec("sarvamai") is not None
    except (ImportError, ValueError):
        return False


class TierSim(Payload):
    gpu_util_pct: float = 0.0
    temp_c: float = 0.0
    latency_ms: float = 0.0


class Hub:
    """Fan-out with per-subscriber bounded queues; slow clients drop oldest frames (backpressure, FR-19)."""

    def __init__(self, maxsize: int = 8):
        self.subs: dict[str, set[asyncio.Queue]] = {}
        self.maxsize = maxsize
        self.dropped = 0

    def subscribe(self, stream_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(self.maxsize)
        self.subs.setdefault(stream_id, set()).add(q)
        return q

    def unsubscribe(self, stream_id: str, q: asyncio.Queue) -> None:
        self.subs.get(stream_id, set()).discard(q)

    def publish(self, stream_id: str, msg: str) -> None:
        for q in list(self.subs.get(stream_id, ())):
            if q.full():
                try:
                    q.get_nowait()
                    self.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    jwt_secret: str = Field(min_length=32, repr=False)
    audit_path: str
    auth_state_path: str | None = None
    shelf_account_state_path: str | None = None
    shelf_database_url: str | None = Field(default=None, repr=False)
    shelf_catalog_state_path: str | None = None
    browser_runtime_manifest_path: str | None = None
    webhook_secret: str = Field(min_length=32, repr=False)
    environment: Literal["development", "production"] = "development"
    allow_query_token: bool = False
    enable_live: bool = False
    webhook_hosts: tuple[str, ...] = ()
    frame_interval_s: float = Field(default=1 / 30, gt=0)
    loop_scene: bool = True
    openvino_model_dir: str | None = None
    evaluate_iris: bool = True
    scene_dir: str | None = None
    sarvam_api_key: str | None = Field(default=None, min_length=1, repr=False)
    scene_eye: Literal["intel", "capstare", "l2cs-net", "yakhyo-mobileone-s0"] = "intel"
    enable_video_batch: bool = False
    enable_synthetic_tools: bool = False


def create_app(settings: Settings | None = None, post_fn=None) -> FastAPI:
    if settings is None:
        raise ValueError("explicit Settings are required; do not use insecure implicit secrets")
    S = settings
    is_production = S.environment == "production"
    if is_production and S.enable_synthetic_tools:
        raise ValueError("synthetic tools are test-only and cannot be enabled in production")
    synthetic_tools_enabled = S.enable_synthetic_tools and not is_production
    sarvam_sdk_available = _sarvam_sdk_available()
    sarvam_enabled = bool(S.sarvam_api_key and sarvam_sdk_available)

    def sarvam_unavailable_reason() -> str | None:
        if not S.sarvam_api_key:
            return "SARVAM_API_KEY is not configured"
        if not sarvam_sdk_available:
            return "Sarvam SDK is unavailable"
        return None

    if is_production and (S.allow_query_token or S.jwt_secret == S.webhook_secret):
        raise ValueError("production requires separate secrets and header-based authentication")
    if is_production and S.enable_live and not S.openvino_model_dir:
        raise ValueError("live inference requires a configured model directory in production")
    if S.scene_dir and (not S.openvino_model_dir or (is_production and not S.enable_live)):
        raise ValueError("Scene mode requires live inference and the OpenVINO eye bundle")
    if not S.scene_dir and S.scene_eye != "intel":
        raise ValueError("Additional eye providers require a scene bundle")
    audit = AuditLog(S.audit_path)
    consents = ConsentStore()
    hub = Hub()
    secrets = wh.SecretRing(S.webhook_secret)
    if S.openvino_model_dir:
        if not model_assets_available(S.openvino_model_dir):
            raise ValueError(f"No complete OpenVINO gaze model bundle at {S.openvino_model_dir}")
        webcam_detector = OpenVINOGazeEstimator(
            S.openvino_model_dir, evaluate_iris=S.evaluate_iris and not is_production
        )
    else:
        webcam_detector = WebcamFaceDetector()
    state: dict = {
        "streams": {},
        "webhook_urls": [],
        "jobs": {},
        "tasks": {},
        "sim": {},
        "lat": deque(maxlen=300),
        "live_lat": deque(maxlen=300),
        "overlay_rooms": {},
        "calib": {},
        "delivery_failures": 0,
        "sarvam_client": None,
        "sarvam_http_client": None,
        "sarvam_client_lock": asyncio.Lock(),
        "sarvam_request_lock": asyncio.Lock(),
        "sarvam_in_flight": False,
    }
    state["webcam"] = LocalWebcam(webcam_detector)

    live_enabled = not is_production or S.enable_live
    if S.enable_video_batch:
        if not S.openvino_model_dir or not live_enabled or not importlib.util.find_spec("av"):
            raise ValueError("Video batches need enabled live inference, OpenVINO models and PyAV")
    deliveries = asyncio.Queue(maxsize=128)
    batch_slots = asyncio.Semaphore(2)
    camera_lock = asyncio.Lock()
    auth_state_path = S.auth_state_path
    if is_production and not auth_state_path:
        auth_state_path = f"{S.audit_path}.auth-state.sqlite3"
    revocation_store = SQLiteRevocationStore(auth_state_path) if auth_state_path else None
    auth = Authenticator(S.jwt_secret, revocation_store)
    if S.shelf_database_url:
        shelf_accounts = PostgreSQLShelfAccountStore(S.shelf_database_url)
        shelf_catalog = PostgreSQLShelfCatalogStore(S.shelf_database_url)
    elif not is_production:
        shelf_account_path = (
            S.shelf_account_state_path
            or (auth_state_path and str(Path(auth_state_path).with_name("shelf-accounts.sqlite3")))
            or f"{S.audit_path}.shelf-accounts.sqlite3"
        )
        shelf_accounts = LazySQLiteShelfAccountStore(shelf_account_path)
        shelf_catalog_path = (
            S.shelf_catalog_state_path
            or f"{S.audit_path}.shelf-catalog.sqlite3"
        )
        shelf_catalog = LazySQLiteShelfCatalogStore(shelf_catalog_path)
    else:
        shelf_accounts = UnavailableShelfAccountStore()
        shelf_catalog = UnavailableShelfCatalogStore()

    async def get_sarvam_client():
        async with state["sarvam_client_lock"]:
            if state["sarvam_client"] is None:
                try:
                    from sarvamai import AsyncSarvamAI
                except ImportError as exc:
                    raise HTTPException(503, "Sarvam SDK is unavailable") from exc
                transport = httpx.AsyncClient(timeout=12.0)
                try:
                    client = AsyncSarvamAI(
                        api_subscription_key=S.sarvam_api_key,
                        httpx_client=transport,
                        timeout=12.0,
                    )
                except (TypeError, ValueError) as exc:
                    await transport.aclose()
                    log.warning(
                        "Sarvam client initialization failed (%s)", type(exc).__name__
                    )
                    raise HTTPException(
                        503,
                        "Sarvam SDK client initialization failed; check SDK compatibility and configuration",
                    ) from exc
                state["sarvam_client"] = client
                state["sarvam_http_client"] = transport
            return state["sarvam_client"]

    async def reserve_sarvam_request() -> None:
        async with state["sarvam_request_lock"]:
            if state["sarvam_in_flight"]:
                raise HTTPException(
                    429,
                    "Sarvam is processing another explanation; retry shortly",
                    headers={"Retry-After": "2"},
                )
            state["sarvam_in_flight"] = True

    async def release_sarvam_request() -> None:
        async with state["sarvam_request_lock"]:
            state["sarvam_in_flight"] = False

    def sarvam_http_error(exc: SarvamCallError) -> HTTPException:
        log.warning(
            "Sarvam request failed (kind=%s, status=%s)", exc.kind, exc.status_code
        )
        if exc.timed_out:
            return HTTPException(504, "Sarvam explanation timed out; retry later")
        if exc.status_code == 402:
            return HTTPException(402, "Sarvam credits are exhausted")
        if exc.status_code == 401:
            return HTTPException(
                503, "Sarvam authentication failed (HTTP 401); verify the configured key and account"
            )
        if exc.status_code == 403:
            return HTTPException(
                503,
                "Sarvam rejected the configured key or model access (HTTP 403); "
                "verify the API key and account permissions",
            )
        if exc.status_code == 429:
            return HTTPException(429, "Sarvam rate limit reached; retry later")
        if exc.status_code == 404:
            return HTTPException(
                502, "Sarvam model or API route was not found (HTTP 404); verify model availability"
            )
        if exc.status_code is not None and 400 <= exc.status_code < 500:
            return HTTPException(
                502,
                f"Sarvam rejected the request (HTTP {exc.status_code}); verify model and request compatibility",
            )
        if exc.status_code is not None and exc.status_code >= 500:
            return HTTPException(
                502, f"Sarvam service returned HTTP {exc.status_code}; retry later"
            )
        if exc.kind == "connection":
            return HTTPException(
                503, "Could not connect to Sarvam; check network, DNS, proxy or TLS settings"
            )
        if exc.kind == "invalid_response":
            return HTTPException(
                502, "Sarvam returned an unexpected response; check model response-format support"
            )
        return HTTPException(502, "Sarvam explanation is temporarily unavailable")

    async def delivery_worker():
        while True:
            url, event = await deliveries.get()
            try:
                result = await asyncio.to_thread(wh.deliver, url, event, secrets.current, _post, retries=3)
                if not result["delivered"]:
                    state["delivery_failures"] += 1
            finally:
                deliveries.task_done()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker = None
        try:
            if not audit.ready():
                raise RuntimeError("audit storage is not writable")
            if not auth.ready():
                raise RuntimeError("authentication state is not writable")
            if S.openvino_model_dir and live_enabled:
                await asyncio.to_thread(webcam_detector.prepare)
            if S.scene_dir:
                from ..perception.scene_models import SceneModels

                state["scene"] = await asyncio.to_thread(
                    SceneModels, S.scene_dir, production=is_production, eye_provider=S.scene_eye
                )
            worker = asyncio.create_task(delivery_worker())
            yield
        finally:
            try:
                if worker is not None:
                    tasks = list(state["tasks"].values())
                    for sid in list(state["tasks"]):
                        _stop(sid, "system", "shutdown")
                    worker.cancel()
                    await asyncio.gather(worker, *tasks, return_exceptions=True)
                await asyncio.to_thread(state["webcam"].stop)
            finally:
                try:
                    auth.close()
                finally:
                    try:
                        shelf_accounts.close()
                    finally:
                        try:
                            shelf_catalog.close()
                        finally:
                            if state["sarvam_http_client"] is not None:
                                await state["sarvam_http_client"].aclose()

    app = FastAPI(
        title="SightLine API",
        version="2.2",
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
        lifespan=lifespan,
    )
    app.state.ctx = dict(
        auth=auth,
        audit=audit,
        consents=consents,
        hub=hub,
        secrets=secrets,
        state=state,
        shelf_accounts=shelf_accounts,
        shelf_catalog=shelf_catalog,
        S=S,
    )

    install_live(app, auth, audit, state, webcam_detector, live_enabled)

    @app.exception_handler(OSError)
    async def storage_error(request, exc):
        return JSONResponse(
            {"detail": "Service storage unavailable"},
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": "Invalid request fields or values"}, status_code=422)

    @app.middleware("http")
    async def protections(request, call_next):
        if request.method in {"POST", "PUT", "PATCH"}:
            length = request.headers.get("content-length", "")
            if not length.isdigit() or len(length) > 10 or "transfer-encoding" in request.headers:
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            is_clip = (
                S.enable_video_batch
                and request.url.path == "/v2/batch/jobs"
                and request.headers.get("content-type", "").split(";")[0] == "video/mp4"
            )
            if int(length) > (MAX_BYTES if is_clip else 1_048_576):
                return JSONResponse({"detail": "Request too large"}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        if request.url.path not in ("/docs", "/redoc"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
            )
        return response

    def _post(url, body, headers):
        if post_fn:
            return post_fn(url, body, headers)
        import httpx

        with httpx.stream(
            "POST", url, content=body, headers=headers, timeout=5, follow_redirects=False, trust_env=False
        ) as response:
            return response.status_code

    def fire(event: dict):
        for url in state["webhook_urls"]:
            try:
                deliveries.put_nowait((url, event))
            except asyncio.QueueFull:
                state["delivery_failures"] += 1

    def principal(scope: str):
        def dep(authorization: str | None = Header(default=None)):
            if not authorization or not authorization.lower().startswith("bearer "):
                raise HTTPException(401, "missing bearer token")
            try:
                return auth.verify(authorization.split(" ", 1)[1], scope)
            except AuthUnavailable as e:
                raise HTTPException(503, "Authentication state unavailable") from e
            except AuthError as e:
                raise HTTPException(401 if "scope" not in str(e) else 403, str(e))

        return dep

    def shelf_identity(who: dict) -> tuple[str, str]:
        issuer = who.get("identity_issuer")
        if not isinstance(issuer, str) or not issuer:
            issuer = "sightline-dev"
        subject = who["sub"]
        return issuer, subject

    def shelf_global_admin(who: dict) -> bool:
        scopes = who.get("scopes", [])
        return isinstance(scopes, list) and "admin" in scopes

    def require_shelf_role(
        organization_id: str,
        who: dict,
        *,
        writable: bool,
    ) -> tuple[str, str]:
        issuer, subject = shelf_identity(who)
        role = shelf_accounts.membership(
            organization_id,
            issuer,
            subject,
        )
        if role is None:
            raise HTTPException(403, "Organization membership required")
        if writable and role not in ("owner", "admin", "researcher"):
            raise HTTPException(403, "Researcher or higher role required")
        return issuer, subject

    @app.post("/v2/auth/revoke")
    def revoke_token(c: TokenRevocationIn, who=Depends(principal("admin"))):
        try:
            claims = auth.revoke(c.token)
        except AuthUnavailable as exc:
            raise HTTPException(503, "Authentication state unavailable") from exc
        except AuthError as exc:
            raise HTTPException(422, "token must be valid and unexpired") from exc
        audit.append(
            who["sub"],
            "auth.token_revoke",
            {"jti_sha256": hashlib.sha256(claims["jti"].encode("utf-8")).hexdigest()},
        )
        return {"revoked": True}

    @app.post("/v2/shelf/organizations", status_code=201)
    def create_shelf_organization(
        body: ShelfOrganizationCreateIn,
        who=Depends(principal("shelf:write")),
    ):
        issuer, subject = shelf_identity(who)
        try:
            organization = shelf_accounts.create_organization(
                body.slug,
                body.name,
                issuer,
                subject,
            )
        except ShelfAccountStoreError as exc:
            raise HTTPException(409 if "exists" in str(exc) else 503, str(exc)) from exc
        audit.append(
            subject,
            "shelf.organization.create",
            {
                "organization_id": organization.id,
                "slug": organization.slug,
            },
        )
        return {
            "id": organization.id,
            "slug": organization.slug,
            "name": organization.name,
            "role": organization.role,
        }

    @app.get("/v2/shelf/organizations")
    def list_shelf_organizations(who=Depends(principal("shelf:read"))):
        issuer, subject = shelf_identity(who)
        try:
            organizations = (
                shelf_accounts.list_all_organizations()
                if shelf_global_admin(who)
                else shelf_accounts.list_organizations(issuer, subject)
            )
        except ShelfAccountStoreError as exc:
            raise HTTPException(503, "Shelf account storage is unavailable") from exc
        return {
            "organizations": [
                {
                    "id": organization.id,
                    "slug": organization.slug,
                    "name": organization.name,
                    "role": organization.role,
                }
                for organization in organizations
            ]
        }

    @app.get("/v2/shelf/organizations/{organization_id}")
    def get_shelf_organization(
        organization_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        issuer, subject = shelf_identity(who)
        try:
            if shelf_global_admin(who):
                organization = shelf_accounts.get_organization_by_id(organization_id)
            else:
                organization = shelf_accounts.get_organization(
                    organization_id,
                    issuer,
                    subject,
                )
            if organization is None:
                raise HTTPException(404, "Organization not found")
        except ShelfAccountStoreError as exc:
            raise HTTPException(503, "Shelf account storage is unavailable") from exc
        return {
            "id": organization.id,
            "slug": organization.slug,
            "name": organization.name,
            "role": organization.role,
        }

    @app.get("/v2/shelf/organizations/{organization_id}/members")
    def list_shelf_members(
        organization_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        issuer, subject = shelf_identity(who)
        try:
            role = shelf_accounts.membership(
                organization_id,
                issuer,
                subject,
            )
            if role is None and not shelf_global_admin(who):
                raise HTTPException(403, "Organization membership required")
            members = shelf_accounts.list_members(organization_id)
        except HTTPException:
            raise
        except ShelfAccountStoreError as exc:
            raise HTTPException(503, "Shelf account storage is unavailable") from exc
        return {
            "members": [
                {
                    "identity_issuer": member.identity_issuer,
                    "identity_subject": member.identity_subject,
                    "role": member.role,
                    "display_name": member.display_name,
                }
                for member in members
            ]
        }

    @app.post(
        "/v2/shelf/organizations/{organization_id}/members",
        status_code=201,
    )
    def add_shelf_member(
        organization_id: StreamID,
        body: ShelfOrganizationMemberIn,
        who=Depends(principal("shelf:write")),
    ):
        issuer, subject = shelf_identity(who)
        try:
            current_role = shelf_accounts.membership(
                organization_id,
                issuer,
                subject,
            )
            if current_role not in ("owner", "admin") and not shelf_global_admin(who):
                raise HTTPException(
                    403,
                    "Organization owner or admin role required",
                )
            member = shelf_accounts.add_member(
                organization_id,
                body.identity_issuer,
                body.identity_subject,
                body.role,
                body.display_name,
            )
        except HTTPException:
            raise
        except ShelfAccountStoreError as exc:
            raise HTTPException(503, "Shelf account storage is unavailable") from exc
        audit.append(
            subject,
            "shelf.organization.member_add",
            {
                "organization_id": organization_id,
                "identity_issuer": member.identity_issuer,
                "identity_subject": member.identity_subject,
                "role": member.role,
            },
        )
        return {
            "organization_id": member.organization_id,
            "identity_issuer": member.identity_issuer,
            "identity_subject": member.identity_subject,
            "role": member.role,
            "display_name": member.display_name,
        }

    @app.delete(
        "/v2/shelf/organizations/{organization_id}/members/{identity_subject}",
    )
    def remove_shelf_member(
        organization_id: StreamID,
        identity_subject: str,
        who=Depends(principal("shelf:write")),
        identity_issuer: str = "sightline-dev",
    ):
        issuer, subject = shelf_identity(who)
        try:
            current_role = shelf_accounts.membership(
                organization_id,
                issuer,
                subject,
            )
            if current_role not in ("owner", "admin") and not shelf_global_admin(who):
                raise HTTPException(
                    403,
                    "Organization owner or admin role required",
                )
            removed = shelf_accounts.remove_member(
                organization_id,
                identity_issuer,
                identity_subject,
            )
            if not removed:
                raise HTTPException(404, "Organization member not found")
        except HTTPException:
            raise
        except ShelfAccountStoreError as exc:
            status = 409 if "retain at least one owner" in str(exc) else 503
            raise HTTPException(status, str(exc)) from exc
        audit.append(
            subject,
            "shelf.organization.member_remove",
            {
                "organization_id": organization_id,
                "identity_issuer": identity_issuer,
                "identity_subject": identity_subject,
            },
        )
        return {"removed": True}

    def shelf_study_json(study, products=None):
        result = {
            "id": study.id,
            "organization_id": study.organization_id,
            "name": study.name,
            "status": study.status,
            "quality_policy": study.quality_policy,
        }
        if products is not None:
            result["products"] = [
                {
                    "product_id": item.product_id,
                    "position": item.position,
                    "name": item.name,
                    "brand": item.brand,
                }
                for item in products
            ]
        return result

    def shelf_product_json(product):
        return {
            "id": product.id,
            "organization_id": product.organization_id,
            "name": product.name,
            "brand": product.brand,
            "metadata": product.metadata,
            "image_object_key": product.image_object_key,
            "image_sha256": product.image_sha256,
        }

    @app.post("/v2/shelf/organizations/{organization_id}/studies", status_code=201)
    def create_shelf_study(
        organization_id: StreamID,
        body: ShelfStudyCreateIn,
        who=Depends(principal("shelf:write")),
    ):
        require_shelf_role(organization_id, who, writable=True)
        try:
            policy = GazeQualityPolicy.model_validate(body.quality_policy)
            study = shelf_catalog.create_study(
                organization_id,
                body.name,
                policy.model_dump(),
            )
        except ValidationError as exc:
            raise HTTPException(422, "Invalid Shelf quality policy") from exc
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        audit.append(
            who["sub"],
            "shelf.study.create",
            {
                "organization_id": organization_id,
                "study_id": study.id,
            },
        )
        return shelf_study_json(study)

    @app.get("/v2/shelf/organizations/{organization_id}/studies")
    def list_shelf_studies(
        organization_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        require_shelf_role(organization_id, who, writable=False)
        try:
            studies = shelf_catalog.list_studies(organization_id)
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        return {"studies": [shelf_study_json(study) for study in studies]}

    @app.get(
        "/v2/shelf/organizations/{organization_id}/studies/{study_id}",
    )
    def get_shelf_study(
        organization_id: StreamID,
        study_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        require_shelf_role(organization_id, who, writable=False)
        try:
            study = shelf_catalog.get_study(organization_id, study_id)
            if study is None:
                raise HTTPException(404, "Study not found")
            products = shelf_catalog.list_study_products(
                organization_id,
                study_id,
            )
        except HTTPException:
            raise
        except ShelfCatalogNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        return shelf_study_json(study, products)

    @app.patch(
        "/v2/shelf/organizations/{organization_id}/studies/{study_id}",
    )
    def update_shelf_study(
        organization_id: StreamID,
        study_id: StreamID,
        body: ShelfStudyUpdateIn,
        who=Depends(principal("shelf:write")),
    ):
        require_shelf_role(organization_id, who, writable=True)
        try:
            policy = (
                GazeQualityPolicy.model_validate(body.quality_policy).model_dump()
                if body.quality_policy is not None
                else None
            )
            study = shelf_catalog.update_study(
                organization_id,
                study_id,
                name=body.name,
                status=body.status,
                quality_policy=policy,
            )
        except ValidationError as exc:
            raise HTTPException(422, "Invalid Shelf quality policy") from exc
        except ShelfCatalogNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except ShelfCatalogConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        audit.append(
            who["sub"],
            "shelf.study.update",
            {
                "organization_id": organization_id,
                "study_id": study.id,
                "status": study.status,
            },
        )
        return shelf_study_json(study)

    @app.post(
        "/v2/shelf/organizations/{organization_id}/products",
        status_code=201,
    )
    def create_shelf_product(
        organization_id: StreamID,
        body: ShelfProductCreateIn,
        who=Depends(principal("shelf:write")),
    ):
        require_shelf_role(organization_id, who, writable=True)
        try:
            product = shelf_catalog.create_product(
                organization_id,
                body.name,
                body.brand,
                body.metadata,
                body.image_object_key,
                body.image_sha256,
            )
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        audit.append(
            who["sub"],
            "shelf.product.create",
            {
                "organization_id": organization_id,
                "product_id": product.id,
            },
        )
        return shelf_product_json(product)

    @app.get("/v2/shelf/organizations/{organization_id}/products")
    def list_shelf_products(
        organization_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        require_shelf_role(organization_id, who, writable=False)
        try:
            products = shelf_catalog.list_products(organization_id)
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        return {"products": [shelf_product_json(product) for product in products]}

    @app.get(
        "/v2/shelf/organizations/{organization_id}/products/{product_id}",
    )
    def get_shelf_product(
        organization_id: StreamID,
        product_id: StreamID,
        who=Depends(principal("shelf:read")),
    ):
        require_shelf_role(organization_id, who, writable=False)
        try:
            product = shelf_catalog.get_product(organization_id, product_id)
            if product is None:
                raise HTTPException(404, "Product not found")
        except HTTPException:
            raise
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        return shelf_product_json(product)

    @app.post(
        "/v2/shelf/organizations/{organization_id}/studies/{study_id}/products",
        status_code=201,
    )
    def associate_shelf_product(
        organization_id: StreamID,
        study_id: StreamID,
        body: ShelfStudyProductIn,
        who=Depends(principal("shelf:write")),
    ):
        require_shelf_role(organization_id, who, writable=True)
        try:
            association = shelf_catalog.associate_product(
                organization_id,
                study_id,
                body.product_id,
                body.position,
            )
        except ShelfCatalogNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except ShelfCatalogConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        audit.append(
            who["sub"],
            "shelf.study.product_associate",
            {
                "organization_id": organization_id,
                "study_id": study_id,
                "product_id": body.product_id,
                "position": body.position,
            },
        )
        return {
            "study_id": association.study_id,
            "product_id": association.product_id,
            "position": association.position,
            "name": association.name,
            "brand": association.brand,
        }

    @app.delete(
        "/v2/shelf/organizations/{organization_id}/studies/{study_id}/products/{product_id}",
    )
    def disassociate_shelf_product(
        organization_id: StreamID,
        study_id: StreamID,
        product_id: StreamID,
        who=Depends(principal("shelf:write")),
    ):
        require_shelf_role(organization_id, who, writable=True)
        try:
            removed = shelf_catalog.disassociate_product(
                organization_id,
                study_id,
                product_id,
            )
            if not removed:
                raise HTTPException(404, "Study product association not found")
        except HTTPException:
            raise
        except ShelfCatalogError as exc:
            raise HTTPException(503, "Shelf catalog storage is unavailable") from exc
        audit.append(
            who["sub"],
            "shelf.study.product_disassociate",
            {
                "organization_id": organization_id,
                "study_id": study_id,
                "product_id": product_id,
            },
        )
        return {"removed": True}

    def local_request(client) -> bool:
        return client is not None and client.host in {"127.0.0.1", "::1", "testclient"}

    def overlay_room(code: str | None):
        if not isinstance(code, str) or len(code) > 128:
            return None, None
        key = hashlib.sha256(code.encode("utf-8")).hexdigest()
        room = state["overlay_rooms"].get(key)
        if not room or room["expires_at"] <= time.monotonic() or room["ended"]:
            state["overlay_rooms"].pop(key, None)
            return key, None
        return key, room

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "schema_version": C.SCHEMA_VERSION}

    @app.get("/readyz")
    def readyz():
        if not audit.ready():
            raise HTTPException(503, "audit unavailable")
        if not auth.ready():
            raise HTTPException(503, "authentication state unavailable")
        if S.shelf_database_url and not shelf_accounts.ready():
            raise HTTPException(503, "Shelf account storage unavailable")
        if S.shelf_database_url and not shelf_catalog.ready():
            raise HTTPException(503, "Shelf catalog storage unavailable")
        return {"status": "ready", "live_input": live_enabled, "attribution": False}

    @app.get("/v2/system/health", dependencies=[Depends(principal("stream:read"))])
    async def system_health():
        lat = list(state["lat"])
        p = lambda q: float(np.percentile(lat, q)) if lat else None
        return {
            "frames_sampled": len(lat),
            "latency_p50_ms": p(50),
            "latency_p95_ms": p(95),
            "dropped_ws_frames": hub.dropped,
            "live_sessions": state["live_sessions"],
            "live_frames": state["live_frames"],
            "live_p95_ms": float(np.percentile(list(state["live_lat"]), 95)) if state["live_lat"] else None,
            "webhook_failures": state["delivery_failures"],
            "pending_deliveries": deliveries.qsize(),
            "streams": {
                k: {"state": v["state"], "tier": f"L{v['gov'].tier}"} for k, v in state["streams"].items()
            },
        }

    @app.get("/v2/system/capabilities", dependencies=[Depends(principal("stream:read"))])
    def system_capabilities():
        webcam_gaze = state["webcam"].gaze_enabled
        return {
            "environment": S.environment,
            "production_ready": False,
            "scene_analysis": {
                "enabled": "scene" in state,
                "eye_model": "OpenVINO ADAS" if S.scene_eye == "intel" else S.scene_eye,
                "status": "experimental" if "scene" in state else "disabled",
                "components": list(COMPONENTS) if "scene" in state else [],
            },
            "video_batch": S.enable_video_batch,
            "activity_explanation": {
                "enabled": sarvam_enabled,
                "configured": bool(S.sarvam_api_key),
                "reason": sarvam_unavailable_reason(),
                "provider": "Sarvam AI" if sarvam_enabled else None,
                "model": "sarvam-105b-conversations" if sarvam_enabled else None,
                "camera_frames_sent": False,
            },
            "scene_explanation": {
                "enabled": sarvam_enabled,
                "configured": bool(S.sarvam_api_key),
                "reason": sarvam_unavailable_reason(),
                "provider": "Sarvam AI" if sarvam_enabled else None,
                "model": "glm5.3-flash" if sarvam_enabled else None,
                "requires_explicit_confirmation": True,
                "camera_frames_sent_per_request": 1,
            },
            "browser_input": {
                "enabled": live_enabled,
                "gaze": live_enabled and webcam_gaze,
                "iris": live_enabled and getattr(webcam_detector, "iris_enabled", False),
                "sources": ["camera", "video"] if live_enabled else [],
            },
            "obs_overlay": not is_production and live_enabled and webcam_gaze,
            "gaze_inference": {
                "status": "experimental_local_model" if webcam_gaze else "unavailable",
                "reason": (
                    "The local webcam has an Apache-2.0 OpenVINO gaze model; results are experimental, "
                    "not calibrated, and not validated for attention analytics."
                    if webcam_gaze
                    else "No local gaze model bundle is configured."
                ),
            },
            "stream_pipeline": {
                "status": "test_only" if synthetic_tools_enabled else "unavailable",
                "enabled": synthetic_tools_enabled,
            },
            "webcam": {
                "enabled": not is_production,
                "status": "experimental_gaze" if webcam_gaze else "face_presence_only",
                "gaze_estimation": webcam_gaze,
                "model": state["webcam"].model_name,
                "inference_device": state["webcam"].inference_device,
                "max_frame_size_px": [640, 480],
            },
        }

    @app.post("/v2/activity/explain")
    async def explain_live_activity(c: ActivityExplainIn, who=Depends(principal("stream:write"))):
        unavailable_reason = sarvam_unavailable_reason()
        if unavailable_reason:
            raise HTTPException(503, unavailable_reason)
        await reserve_sarvam_request()
        try:
            try:
                audit.append(
                    who["sub"],
                    "activity.sarvam_explain",
                    {"event_count": len(c.events), "camera_frames_sent": 0},
                )
            except OSError as exc:
                raise HTTPException(
                    503, "Audit storage unavailable; no activity was sent"
                ) from exc

            client = await get_sarvam_client()
            events = [event.model_dump() for event in c.events]
            try:
                summary = await summarize_activity(client, events)
            except SarvamCallError as exc:
                raise sarvam_http_error(exc) from exc
            return {
                "summary": summary,
                "model": "sarvam-105b-conversations",
                "camera_frames_sent": 0,
            }
        finally:
            await release_sarvam_request()

    @app.post("/v2/scene/explain")
    async def explain_live_scene(c: SceneExplainIn, who=Depends(principal("stream:write"))):
        unavailable_reason = sarvam_unavailable_reason()
        if unavailable_reason:
            raise HTTPException(503, unavailable_reason)
        image_bytes, width, height = _decode_scene_image(c.image_data_url)
        client = await get_sarvam_client()
        await reserve_sarvam_request()
        try:
            try:
                audit.append(
                    who["sub"],
                    "scene.sarvam_explain",
                    {
                        "model": "glm5.3-flash",
                        "image_bytes": len(image_bytes),
                        "image_size_px": [width, height],
                        "camera_frames_sent": 1,
                        "sightline_stored_frames": 0,
                    },
                )
            except OSError as exc:
                raise HTTPException(
                    503, "Audit storage unavailable; no image was sent"
                ) from exc

            try:
                result = await summarize_scene(client, c.image_data_url)
            except SarvamCallError as exc:
                raise sarvam_http_error(exc) from exc
            return {
                **result,
                "model": "glm5.3-flash",
                "camera_frames_sent": 1,
                "sightline_stored_frames": 0,
            }
        finally:
            await release_sarvam_request()

    @app.post("/v2/webcam/start")
    async def start_webcam(request: Request, who=Depends(principal("stream:write"))):
        if (
            is_production
            or not request.client
            or request.client.host not in {"127.0.0.1", "::1", "testclient"}
        ):
            raise HTTPException(403, "server camera is restricted to local development")
        async with camera_lock:
            return await _open_camera(who)

    async def _open_camera(who):
        if state["webcam"].is_running and state.get("owner") != who["sub"]:
            raise HTTPException(409, "camera in use")
        try:
            started = await asyncio.to_thread(state["webcam"].start)
        except WebcamUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if started:
            try:
                audit.append(who["sub"], "webcam.start", {"mode": state["webcam"].mode})
                state["owner"] = who["sub"]
            except OSError:
                await asyncio.to_thread(state["webcam"].stop)
                raise HTTPException(503, "audit unavailable")
        return {
            "state": "running",
            "mode": state["webcam"].mode,
            "gaze_estimation": state["webcam"].gaze_enabled,
            "inference_device": state["webcam"].inference_device,
        }

    @app.post("/v2/webcam/calibration")
    def calibrate_webcam_pointer(c: GazeCalibrationIn, who=Depends(principal("stream:write"))):
        if not state["webcam"].gaze_enabled:
            raise HTTPException(409, "a local gaze model is required for pointer calibration")
        points = [(point.yaw_deg, point.pitch_deg, point.target_x, point.target_y) for point in c.points]
        try:
            calibration = fit_gaze_calibration(points, model_type=c.model_type)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        audit.append(
            who["sub"],
            "webcam.gaze_calibration",
            {"points": len(points), "model_type": c.model_type},
        )
        return calibration.to_dict()

    @app.post("/v2/webcam/obs-overlay")
    async def create_obs_overlay(request: Request, who=Depends(principal("stream:write"))):
        if is_production or not local_request(request.client) or not live_enabled or not state["webcam"].gaze_enabled:
            raise HTTPException(404, "OBS overlay is available only for local gaze sessions")
        if request.url.hostname not in {"127.0.0.1", "::1", "localhost", "testserver"}:
            raise HTTPException(403, "OBS overlay links must use a loopback host")
        now = time.monotonic()
        for key, room in list(state["overlay_rooms"].items()):
            if room["expires_at"] <= now or room["ended"]:
                state["overlay_rooms"].pop(key, None)
        if len(state["overlay_rooms"]) >= 8:
            raise HTTPException(429, "Too many active OBS overlays")
        code = token_urlsafe(32)
        key = hashlib.sha256(code.encode("utf-8")).hexdigest()
        audit.append(who["sub"], "webcam.obs_overlay.create", {"expires_in_s": 600})
        state["overlay_rooms"][key] = {
            "owner": who["sub"],
            "expires_at": now + 600,
            "control": None,
            "viewer": None,
            "latest": {"type": "hidden"},
            "ended": False,
        }
        base = str(request.base_url).rstrip("/")
        return {
            "code": code,
            "url": f"{base}/overlay?key={code}",
            "expires_in_s": 600,
        }

    @app.websocket("/v2/live/obs-overlay/control")
    async def obs_overlay_control(ws: WebSocket):
        if not local_request(ws.client):
            await ws.close(4403)
            return
        token = credentials(ws)
        try:
            claims = auth.verify(token, "stream:write")
        except AuthUnavailable:
            await ws.close(1013)
            return
        except AuthError:
            await ws.close(4401)
            return
        protocols = [item.strip() for item in ws.headers.get("sec-websocket-protocol", "").split(",")]
        await ws.accept(subprotocol="sightline.v1" if "sightline.v1" in protocols else None)
        key = None
        room = None
        try:
            setup = await asyncio.wait_for(ws.receive_json(), 10)
            if not isinstance(setup, dict) or set(setup) != {"code"}:
                await ws.close(4400)
                return
            key, room = overlay_room(setup.get("code"))
            if not room or room["owner"] != claims["sub"]:
                await ws.close(4403)
                return
            if room["control"] is not None:
                await ws.close(4429)
                return
            room["control"] = ws
            audit.append(claims["sub"], "webcam.obs_overlay.connect", {})
            await ws.send_json({"ready": True})
            while True:
                auth.verify(token, "stream:write")
                message = await asyncio.wait_for(ws.receive_json(), 15)
                auth.verify(token, "stream:write")
                if overlay_room(setup["code"])[1] is not room:
                    await ws.close(4408)
                    return
                if message == {"type": "ping"}:
                    continue
                if not isinstance(message, dict):
                    await ws.close(4400)
                    return
                if message == {"type": "hidden"}:
                    update = {"type": "hidden"}
                elif (
                    set(message) == {"type", "x", "y"}
                    and message["type"] == "point"
                    and all(
                        isinstance(message[axis], (int, float))
                        and not isinstance(message[axis], bool)
                        and np.isfinite(message[axis])
                        and 0 <= message[axis] <= 1
                        for axis in ("x", "y")
                    )
                ):
                    update = {"type": "point", "x": float(message["x"]), "y": float(message["y"])}
                else:
                    await ws.close(4400)
                    return
                room["latest"] = update
                if room["viewer"] is not None:
                    try:
                        await room["viewer"].send_json(update)
                    except RuntimeError:
                        room["viewer"] = None
        except WebSocketDisconnect:
            pass
        except asyncio.TimeoutError:
            await ws.close(4408)
        except AuthUnavailable:
            await ws.close(1013)
        except AuthError:
            await ws.close(4401)
        except (KeyError, ValueError):
            await ws.close(4400)
        finally:
            if room is not None and room.get("control") is ws:
                room["control"] = None
                room["ended"] = True
                if key is not None:
                    state["overlay_rooms"].pop(key, None)
                viewer = room.get("viewer")
                if viewer is not None:
                    try:
                        await viewer.send_json({"type": "hidden"})
                        await viewer.close(4408)
                    except RuntimeError:
                        pass
                    room["viewer"] = None

    @app.websocket("/v2/live/obs-overlay/view")
    async def obs_overlay_view(ws: WebSocket):
        if not local_request(ws.client):
            await ws.close(4403)
            return
        key, room = overlay_room(ws.query_params.get("key"))
        if room is None:
            await ws.close(4403)
            return
        if room["viewer"] is not None:
            await ws.close(4429)
            return
        await ws.accept()
        room["viewer"] = ws
        try:
            await ws.send_json({"ready": True})
            await ws.send_json(room["latest"])
            while True:
                if overlay_room(ws.query_params.get("key"))[1] is not room:
                    await ws.close(4408)
                    return
                if await asyncio.wait_for(ws.receive_text(), 30) != "ping":
                    await ws.close(4400)
                    return
        except WebSocketDisconnect:
            pass
        except asyncio.TimeoutError:
            await ws.close(4408)
        finally:
            if room.get("viewer") is ws:
                room["viewer"] = None

    @app.post("/v2/webcam/stop")
    async def stop_webcam(who=Depends(principal("stream:write"))):
        if is_production:
            raise HTTPException(403, "server camera disabled")
        async with camera_lock:
            if (
                state["webcam"].is_running
                and state.get("owner") != who["sub"]
                and "admin" not in who["scopes"]
            ):
                raise HTTPException(403, "camera in use")
            return await _close_camera(who)

    async def _close_camera(who):
        was_running = state["webcam"].is_running
        try:
            await asyncio.to_thread(state["webcam"].stop)
        except WebcamUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if was_running:
            audit.append(who["sub"], "webcam.stop", {})
        return {"state": "stopped"}

    @app.get("/v2/webcam/frame")
    async def webcam_frame(request: Request, who=Depends(principal("stream:read"))):
        if (
            is_production
            or not request.client
            or request.client.host not in {"127.0.0.1", "::1", "testclient"}
        ):
            raise HTTPException(403, "server camera disabled")
        if state["webcam"].is_running and state.get("owner") != who["sub"]:
            raise HTTPException(403, "private camera session")
        frame = state["webcam"].latest_frame()
        if frame is None:
            if state["webcam"].last_error:
                raise HTTPException(503, state["webcam"].last_error)
            raise HTTPException(409, "start webcam capture before requesting frames")
        return JSONResponse(frame, headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ consent / calibration
    @app.post("/v2/consent", status_code=201)
    async def register_consent(c: ConsentIn, who=Depends(principal("admin"))):
        if is_production:
            raise HTTPException(503, "verifiable parental consent provider is not configured")
        if not synthetic_tools_enabled:
            raise HTTPException(404, "test consent tools are disabled")
        try:
            consents.register(c.ref_id, c.stream_id, c.expires_at)
        except ConsentError as e:
            raise HTTPException(422, str(e))
        try:
            audit.append(who["sub"], "consent.register", {"ref_id": c.ref_id, "stream_id": c.stream_id})
        except OSError:
            consents.revoke(c.ref_id)
            raise
        return {"ok": True}

    @app.delete("/v2/consent/{ref_id}")
    async def revoke_consent(ref_id: str, who=Depends(principal("admin"))):
        if not synthetic_tools_enabled:
            raise HTTPException(404, "test consent tools are disabled")
        consents.revoke(ref_id)
        audit.append(who["sub"], "consent.revoke", {"ref_id": ref_id})
        for sid, st in state["streams"].items():  # revoked consent stops a running minor stream
            if st["cfg"].consent_ref_id == ref_id and st["state"] == "running":
                _stop(sid, who["sub"], "consent_revoked")
        return {"ok": True}

    @app.get("/v2/calibration/board.png")
    def calibration_board():
        from fastapi.responses import Response

        from ..perception.board import printable_board

        return Response(
            printable_board(),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=sightline-board.png"},
        )

    @app.post("/v2/calibration")
    async def upload_calibration(c: CalibrationIn, who=Depends(principal("stream:write"))):
        if state["streams"].get(c.stream_id, {}).get("state") == "running":
            raise HTTPException(409, "stop stream before replacing calibration")
        if c.stream_id not in state["calib"] and len(state["calib"]) >= 128:
            raise HTTPException(429, "calibration limit reached")
        if c.obj_points is not None or c.img_points is not None:
            if not c.obj_points or not c.img_points or c.K is not None:
                raise HTTPException(422, "provide matched board correspondences only")
            try:
                res = await asyncio.to_thread(
                    calibrate_intrinsics,
                    [np.array(o) for o in c.obj_points],
                    [np.array(i) for i in c.img_points],
                    tuple(c.image_size),
                )
            except ValueError as e:
                raise HTTPException(422, str(e))
            body = res.to_json()
        elif c.K is not None and c.reproj_error_px is not None:
            if is_production:
                raise HTTPException(422, "production calibration requires observed board correspondences")
            if not synthetic_tools_enabled:
                raise HTTPException(404, "manual calibration inputs are test-only")
            if (
                len(c.K) != 3
                or any(len(row) != 3 for row in c.K)
                or min(c.K[0][0], c.K[1][1]) <= 0
                or c.K[2] != [0, 0, 1]
            ):
                raise HTTPException(422, "invalid camera matrix")
            body = {
                "K": c.K,
                "D": c.D or [0.0] * 5,
                "reproj_error_px": c.reproj_error_px,
                "image_size": list(c.image_size),
                "unlocks_stream": c.reproj_error_px < C.GATE_REPROJ_ERROR_PX,
            }
        else:
            raise HTTPException(422, "provide correspondences, or K + reproj_error_px")
        if state["streams"].get(c.stream_id, {}).get("state") == "running":
            raise HTTPException(409, "stream started during calibration")
        audit.append(
            who["sub"],
            "calibration.upload",
            {
                "stream_id": c.stream_id,
                "reproj_error_px": body["reproj_error_px"],
                "unlocked": body["unlocks_stream"],
            },
        )
        state["calib"][c.stream_id] = body
        return body

    # ------------------------------------------------------------------ streams
    @app.post("/v2/streams", status_code=201)
    async def create_stream(cfg: StreamCreate, who=Depends(principal("stream:write"))):
        if not synthetic_tools_enabled:
            raise HTTPException(
                503 if is_production else 404,
                "synthetic streams are disabled; use /v2/live/gaze for experimental direction",
            )
        if cfg.stream_id in state["streams"]:
            existing = state["streams"][cfg.stream_id]
            if existing["state"] == "running":
                raise HTTPException(409, "stream already running")
            if existing["cfg"] != cfg:
                raise HTTPException(409, "different consent settings on this ID; use a new stream ID")
            return {"stream_id": cfg.stream_id, "source": cfg.source, "mode": "synthetic_demo"}
        if len(state["streams"]) >= 32:
            raise HTTPException(429, "stream limit reached")
        stream = {
            "cfg": cfg,
            "state": "stopped",
            "gov": DegradationGovernor(
                on_transition=lambda e, sid=cfg.stream_id: audit.append(
                    "system", "degradation.transition", {**e, "stream_id": sid}
                ),
                on_sustained_alert=lambda e, sid=cfg.stream_id: fire({**e, "stream_id": sid}),
            ),
        }
        audit.append(
            who["sub"], "stream.create", {"stream_id": cfg.stream_id, "minor": cfg.age_context_minor}
        )
        state["streams"][cfg.stream_id] = stream
        return {"stream_id": cfg.stream_id, "source": cfg.source, "mode": "synthetic_demo"}

    async def _run(sid: str):
        st = state["streams"][sid]
        scene_seed = 0
        try:
            ctx = st["consent_ctx"]
            while st["state"] == "running":
                scene = AttentionScene(stream_id=sid, seed=scene_seed, blink_every_s=2.0)
                pipe = st.setdefault("pipe", None) or SightLinePipeline(
                    sid, scene.K, (1920, 1080), ctx, st["gov"], on_event=fire
                )
                st["pipe"] = pipe
                t_off = st.get("t_off", 0.0)
                for f in scene.frames():
                    if st["cfg"].age_context_minor and not consents.is_valid(st["cfg"].consent_ref_id, sid):
                        _stop(sid, "system", "consent_expired")
                        return
                    if st["state"] != "running":
                        break
                    if hub.subs.get(sid):
                        st["last_viewer"] = time.monotonic()
                    elif time.monotonic() - st["last_viewer"] > 30:
                        _stop(sid, "system", "idle")
                        return
                    f.timestamp_ms += t_off
                    f.frame_seq += st.get("seq_off", 0)
                    out = pipe.process(f, metrics=state["sim"].get(sid))
                    state["lat"].append(out["latency_ms"])
                    hub.publish(sid, json.dumps(out, separators=(",", ":")))
                    await asyncio.sleep(S.frame_interval_s)
                st["t_off"] = t_off + scene.n_frames / scene.fps * 1000.0 + 33
                st["seq_off"] = st.get("seq_off", 0) + scene.n_frames
                scene_seed += 1
                if not S.loop_scene:
                    break
        finally:
            if state["tasks"].get(sid) is asyncio.current_task():
                _stop(sid, "system", "finished")

    def _stop(sid: str, actor: str, why: str = "operator"):
        st = state["streams"][sid]
        st["state"] = "stopped"
        t = state["tasks"].pop(sid, None)
        if t and t is not asyncio.current_task():
            t.cancel()
        st.pop("pipe", None)
        st.pop("t_off", None)
        st.pop("seq_off", None)
        for q in list(hub.subs.get(sid, ())):
            while not q.empty():
                q.get_nowait()
            q.put_nowait(None)
            hub.unsubscribe(sid, q)
        audit.append(actor, "stream.stop", {"stream_id": sid, "reason": why})

    @app.post("/v2/streams/{sid}/start")
    async def start_stream(sid: str, who=Depends(principal("stream:write"))):
        if not synthetic_tools_enabled:
            raise HTTPException(503 if is_production else 404, "synthetic streams are disabled")
        st = state["streams"].get(sid)
        if not st:
            raise HTTPException(404, "unknown stream")
        cal = state.get("calib", {}).get(sid)
        if not cal or not cal["unlocks_stream"]:
            audit.append(who["sub"], "stream.start.denied", {"stream_id": sid, "why": "calibration"})
            raise HTTPException(
                409, f"calibration gate: reprojection error must be < {C.GATE_REPROJ_ERROR_PX} px"
            )
        try:
            st["consent_ctx"] = gate_stream_activation(
                sid, st["cfg"].age_context_minor, st["cfg"].consent_ref_id, consents
            )
        except ConsentError as e:
            audit.append(who["sub"], "stream.start.denied", {"stream_id": sid, "why": "consent"})
            raise HTTPException(403, str(e))
        if st["state"] != "running":
            audit.append(who["sub"], "stream.start", {"stream_id": sid})
            st["last_viewer"] = time.monotonic()
            st["state"] = "running"
            state["tasks"][sid] = asyncio.create_task(_run(sid))
        return {"stream_id": sid, "state": "running"}

    @app.post("/v2/streams/{sid}/stop")
    async def stop_stream(sid: str, who=Depends(principal("stream:write"))):
        if not synthetic_tools_enabled or sid not in state["streams"]:
            raise HTTPException(404, "unknown stream")
        _stop(sid, who["sub"])
        return {"stream_id": sid, "state": "stopped"}

    @app.post("/v2/dev/degradation/{sid}")
    async def simulate_tier(sid: str, m: TierSim, who=Depends(principal("admin"))):
        if not synthetic_tools_enabled:
            raise HTTPException(404, "development-only endpoint")
        if sid not in state["streams"]:
            raise HTTPException(404, "unknown stream")
        state["sim"][sid] = m.model_dump()
        return {"ok": True}

    @app.websocket("/v2/streams/{sid}/gaze")
    async def ws_gaze(ws: WebSocket, sid: str):
        tok = credentials(ws, S.allow_query_token)
        try:
            claims = auth.verify(tok or "", "stream:read")
        except AuthUnavailable:
            await ws.close(code=1013)
            return
        except AuthError:
            await ws.close(code=4401)
            return
        if not synthetic_tools_enabled or sid not in state["streams"]:
            await ws.close(code=4404)
            return
        if len(hub.subs.get(sid, ())) >= 16:
            await ws.close(4429)
            return
        await ws.accept(
            subprotocol="sightline.v1"
            if "sightline.v1" in ws.headers.get("sec-websocket-protocol", "").replace(" ", "").split(",")
            else None
        )
        audit.append(claims["sub"], "ws.subscribe", {"stream_id": sid})
        q = hub.subscribe(sid)
        listener = asyncio.create_task(ws.receive())
        try:
            while not listener.done():
                try:
                    msg = await asyncio.wait_for(q.get(), 0.5)
                except asyncio.TimeoutError:
                    auth.verify(tok, "stream:read")
                    continue
                auth.verify(tok, "stream:read")
                cfg = state["streams"][sid]["cfg"]
                if msg is None or (
                    cfg.age_context_minor and not consents.is_valid(cfg.consent_ref_id, sid)
                ):
                    await ws.close(1000)
                    return
                await asyncio.wait_for(ws.send_text(msg), 5)
        except AuthUnavailable:
            await ws.close(1013)
        except AuthError:
            await ws.close(4401)
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
            pass
        finally:
            listener.cancel()
            hub.unsubscribe(sid, q)
            await asyncio.gather(listener, return_exceptions=True)

    # ------------------------------------------------------------------ privacy / audit
    @app.post("/v2/privacy/audit/prune")
    def prune_audit(who=Depends(principal("admin"))):
        removed = audit.prune()
        audit.append(who["sub"], "audit.prune", {"removed": removed})
        return {"removed": removed}

    @app.get("/v2/privacy/audit/verify")
    def audit_verify(head: str | None = None, count: int | None = None, who=Depends(principal("admin"))):
        r = audit.verify(head, count)
        return {
            "ok": r.ok,
            "entries": r.entries,
            "error": r.error,
            "broken_at_seq": r.broken_at_seq,
            "head": r.head,
        }

    @app.get("/v2/privacy/audit/export", response_class=PlainTextResponse)
    def audit_export(who=Depends(principal("admin"))):
        return audit.export()

    @app.get("/v2/privacy/attestation")
    def attestation(who=Depends(principal("stream:read"))):
        return {
            "privacy_mode": C.PRIVACY_MODE,
            "raw_frames_persisted": False,
            "alert_snapshots_enabled": False,
            "face_recognition": False,  # redline-ok: negative attestation
            "emotion_scoring": False,  # redline-ok: negative attestation
            "audit_retention_days": C.AUDIT_RETENTION_DAYS,
        }

    # ------------------------------------------------------------------ webhooks
    @app.post("/v2/webhooks", status_code=201)
    async def add_webhook(w: WebhookIn, who=Depends(principal("admin"))):
        try:
            url = urlsplit(w.url)
            if (
                url.scheme != "https"
                or not url.hostname
                or url.hostname not in S.webhook_hosts
                or url.port not in (443, None)
                or url.username is not None
                or url.fragment
                or "\\" in w.url
                or not w.url.isascii()
                or any(ord(c) <= 32 for c in w.url)
            ):
                raise ValueError
        except ValueError:
            raise HTTPException(422, "use an administrator-approved HTTPS host on port 443")
        if len(state["webhook_urls"]) >= 16 or w.url in state["webhook_urls"]:
            raise HTTPException(409, "duplicate destination or registration limit")
        audit.append(who["sub"], "webhook.register", {"url": w.url})
        state["webhook_urls"].append(w.url)
        return {"ok": True}

    @app.post("/v2/webhooks/rotate")
    def rotate_secret(who=Depends(principal("admin"))):
        new = "whsec_" + uuid.uuid4().hex
        audit.append(who["sub"], "webhook.rotate", {})
        secrets.rotate(new)
        return {"secret": new, "previous_still_valid_until_retired": True}

    @app.post("/v2/webhooks/retire")
    def retire_secret(who=Depends(principal("admin"))):
        audit.append(who["sub"], "webhook.retire_previous", {})
        secrets.retire_previous()
        return {"previous_still_valid_until_retired": False}

    @app.post("/v2/webhooks/test")
    def test_bench(event: dict, who=Depends(principal("admin"))):
        body = json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
        sig = wh.sign(body, secrets.current)
        return {"X-SightLine-Signature": sig, "verifies": wh.verify(body, sig, secrets.active())}

    # ------------------------------------------------------------------ batch (in-memory only)
    def run_batch(jid, spec):
        scene = AttentionScene(stream_id=jid, seed=spec.seed, n_targets=spec.targets)
        pipe = SightLinePipeline(
            jid, scene.K, (1920, 1080), gate_stream_activation(jid, False, None, consents)
        )
        return [pipe.process(f) for f in scene.frames()]

    @app.post("/v2/batch/jobs", status_code=202)
    async def batch_submit(request: Request, who=Depends(principal("stream:write"))):
        content_type = request.headers.get("content-type", "").split(";")[0]
        if batch_slots.locked():
            raise HTTPException(429, "batch workers busy")
        jid = "job_" + uuid.uuid4().hex
        async with batch_slots:
            if content_type == "video/mp4" and S.enable_video_batch:
                if request.headers.get("x-sightline-adult-notice") != "confirmed":
                    raise HTTPException(403, "Confirmed adult notice required")

                def active():
                    try:
                        return who["exp"] > time.time() and not auth.is_revoked(who["jti"])
                    except AuthUnavailable:
                        return False

                source = "mp4_direction"
                audit.append(who["sub"], "batch.decode", {"job": jid})
                try:
                    frames = await asyncio.to_thread(
                        sample_clip, await request.body(), webcam_detector, active
                    )
                    if not active():
                        raise PermissionError
                except PermissionError:
                    raise HTTPException(401, "Session ended")
                except TimeoutError:
                    raise HTTPException(408, "Clip processing timed out")
                except ValueError as exc:
                    raise HTTPException(422, str(exc))
            elif content_type == "application/json":
                if is_production:
                    raise HTTPException(503, "synthetic batch jobs are disabled in production")
                if not synthetic_tools_enabled:
                    raise HTTPException(404, "synthetic batch tools are disabled")
                try:
                    spec = BatchSpec.model_validate_json(await request.body())
                except ValidationError:
                    raise HTTPException(
                        422, "specify synthetic source, 1-8 targets and a nonnegative 32-bit seed"
                    )
                source = "synthetic"
                frames = await asyncio.to_thread(run_batch, jid, spec)
            else:
                raise HTTPException(501, "Use browser playback, or enable the optional MP4 decoder")
        jobs = state["jobs"]
        if len(jobs) >= 16:
            del jobs[next(iter(jobs))]
        audit.append(who["sub"], "batch.submit", {"job": jid, "source": source})
        jobs[jid] = {"owner": who["sub"], "source": source, "frames": frames}
        asyncio.get_running_loop().call_later(300, jobs.pop, jid, None)
        return {"job_id": jid, "status": "done", "source": source, "expires_in_s": 300}

    @app.get("/v2/batch/jobs/{jid}")
    async def batch_get(jid: str, who=Depends(principal("stream:read"))):
        job = state["jobs"].get(jid)
        if not job or (job["owner"] != who["sub"] and "admin" not in who["scopes"]):
            raise HTTPException(404, "unknown job")
        return {
            "job_id": jid,
            "source": job["source"],
            "status": "done",
            "frames": len(job["frames"]),
            "results": job["frames"],
        }

    @app.delete("/v2/batch/jobs/{jid}")
    async def batch_delete(jid: str, who=Depends(principal("stream:write"))):
        job = state["jobs"].get(jid)
        if not job or (job["owner"] != who["sub"] and "admin" not in who["scopes"]):
            raise HTTPException(404, "unknown job")
        del state["jobs"][jid]
        audit.append(who["sub"], "batch.purge", {"job": jid})
        return {"deleted": True}

    from ..shelf.fieldwork import install_fieldwork
    install_fieldwork(app, S.shelf_database_url, principal, require_shelf_role)

    @app.get("/v2/shelf/browser-runtime/status")
    def shelf_browser_runtime_status():
        if not S.browser_runtime_manifest_path:
            return {
                "available": False,
                "reason": "No cleared browser/WASM runtime manifest is configured",
                "runtime_type": None,
                "model_id": None,
                "model_version": None,
            }
        try:
            manifest, _ = validate_browser_runtime(S.browser_runtime_manifest_path)
        except BrowserRuntimeError as exc:
            return {
                "available": False,
                "reason": str(exc),
                "runtime_type": None,
                "model_id": None,
                "model_version": None,
            }
        return {
            "available": True,
            "reason": "Cleared browser/WASM runtime verified",
            "runtime_type": manifest.runtime_type,
            "model_id": manifest.model_id,
            "model_version": manifest.model_version,
        }

    @app.get("/shelf/participant")
    def shelf_participant_page():
        return FileResponse(DASH / "shelf-participant.html")

    @app.get("/shelf")
    def shelf_operator_page():
        return FileResponse(DASH / "shelf.html")

    @app.get("/overlay")
    def obs_overlay(request: Request):
        if is_production or not local_request(request.client):
            raise HTTPException(404, "OBS overlay is available only on the local development server")
        return FileResponse(
            DASH / "overlay.html",
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
        )

    @app.get("/")
    def index():
        return FileResponse(DASH / "index.html")

    if DASH.exists():
        app.mount("/static", StaticFiles(directory=str(DASH)), name="static")
    return app
