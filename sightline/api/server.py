"""SightLine reference API server (PRD Sec 12): WS telemetry + REST control/privacy/batch/webhook endpoints.
Run behind TLS 1.3 (uvicorn --ssl-*, or an ingress); mTLS is an Enterprise-tier ingress concern."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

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
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import constants as C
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
from .auth import Authenticator, AuthError
from .live import credentials, install_live

DASH = Path(__file__).resolve().parent.parent / "dashboard"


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


class GazeCalibrationPoint(Payload):
    yaw_deg: float
    pitch_deg: float
    target_x: float = Field(ge=0.0, le=1.0)
    target_y: float = Field(ge=0.0, le=1.0)


class GazeCalibrationIn(Payload):
    points: list[GazeCalibrationPoint] = Field(max_length=100)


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
    webhook_secret: str = Field(min_length=32, repr=False)
    environment: Literal["development", "production"] = "development"
    allow_query_token: bool = False
    enable_live: bool = False
    webhook_hosts: tuple[str, ...] = ()
    frame_interval_s: float = Field(default=1 / 30, gt=0)
    loop_scene: bool = True
    openvino_model_dir: str | None = None
    scene_dir: str | None = None
    scene_eye: Literal["intel", "capstare", "l2cs-net"] = "intel"
    enable_video_batch: bool = False


def create_app(settings: Settings | None = None, post_fn=None) -> FastAPI:
    if settings is None:
        raise ValueError("explicit Settings are required; do not use insecure implicit secrets")
    S = settings
    is_production = S.environment == "production"
    if is_production and (S.allow_query_token or S.jwt_secret == S.webhook_secret):
        raise ValueError("production requires separate secrets and header-based authentication")
    if is_production and S.enable_live and not S.openvino_model_dir:
        raise ValueError("live inference requires a configured model directory in production")
    if S.scene_dir and (not S.openvino_model_dir or (is_production and not S.enable_live)):
        raise ValueError("Scene mode requires live inference and the OpenVINO eye bundle")
    if not S.scene_dir and S.scene_eye != "intel":
        raise ValueError("Additional eye providers require a scene bundle")
    auth = Authenticator(S.jwt_secret)
    audit = AuditLog(S.audit_path)
    consents = ConsentStore()
    hub = Hub()
    secrets = wh.SecretRing(S.webhook_secret)
    if S.openvino_model_dir:
        if not model_assets_available(S.openvino_model_dir):
            raise ValueError(f"No complete OpenVINO gaze model bundle at {S.openvino_model_dir}")
        webcam_detector = OpenVINOGazeEstimator(S.openvino_model_dir)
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
        "calib": {},
        "delivery_failures": 0,
    }
    state["webcam"] = LocalWebcam(webcam_detector)

    live_enabled = not is_production or S.enable_live
    if S.enable_video_batch:
        import importlib.util

        if not S.openvino_model_dir or not live_enabled or not importlib.util.find_spec("av"):
            raise ValueError("Video batches need enabled live inference, OpenVINO models and PyAV")
    deliveries = asyncio.Queue(maxsize=128)
    batch_slots = asyncio.Semaphore(2)
    camera_lock = asyncio.Lock()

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
        if not audit.ready():
            raise RuntimeError("audit storage is not writable")
        if S.openvino_model_dir and live_enabled:
            await asyncio.to_thread(webcam_detector.prepare)
        if S.scene_dir:
            from ..perception.scene_models import SceneModels

            state["scene"] = await asyncio.to_thread(
                SceneModels, S.scene_dir, production=is_production, eye_provider=S.scene_eye
            )
        worker = asyncio.create_task(delivery_worker())
        try:
            yield
        finally:
            tasks = list(state["tasks"].values())
            for sid in list(state["tasks"]):
                _stop(sid, "system", "shutdown")
            worker.cancel()
            await asyncio.gather(worker, *tasks, return_exceptions=True)
            await asyncio.to_thread(state["webcam"].stop)

    app = FastAPI(
        title="SightLine API",
        version="2.2",
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
        lifespan=lifespan,
    )
    app.state.ctx = dict(
        auth=auth, audit=audit, consents=consents, hub=hub, secrets=secrets, state=state, S=S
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
            except AuthError as e:
                raise HTTPException(401 if "scope" not in str(e) else 403, str(e))

        return dep

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "schema_version": C.SCHEMA_VERSION}

    @app.get("/readyz")
    def readyz():
        if not audit.ready():
            raise HTTPException(503, "audit unavailable")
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
            "browser_input": {
                "enabled": live_enabled,
                "gaze": live_enabled and webcam_gaze,
                "sources": ["camera", "video"] if live_enabled else [],
            },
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
                "status": "synthetic_demo_only",
                "enabled": not is_production,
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
            calibration = fit_gaze_calibration(points)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        audit.append(who["sub"], "webcam.gaze_calibration", {"points": len(points)})
        return calibration.to_dict()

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
        if is_production:
            raise HTTPException(
                503, "synthetic streams disabled; use /v2/live/gaze for experimental direction"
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
        if is_production:
            raise HTTPException(
                503, "real gaze inference is not configured; stream execution is unavailable"
            )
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
        if sid not in state["streams"]:
            raise HTTPException(404, "unknown stream")
        _stop(sid, who["sub"])
        return {"stream_id": sid, "state": "stopped"}

    @app.post("/v2/dev/degradation/{sid}")
    async def simulate_tier(sid: str, m: TierSim, who=Depends(principal("admin"))):
        if is_production:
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
        except AuthError:
            await ws.close(code=4401)
            return
        if sid not in state["streams"]:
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
                    return who["exp"] > time.time() and who["jti"] not in auth.revoked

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

    @app.get("/")
    def index():
        return FileResponse(DASH / "index.html")

    if DASH.exists():
        app.mount("/static", StaticFiles(directory=str(DASH)), name="static")
    return app
