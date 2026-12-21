"""SightLine reference API server (PRD Sec 12): WS telemetry + REST control/privacy/batch/webhook endpoints.
Run behind TLS 1.3 (uvicorn --ssl-*, or an ingress); mTLS is an Enterprise-tier ingress concern."""
from __future__ import annotations
import asyncio, json, time, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .auth import Authenticator, AuthError
from .. import constants as C
from ..core.calibration import calibrate_intrinsics
from ..core.degradation import DegradationGovernor
from ..pipeline.engine import SightLinePipeline
from ..pipeline.scenarios import AttentionScene
from ..perception.gaze_calibration import fit_gaze_calibration
from ..perception.openvino_gaze import (
    OpenVINOGazeEstimator,
    model_assets_available,
)
from ..perception.webcam import LocalWebcam, WebcamFaceDetector, WebcamUnavailable
from ..privacy import webhooks as wh
from ..privacy.audit import AuditLog, verify_chain
from ..privacy.consent import ConsentError, ConsentStore, gate_stream_activation

DASH = Path(__file__).resolve().parent.parent / "dashboard"


class StreamCreate(BaseModel):
    stream_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    age_context_minor: bool = False
    consent_ref_id: str | None = None
    source: Literal["synthetic"] = "synthetic"


class CalibrationIn(BaseModel):
    stream_id: str
    image_size: tuple[int, int]
    obj_points: list[list[list[float]]] | None = None
    img_points: list[list[list[float]]] | None = None
    K: list[list[float]] | None = None
    D: list[float] | None = None
    reproj_error_px: float | None = None      # precomputed (e.g. by the on-device wizard)


class ConsentIn(BaseModel):
    ref_id: str
    stream_id: str
    expires_at: float | None = None


class WebhookIn(BaseModel):
    url: str


class GazeCalibrationPoint(BaseModel):
    yaw_deg: float
    pitch_deg: float
    target_x: float = Field(ge=0.0, le=1.0)
    target_y: float = Field(ge=0.0, le=1.0)


class GazeCalibrationIn(BaseModel):
    points: list[GazeCalibrationPoint]


class TierSim(BaseModel):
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
                    q.get_nowait(); self.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)


class Settings(BaseModel):
    jwt_secret: str = Field(min_length=32)
    audit_path: str
    webhook_secret: str = Field(min_length=32)
    environment: Literal["development", "production"] = "development"
    allow_query_token: bool = False
    frame_interval_s: float = 1 / 30
    loop_scene: bool = True
    openvino_model_dir: str | None = None


def create_app(settings: Settings | None = None, post_fn=None) -> FastAPI:
    if settings is None:
        raise ValueError("explicit Settings are required; do not use insecure implicit secrets")
    S = settings
    is_production = S.environment == "production"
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
    state: dict = {"streams": {}, "webhook_urls": [], "jobs": {}, "tasks": {}, "sim": {}, "lat": []}
    state["webcam"] = LocalWebcam(webcam_detector)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await asyncio.to_thread(state["webcam"].stop)

    app = FastAPI(
        title="SightLine API",
        version="2.0",
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
        lifespan=lifespan,
    )
    app.state.ctx = dict(auth=auth, audit=audit, consents=consents, hub=hub, secrets=secrets, state=state, S=S)

    def _post(url, body, headers):
        if post_fn:
            return post_fn(url, body, headers)
        import httpx
        return httpx.post(url, content=body, headers=headers, timeout=5).status_code

    def fire(event: dict):
        for url in state["webhook_urls"]:
            wh.deliver(url, event, secrets.current, _post, retries=3)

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

    @app.get("/v2/system/health", dependencies=[Depends(principal("stream:read"))])
    def system_health():
        lat = state["lat"][-300:]
        p = lambda q: float(np.percentile(lat, q)) if lat else None
        return {"frames_sampled": len(lat), "latency_p50_ms": p(50), "latency_p95_ms": p(95), "dropped_ws_frames": hub.dropped,
                "streams": {k: {"state": v["state"], "tier": f"L{v['gov'].tier}"} for k, v in state["streams"].items()}}

    @app.get("/v2/system/capabilities", dependencies=[Depends(principal("stream:read"))])
    def system_capabilities():
        webcam_gaze = state["webcam"].gaze_enabled
        return {
            "environment": S.environment,
            "production_ready": False,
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
                "status": "experimental_gaze" if webcam_gaze else "face_presence_only",
                "gaze_estimation": webcam_gaze,
                "model": state["webcam"].model_name,
                "inference_device": state["webcam"].inference_device,
                "max_frame_size_px": [640, 480],
            },
        }

    @app.post("/v2/webcam/start")
    async def start_webcam(who=Depends(principal("stream:write"))):
        try:
            started = await asyncio.to_thread(state["webcam"].start)
        except WebcamUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if started:
            audit.append(who["sub"], "webcam.start", {"mode": state["webcam"].mode})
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
        points = [
            (point.yaw_deg, point.pitch_deg, point.target_x, point.target_y)
            for point in c.points
        ]
        try:
            calibration = fit_gaze_calibration(points)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        audit.append(who["sub"], "webcam.gaze_calibration", {"points": len(points)})
        return calibration.to_dict()

    @app.post("/v2/webcam/stop")
    async def stop_webcam(who=Depends(principal("stream:write"))):
        was_running = state["webcam"].is_running
        try:
            await asyncio.to_thread(state["webcam"].stop)
        except WebcamUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if was_running:
            audit.append(who["sub"], "webcam.stop", {})
        return {"state": "stopped"}

    @app.get("/v2/webcam/frame")
    def webcam_frame(who=Depends(principal("stream:read"))):
        frame = state["webcam"].latest_frame()
        if frame is None:
            if state["webcam"].last_error:
                raise HTTPException(503, state["webcam"].last_error)
            raise HTTPException(409, "start webcam capture before requesting frames")
        return JSONResponse(frame, headers={"Cache-Control": "no-store"})



    # ------------------------------------------------------------------ consent / calibration
    @app.post("/v2/consent", status_code=201)
    def register_consent(c: ConsentIn, who=Depends(principal("admin"))):
        try:
            consents.register(c.ref_id, c.stream_id, c.expires_at)
        except ConsentError as e:
            raise HTTPException(422, str(e))
        audit.append(who["sub"], "consent.register", {"ref_id": c.ref_id, "stream_id": c.stream_id})
        return {"ok": True}

    @app.delete("/v2/consent/{ref_id}")
    def revoke_consent(ref_id: str, who=Depends(principal("admin"))):
        consents.revoke(ref_id)
        audit.append(who["sub"], "consent.revoke", {"ref_id": ref_id})
        for sid, st in state["streams"].items():           # revoked consent stops a running minor stream
            if st["cfg"].consent_ref_id == ref_id and st["state"] == "running":
                _stop(sid, who["sub"], "consent_revoked")
        return {"ok": True}

    @app.post("/v2/calibration")
    def upload_calibration(c: CalibrationIn, who=Depends(principal("stream:write"))):
        if c.obj_points and c.img_points:
            try:
                res = calibrate_intrinsics([np.array(o) for o in c.obj_points], [np.array(i) for i in c.img_points], tuple(c.image_size))
            except ValueError as e:
                raise HTTPException(422, str(e))
            body = res.to_json()
        elif c.K is not None and c.reproj_error_px is not None:
            if is_production:
                raise HTTPException(422, "production calibration requires observed board correspondences")
            body = {"K": c.K, "D": c.D or [0.0] * 5, "reproj_error_px": c.reproj_error_px, "image_size": list(c.image_size),
                    "unlocks_stream": c.reproj_error_px < C.GATE_REPROJ_ERROR_PX}
        else:
            raise HTTPException(422, "provide correspondences, or K + reproj_error_px")
        state.setdefault("calib", {})[c.stream_id] = body
        audit.append(who["sub"], "calibration.upload", {"stream_id": c.stream_id, "reproj_error_px": body["reproj_error_px"], "unlocked": body["unlocks_stream"]})
        return body

    # ------------------------------------------------------------------ streams
    @app.post("/v2/streams", status_code=201)
    def create_stream(cfg: StreamCreate, who=Depends(principal("stream:write"))):
        if is_production:
            raise HTTPException(503, "real gaze inference is not configured; synthetic streams are disabled in production")
        if cfg.stream_id in state["streams"]:
            raise HTTPException(409, "stream exists")
        state["streams"][cfg.stream_id] = {"cfg": cfg, "state": "stopped", "gov": DegradationGovernor(
            on_transition=lambda e, sid=cfg.stream_id: audit.append("system", "degradation.transition", {**e, "stream_id": sid}),
            on_sustained_alert=lambda e, sid=cfg.stream_id: fire({**e, "stream_id": sid}))}
        audit.append(who["sub"], "stream.create", {"stream_id": cfg.stream_id, "minor": cfg.age_context_minor})
        return {"stream_id": cfg.stream_id, "source": cfg.source, "mode": "synthetic_demo"}

    async def _run(sid: str):
        st = state["streams"][sid]
        scene_seed = 0
        try:
            ctx = st["consent_ctx"]
            while st["state"] == "running":
                scene = AttentionScene(stream_id=sid, seed=scene_seed, blink_every_s=2.0)
                pipe = st.setdefault("pipe", None) or SightLinePipeline(sid, scene.K, (1920, 1080), ctx, st["gov"], on_event=fire)
                st["pipe"] = pipe
                t_off = st.get("t_off", 0.0)
                for f in scene.frames():
                    if st["state"] != "running":
                        break
                    f.timestamp_ms += t_off; f.frame_seq += st.get("seq_off", 0)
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
            if st["state"] == "running":
                st["state"] = "stopped"

    def _stop(sid: str, actor: str, why: str = "operator"):
        st = state["streams"][sid]
        st["state"] = "stopped"
        t = state["tasks"].pop(sid, None)
        if t:
            t.cancel()
        audit.append(actor, "stream.stop", {"stream_id": sid, "reason": why})

    @app.post("/v2/streams/{sid}/start")
    async def start_stream(sid: str, who=Depends(principal("stream:write"))):
        if is_production:
            raise HTTPException(503, "real gaze inference is not configured; stream execution is unavailable")
        st = state["streams"].get(sid)
        if not st:
            raise HTTPException(404, "unknown stream")
        cal = state.get("calib", {}).get(sid)
        if not cal or not cal["unlocks_stream"]:
            audit.append(who["sub"], "stream.start.denied", {"stream_id": sid, "why": "calibration"})
            raise HTTPException(409, f"calibration gate: reprojection error must be < {C.GATE_REPROJ_ERROR_PX} px")
        try:
            st["consent_ctx"] = gate_stream_activation(sid, st["cfg"].age_context_minor, st["cfg"].consent_ref_id, consents)
        except ConsentError as e:
            audit.append(who["sub"], "stream.start.denied", {"stream_id": sid, "why": "consent"})
            raise HTTPException(403, str(e))
        if st["state"] != "running":
            st["state"] = "running"
            state["tasks"][sid] = asyncio.create_task(_run(sid))
            audit.append(who["sub"], "stream.start", {"stream_id": sid})
        return {"stream_id": sid, "state": "running"}

    @app.post("/v2/streams/{sid}/stop")
    def stop_stream(sid: str, who=Depends(principal("stream:write"))):
        if sid not in state["streams"]:
            raise HTTPException(404, "unknown stream")
        _stop(sid, who["sub"])
        return {"stream_id": sid, "state": "stopped"}

    @app.post("/v2/dev/degradation/{sid}")
    def simulate_tier(sid: str, m: TierSim, who=Depends(principal("admin"))):
        if is_production:
            raise HTTPException(404, "development-only endpoint")
        state["sim"][sid] = m.model_dump()
        return {"ok": True}

    @app.websocket("/v2/streams/{sid}/gaze")
    async def ws_gaze(ws: WebSocket, sid: str):
        tok = None
        h = ws.headers.get("authorization", "")
        if h.lower().startswith("bearer "):
            tok = h.split(" ", 1)[1]
        for proto in (ws.headers.get("sec-websocket-protocol") or "").split(","):
            if proto.strip().startswith("bearer."):
                tok = proto.strip()[7:]                       # browser SDK path: tokens ride the subprotocol, not the URL
        if tok is None and S.allow_query_token:
            tok = ws.query_params.get("token")
        try:
            claims = auth.verify(tok or "", "stream:read")
        except AuthError:
            await ws.close(code=4401); return
        if sid not in state["streams"]:
            await ws.close(code=4404); return
        sub = next((p.strip() for p in (ws.headers.get("sec-websocket-protocol") or "").split(",") if p.strip().startswith("bearer.")), None)
        await ws.accept(subprotocol=sub)
        q = hub.subscribe(sid)
        audit.append(claims["sub"], "ws.subscribe", {"stream_id": sid})
        try:
            while True:
                await ws.send_text(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.unsubscribe(sid, q)

    # ------------------------------------------------------------------ privacy / audit
    @app.get("/v2/privacy/audit/verify")
    def audit_verify(head: str | None = None, count: int | None = None, who=Depends(principal("admin"))):
        r = verify_chain(S.audit_path, head, count)
        return {"ok": r.ok, "entries": r.entries, "error": r.error, "broken_at_seq": r.broken_at_seq, "head": r.head}

    @app.get("/v2/privacy/audit/export", response_class=PlainTextResponse)
    def audit_export(who=Depends(principal("admin"))):
        return Path(S.audit_path).read_text() if Path(S.audit_path).exists() else ""

    @app.get("/v2/privacy/attestation")
    def attestation(who=Depends(principal("stream:read"))):
        return {"privacy_mode": C.PRIVACY_MODE, "raw_frames_persisted": False, "alert_snapshots_enabled": False,
                "face_recognition": False, "emotion_scoring": False, "audit_retention_days": C.AUDIT_RETENTION_DAYS}  # redline-ok: negative attestation

    # ------------------------------------------------------------------ webhooks
    @app.post("/v2/webhooks", status_code=201)
    def add_webhook(w: WebhookIn, who=Depends(principal("admin"))):
        if not w.url.startswith("https://"):
            raise HTTPException(422, "webhook URL must be https")
        state["webhook_urls"].append(w.url)
        audit.append(who["sub"], "webhook.register", {"url": w.url})
        return {"ok": True}

    @app.post("/v2/webhooks/rotate")
    def rotate_secret(who=Depends(principal("admin"))):
        new = "whsec_" + uuid.uuid4().hex
        secrets.rotate(new)
        audit.append(who["sub"], "webhook.rotate", {})
        return {"secret": new, "previous_still_valid_until_retired": True}

    @app.post("/v2/webhooks/test")
    def test_bench(event: dict, who=Depends(principal("admin"))):
        body = json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
        sig = wh.sign(body, secrets.current)
        return {"X-SightLine-Signature": sig, "verifies": wh.verify(body, sig, secrets.active())}

    # ------------------------------------------------------------------ batch (in-memory only)
    @app.post("/v2/batch/jobs", status_code=202)
    async def batch_submit(request: Request, who=Depends(principal("stream:write"))):
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("application/json"):
            spec = await request.json()
            if spec.get("source") != "synthetic":
                raise HTTPException(422, "JSON jobs support source='synthetic' only")
            if is_production:
                raise HTTPException(503, "synthetic batch jobs are disabled in production")
            jid = "job_" + uuid.uuid4().hex[:10]
            scene = AttentionScene(stream_id=jid, seed=int(spec.get("seed", 0)), n_targets=int(spec.get("targets", 3)))
            pipe = SightLinePipeline(jid, scene.K, (1920, 1080), {"policy_tag": "dpdp_adult_notice", "consent_ref_id": None, "age_context_minor": False})
            state["jobs"][jid] = {"status": "done", "frames": [pipe.process(f) for f in scene.frames()]}
            audit.append(who["sub"], "batch.submit", {"job": jid, "source": "synthetic"})
            return {"job_id": jid, "status": "done"}
        # Real video decode needs NVDEC/PyAV + in-RAM-only buffers (FR-01/FR-18). Refuse instead of writing temp files.
        raise HTTPException(501, "video batch decode not implemented in the reference server (must stay RAM-only; see docs/STATUS.md)")

    @app.get("/v2/batch/jobs/{jid}")
    def batch_get(jid: str, who=Depends(principal("stream:read"))):
        j = state["jobs"].get(jid)
        if not j:
            raise HTTPException(404, "unknown job")
        return {"job_id": jid, "status": j["status"], "frames": len(j["frames"]), "results": j["frames"]}

    @app.get("/")
    def index():
        return FileResponse(DASH / "index.html")

    if DASH.exists():
        app.mount("/static", StaticFiles(directory=str(DASH)), name="static")
    return app
