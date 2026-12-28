"""Single-subject browser input. No image data in results, logs or job storage."""

import asyncio
import logging
import struct
import time

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from ..perception.board import BoardCapture
from ..perception.activity import ActivityTracker
from ..perception.scene_session import SceneSession
from .auth import AuthError, AuthUnavailable

log = logging.getLogger(__name__)


def credentials(ws, allow_query=False):
    header = ws.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:]
    for protocol in ws.headers.get("sec-websocket-protocol", "").split(","):
        protocol = protocol.strip()
        if protocol.startswith("bearer."):
            return protocol[7:]
    if allow_query:
        return ws.query_params.get("token", "")
    return ""


def decode_frame(data):
    # Fixed-length RGBA input bounds allocations before any native decoder runs.
    if not data or len(data) < 4:
        raise ValueError("missing frame")
    width, height = struct.unpack_from(">HH", data)
    if not (32 <= width <= 640 and 32 <= height <= 480 and len(data) == 4 + width * height * 4):
        raise ValueError("bad dimensions or payload length")
    rgba = np.frombuffer(data, dtype=np.uint8, offset=4).reshape(height, width, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def install_live(app, auth, audit, state, detector, enabled):
    slots = asyncio.Semaphore(2)
    state["live_sessions"] = 0
    state["live_frames"] = 0

    @app.websocket("/v2/live/gaze")
    async def live(ws: WebSocket):
        token = credentials(ws)
        try:
            actor = auth.verify(token, "stream:write")["sub"]
            auth.verify(token, "stream:read")
        except AuthUnavailable:
            await ws.close(1013)
            return
        except AuthError:
            await ws.close(4401)
            return
        if not enabled or slots.locked():
            await ws.close(4429 if enabled else 4403)
            return
        async with slots:
            protocols = [v.strip() for v in ws.headers.get("sec-websocket-protocol", "").split(",")]
            await ws.accept(subprotocol="sightline.v1" if "sightline.v1" in protocols else None)
            active = False
            seq = 0
            activity = ActivityTracker()
            try:
                setup = await asyncio.wait_for(ws.receive_json(), 10)
                analysis = setup.get("analysis", "direction") if isinstance(setup, dict) else None
                use_scene = analysis in ("scene", "calibrated")
                if (
                    not isinstance(setup, dict)
                    or not {"source", "adult_notice"}
                    <= set(setup)
                    <= {"source", "adult_notice", "analysis", "eye_detail"}
                    or ("eye_detail" in setup and (
                        use_scene or not isinstance(setup["eye_detail"], bool)
                        or (setup["eye_detail"] and not getattr(detector, "iris_enabled", False))
                    ))
                    or analysis not in ("direction", "scene", "calibrated")
                    or (use_scene and "scene" not in state)
                    or (analysis == "calibrated" and setup.get("source") != "camera")
                    or setup["source"] not in ("camera", "video")
                    or setup["adult_notice"] is not True
                ):
                    await ws.close(4403)
                    return
                auth.verify(token, "stream:write")
                board = BoardCapture() if analysis == "calibrated" else None
                scene = SceneSession(state["scene"], detector) if analysis == "scene" else None
                detail = not use_scene and setup.get("eye_detail", getattr(detector, "iris_enabled", False))
                audit.append(actor, "live.start", setup)
                active = True
                state["live_sessions"] += 1
                await asyncio.to_thread(detector.prepare)
                await ws.send_json(
                    {
                        "ready": True,
                        "eye_detail": detail,
                        "mode": analysis if use_scene else detector.mode,
                        "device": "Scene CPU" if use_scene else getattr(detector, "device", None),
                    }
                )
                next_check = 0.0
                while True:
                    message = await asyncio.wait_for(ws.receive(), 15)
                    if message["type"] == "websocket.disconnect":
                        break
                    auth.verify(token, "stream:write")
                    start = time.perf_counter()
                    if time.monotonic() >= next_check:
                        if not await asyncio.to_thread(audit.ready):
                            await ws.close(1011)
                            return
                        next_check = time.monotonic() + 1
                    frame = decode_frame(message.get("bytes"))
                    del message
                    height, width = frame.shape[:2]
                    extra = {}
                    if board is not None:
                        progress = await asyncio.to_thread(board.update, frame)
                        extra["board"] = progress
                        faces = []
                        if board.result:
                            audit.append(
                                actor,
                                "scene.calibrated",
                                {"views": progress["views"], "rms": progress["error_px"]},
                            )
                            scene = SceneSession(state["scene"], detector, board.result)
                            board = None
                    elif scene:
                        result = await asyncio.to_thread(scene.process, frame, seq + 1)
                        faces = result.pop("faces")
                        extra["scene"] = result
                    elif not detail and getattr(detector, "iris_enabled", False):
                        faces = await asyncio.to_thread(detector.detect, frame, eye_detail=False)
                    else:
                        faces = await asyncio.to_thread(detector.detect, frame)
                    activity_labels = (
                        activity.update(faces, int(time.monotonic() * 1000)) if not use_scene else []
                    )
                    del frame
                    auth.verify(token, "stream:read")
                    elapsed = round((time.perf_counter() - start) * 1000, 2)
                    seq += 1
                    state["live_frames"] += 1
                    state["live_lat"].append(elapsed)
                    await asyncio.wait_for(
                        ws.send_json(
                            {
                                "schema_version": "sightline.live.v1",
                                "source": setup["source"],
                                "mode": analysis if use_scene else detector.mode,
                                "frame_seq": seq,
                                "timestamp_ms": int(time.time() * 1000),
                                "processing_ms": elapsed,
                                "frame_size_px": [width, height],
                                "faces": faces,
                                "activity": activity_labels,
                                **extra,
                            }
                        ),
                        5,
                    )
            except WebSocketDisconnect:
                pass
            except AuthUnavailable:
                await ws.close(1013)
            except AuthError:
                await ws.close(4401)
            except (ValueError, KeyError):
                await ws.close(4400)
            except asyncio.TimeoutError:
                await ws.close(4408)
            except Exception:
                log.error("Live session unavailable")
                await ws.close(1011)
            finally:
                if active:
                    state["live_sessions"] -= 1
                    try:
                        audit.append(actor, "live.stop", {"frames": seq})
                    except OSError:
                        log.error("Live session closed with audit storage unavailable")
