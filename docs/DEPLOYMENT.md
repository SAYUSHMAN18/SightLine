# Operating the SightLine pilot

## Scope

Run one instance with one Uvicorn worker and durable audit and authentication-state storage. Production JWT revocations persist in SQLite; camera sessions, pending deliveries and webhook settings remain in process memory and are cleared on restart. Production consent registration is disabled until a verifiable parental-consent provider is integrated; minor-context sessions therefore fail closed. The legacy synthetic stream, test-consent, manual-intrinsics and synthetic-batch tools are disabled in normal runtime and cannot be enabled in production. Their explicit `Settings.enable_synthetic_tools` opt-in is for automated tests only, not proof of consent or real camera behavior. This is still a single-host deployment, not a horizontally scaled service. Use a dedicated, access-controlled host. Do not use this build to make decisions about people or as a validated 3D attention system.

## Environment

| Setting | Purpose |
|---|---|
| SIGHTLINE_ENV | Use production outside local development. The Docker image sets this automatically. |
| SIGHTLINE_JWT_SECRET | A distinct random secret of at least 32 characters from your secret manager. |
| SIGHTLINE_WEBHOOK_SECRET | A separate random secret of at least 32 characters. |
| SIGHTLINE_AUDIT | Durable audit file path. Compose mounts the audit volume at /var/lib/sightline. |
| SIGHTLINE_AUTH_STATE | Durable SQLite file for token revocations. Production defaults beside the audit file; Compose uses /var/lib/sightline/auth-state.sqlite3. Keep it on the same durable local volume across restarts. |
| SIGHTLINE_ENABLE_LIVE | Set to 1 to opt into experimental single-subject inference in production. Default is 0. |
| SIGHTLINE_OPENVINO_MODEL_DIR | Path visible to Python. A complete verified bundle is required for production inference. |
| SIGHTLINE_CONTAINER_MODELS | For Compose, set to /models to point Python at the read-only host models/openvino directory. |
| SIGHTLINE_OPENVINO_DEVICE | CPU or GPU. The Compose profile uses CPU. |
| SIGHTLINE_MODEL_CACHE | Writable location for compiled models only. The container uses temporary storage. |
| SIGHTLINE_WEBHOOK_HOSTS | Comma-separated exact, trusted HTTPS hostnames. Empty disables registration. Restrict egress to the required destinations independently. |

Use a secret manager or isolated operator shell to populate environment variables. Never put them in the repository or a downloadable frontend file. The following example assumes both secrets are already available to the shell.

```powershell
$env:SIGHTLINE_ENABLE_LIVE = "1"
$env:SIGHTLINE_CONTAINER_MODELS = "/models"
docker compose config --quiet
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/readyz
```

For control-plane-only mode, omit both optional settings. Compose binds only to loopback. Place a trusted TLS ingress in front of the application for remote access. Require HTTPS and WSS, enforce allowed hosts and origins, and forward the WebSocket upgrade and Sec-WebSocket-Protocol headers. Exclude credentials, WebSocket subprotocols, request bodies and image payloads from all logs and tracing. Enforce connection and request-rate limits at ingress. Disable proxy buffering of media and do not expose the Uvicorn port publicly. Verify OS swap, crash dumps, proxy behavior, storage and retention on the deployment host before making any zero-retention claim.

Run the following in a private shell with access to the signing secret. Production never prints a token at startup.

```sh
python -m scripts.issue_token operator-01 --role operator --minutes 15
```

Viewer grants read access, operator adds stream management, and admin adds audit and configuration controls. The console requires read access. Camera/video sessions require both read and write. Treat printed tokens as credentials. Access is service-wide within a role. Admins can revoke a still-valid token with `POST /v2/auth/revoke` and JSON `{"token":"<token>"}`; the server stores only a SHA-256 digest of its token ID and expiry, and audits only the digest. Send this credential-bearing request only over HTTPS. Revocations survive restart when the SQLite state file is retained. This single-tenant pilot does not provide enterprise SSO or cross-host revocation coordination.

Keep the authentication-state database on a durable local filesystem, not a network share. For a consistent backup, stop the service before copying the SQLite file; preserve it across image upgrades and restore it together with the deployment configuration. Do not run multiple application replicas against this pilot state.

## Transport and optional inference

The launcher uses local HTTP. For direct HTTPS set SIGHTLINE_TLS_CERT and SIGHTLINE_TLS_KEY to the server chain and private key files. The minimum is TLS 1.3. For mutual TLS, also provide SIGHTLINE_CLIENT_CA. The server then requires a certificate chaining to this CA on every connection, including probes. Authentication still requires a token. Use a separate protected key directory. Certificates and keys are excluded from the package.

The alternative for non-loopback production binds is a private network behind a trusted TLS proxy with SIGHTLINE_BEHIND_TLS_PROXY=1. Compose uses this arrangement and expects a separately configured ingress. This flag makes an operator assertion only. It does not start or validate a proxy. The supplied container runs the base dependencies and HTTP health check. Direct TLS requires a matching HTTPS probe.

The Windows scene launcher uses SIGHTLINE_SCENE_DIR and SIGHTLINE_SCENE_EYE=intel. Keep the model directory read-only at runtime, outside the code tree. Do not enable scene inference in production. The model loader rejects unreviewed assets. The alternative eye adapters accept only hash-pinned, reviewed exports and are unverified against trained weights. Their input and output contracts are in sightline/perception/eye_exports.py.

### Optional MP4 jobs

Install PyAV 16.1.0 alongside the base requirements and set SIGHTLINE_ENABLE_VIDEO_BATCH=1 with live inference and a complete OpenVINO bundle. Restrict this endpoint to trusted inputs and isolate the native decoder before exposing it to external media. The default Compose image omits this feature.

POST a raw MP4 body to /v2/batch/jobs with a write-capable bearer token, Content-Length, Content-Type video/mp4 and X-SightLine-Adult-Notice set to confirmed. Use one H.264, HEVC or MPEG-4 video stream smaller than or equal to 16 MiB and under 30 seconds. Decoding is limited to 900 frames, 120 fps and 2,073,600 pixels per frame. The server samples direction up to once per second and returns a job ID after processing. The owner or an admin can GET or DELETE /v2/batch/jobs/{job_id} with the respective scopes. The service retains up to 16 results in memory for at most five minutes in normal operation. Rate limit uploads and disable all request buffering to disk at ingress.

## Service checks

- GET /healthz reports liveness. GET /readyz checks audit and authentication-state storage after initialization. A ready control plane can have live input disabled.
- GET /v2/system/capabilities reports input availability. GET /v2/system/health reports live sessions and p95 processing time over at most 300 frames. Synthetic stream statistics are not part of normal runtime.
- Test camera permission, cancellation, multiple faces, network loss, expiry, restart and removal of cached previews on the target browser and hardware.
- For a failed rollout, stop the service, preserve the audit volume and restore the previous image and settings. Keep the same verified audit chain. Avoid running old and new writers concurrently.

## Live protocol

Connect to /v2/live/gaze over WebSocket. Native clients pass Authorization with a bearer token. Browser clients offer the two subprotocols sightline.v1 and bearer.<token>. The server selects only sightline.v1.

Send the following text once within ten seconds. Use video for a local clip. The notice must reflect an actual authorized adult session.

```json
{"source":"camera","adult_notice":true}
```

Wait for the ready response. Send one binary frame at a time. The first four bytes encode width and height as unsigned 16-bit big-endian values, followed by exactly width × height × 4 bytes of row-major RGBA. Each dimension is at least 32. Maximum size is 640 × 480. Wait for each response before sending another frame. Two concurrent sessions are allowed. The idle timeout is 15 seconds.

Responses use sightline.live.v1 and contain frame sequence, source, server timestamp, frame size, mode, processing time and a faces array. A face without a usable estimate has no valid direction. A valid estimate includes gaze_status of estimated, gaze_angles_deg in yaw and pitch order and gaze_vector_model_xyz in model coordinates. Never treat these as metric 3D hits. For scene analysis add an analysis field to the initial message. Values are direction (default), scene or calibrated (camera only). The scene response adds people with boxes, estimated depth, landmark count, in-frame probability and an optional normalized target. The calibrated path sends board progress until calibration succeeds, then includes telemetry under scene using the body-attribution schema. Uncalibrated mode leaves telemetry null. Depth and targets are experimental estimates.

## Audit and webhooks

Back up the audit file and regularly record its verified last sequence and head outside this host. Compare a saved snapshot against its matching checkpoint.

```sh
python -m sightline.privacy.audit audit.jsonl --head EXPECTED_HEAD --count EXPECTED_LAST_SEQUENCE
```

A hash chain by itself cannot detect every truncation or full rewrite. For the 365-day retention policy, schedule an authorized POST to /v2/privacy/audit/prune after backing up and checking retention obligations. It prunes old entries and writes an audit event. Do not enable automatic pruning without resolving any holds. The readiness check detects missing or resized files. Full verification runs on startup and on demand.

The webhook queue holds up to 128 events and retries transient failures outside the frame loop. It is best effort. Monitor failures and pending deliveries. No production event source is currently connected; synthetic stream alerts exist only in explicit automated-test configuration. After POST /v2/webhooks/rotate, update receiver configuration and the external secret manager before restart. POST /v2/webhooks/retire ends the in-process overlap. Re-register destinations after restart. The test endpoint signs a sample payload without sending it.
