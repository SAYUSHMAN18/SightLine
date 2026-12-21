# SightLine v2.0 — reference build (Phase 1–3 software core, CPU-verified)

Reference prototype for `SL-PRD-2026-002`. The geometry and event pipeline are exercised with synthetic scenes; the live laptop-camera feature currently detects faces only and is not connected to gaze inference. No real gaze model adapters or approved weights are configured. See **docs/STATUS.md** for the capability gaps.

```
pip install -r requirements-dev.txt
python -m pytest -q
python -m sightline.eval.harness            # synthetic-plumbing gates (real gates need GPU+data)
python -m sightline.compliance.redlines .   # PRD red-line guard
python -m sightline.compliance.sbom sightline/compliance/weights_manifest.json [--release]
./scripts/check_cuda_syntax.sh
python -m scripts.serve                     # dev API + dashboard on :8000, prints an admin JWT
python -m sightline.privacy.audit audit.jsonl   # offline audit-chain verifier
```
Layout: `sightline/core` (math, FSM, governor, calibration) · `pipeline` (engine, synthetic scenes) · `perception` (tracker, glue, ModelBackend, weight allow-list) · `api` (WS/REST, schema) ·
`privacy` (audit, consent, webhooks) · `compliance` (SBOM, red lines) · `eval` · `dashboard` · `cuda` · `deepstream` (unrun scaffold).

## Local and container startup

For laptop development, `python -m scripts.serve` generates ephemeral secrets and prints a one-hour admin token for local use. Do not use this mode for deployments.

The dashboard's **Start webcam** control asks the local SightLine Python server to open camera device 0 with OpenCV; browser camera permissions are not used. The dashboard is restricted to localhost and polls the authenticated server for a live preview. Captured frames and previews stay in memory and are not recorded; camera start/stop events are audited. Capture stops when you click **Stop webcam**, close the page, shut down the server, or leave preview polling idle for five seconds. This free CPU demo uses OpenCV Haar face detection at a capped 640×480 input size, shows face boxes only, and does not estimate gaze or identify people. Enter the development bearer token in the dashboard first. Run the server directly on the laptop (not in Docker) for access to its webcam.

The Docker image runs in production mode as a non-root user, binds port 8000, and requires `SIGHTLINE_JWT_SECRET` and `SIGHTLINE_WEBHOOK_SECRET` (each at least 32 bytes) plus `SIGHTLINE_AUDIT` pointing to durable storage. Supply secrets through your deployment secret manager and mount persistent storage at `/var/lib/sightline`; the image intentionally contains no default credentials. TLS must terminate at a trusted ingress. Until a real inference backend and cleared weights are configured, production mode rejects synthetic gaze streams, batches, and precomputed calibration rather than presenting simulated results as live analysis. The image is the CPU reference/control plane only; it is not the DeepStream/TensorRT production runtime.

`requirements.txt` contains runtime dependencies. `requirements-dev.txt` adds test-only packages.
