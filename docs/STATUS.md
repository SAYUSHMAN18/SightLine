# SightLine 2.2.1 verification and release decision

See [the latest CPU eye tracking checks](EYE_TRACKING.md) for the development iris model, drift checks, and MobileOne timing. The production hold still applies.

The [CPU evaluation update](CPU_PRODUCT_REVIEW.md) covers the current dashboard, calibration checks, CPU timings and verification. The historical results below describe the earlier build.

**Hold production deployment.** Five of seven requested models ran in the CPU scene workflow. The Intel direction estimator supplies eye vectors. Two requested eye models lack approved weights. All seven research entries require provenance review. The local launcher is for controlled evaluation with consenting adults only.

An optional Electron desktop shell now provides monitor enumeration and a sandboxed click-through overlay for a validated gaze pointer. Its startup and IPC were smoke-tested on one Windows display. The project does not include a signed installer, virtual-camera output, or physical multi-monitor validation.

The live direction workspace derives experimental movement labels and refreshes a local 3 × 3 face/person grid as frames arrive. Local models do not recognize arbitrary objects or actions. A separate explicit opt-in can send one current JPEG still to Sarvam on button click for an overall caption and nine image-region descriptions; no frames are uploaded continuously. The existing text-only event explanation remains a separate action. Both remote features require `SARVAM_API_KEY` and can incur provider charges. Sarvam requests no longer have an artificial 15-second cooldown; the server allows one explanation at a time and rejects concurrent requests with a short retry hint. The full Python suite reports 196 passed and 4 skipped with one Starlette deprecation warning; fake-camera browser E2E covers local grid rendering, image consent, bounded still-image requests, local video, and real-session timeline export. No live Sarvam request was made.

The latest service-hardening pass adds unique JWT IDs and admin-only token revocation backed by a SQLite state file in production. Only a hash of each revoked token ID is stored; revocations persist across restarts, and an unavailable state store makes readiness and authenticated requests fail closed. The development launcher now prints its temporary admin token only after Uvicorn successfully starts, avoiding token disclosure on bind failure. Browser E2E and desktop tests pass. The Docker build pins pip 26.3.1 after identifying installer advisories; an OSV batch review found no known issues across 46 installed/declared Python package versions, though GitHub's independent cross-check was rate-limited for 12 packages. This does not clear the production hold: SSO, multi-host coordination, durable consent/webhook/session state, model approvals and physical-device validation remain open. See the [latest runtime validation](runtime-validation-report.md).

## Camera test on this PC

In a short 640 by 480 capture with the CPU direction estimator, 131 of 138 frames returned a gaze estimate. Seven frames had no face detection. Processing took 47 ms at the median and 94 ms at p95. The capture loop averaged 14.7 fps. The separate Chrome session sent over 1,300 real frames to the local service. These observations predate the dashboard changes and measure throughput and availability only. They do not establish angular accuracy or scene performance. No camera images were saved for review.

On the updated original project, the 15-second Chrome check displayed 144 results at 9.8 fps. All 144 returned gaze estimates. The 95th percentile server processing time was 108 ms. The service counted 145 processed frames, including a final frame during shutdown. The browser reported automatic stop and the live session count returned to zero. A separate live frame tested scene inference over the local WebSocket in 13.29 seconds, returning two person detections, two depth values and one gaze prompt. The number of actual people was not independently established.

The 2.2.1 dashboard adds timed capture, session summaries, consent request cancellation, a visible stop control above the preview and a live inset during slower scene inference. The core model and release status below are unchanged.

## Model evidence

| Requested model | Installed configuration | Observed result |
|---|---|---|
| RF-DETR | Nano COCO ONNX on OpenVINO | Person detected at 0.973 confidence on one public test photograph |
| DWPose | Whole-body 384 ONNX on OpenVINO | 133 keypoints predicted, 104 above 0.3 confidence on that photograph |
| Depth Anything V2 | Small metric indoor | Finite depth map and a 1.68 m estimate at the person box center. No known distance for comparison |
| DINOv2 | ViT-B/14 | Shared scene features passed to the decoder |
| Gaze-LLE | ViT-B/14 in/out decoder | 64 by 64 heatmap and an off-image prediction |
| L2CS-Net | Adapter only | Logit decoding and rejection of absent weights tested. The [Gaze360 model card](https://huggingface.co/py-feat/l2cs#license-and-provenance) describes restrictions on commercial use |
| CapStARE | Single-frame export adapter only | Angle conversion and rejection of absent weights tested. No trained checkpoint was found in the [upstream project](https://github.com/toukapy/capsStare) |

The [scikit-image astronaut fixture](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/astronaut.png) ran through the scene WebSocket. The Intel model returned an eye estimate. A mirrored duplicate with simulated intrinsics produced two subjects and schema-valid telemetry on two frames. This is a functional test with an artificial scene. There are no ground-truth labels or measured physical calibration results. Observed CPU processing was roughly 7.5 seconds per frame in the single-image test. No real-time claim is supported.

## Checks performed

| Check | Evidence |
|---|---|
| Windows, Python 3.12.10 | 144 passed with the external model directory and disposable loopback certificates enabled. One Starlette TestClient deprecation warning |
| Browser | Chromium fake camera, WebM sampling, stop and track release, direction CSV, real-session timeline and export, scene WebSocket and JSON, calibration controls, simulated pointer fit, audit, system, logout and 375 pixel width checks passed. The product Simulator tab is removed; synthetic API paths are test-only. |
| Model integrity | Ten external files pinned and verified. The offline Windows launcher smoke test ran all five networks with generated input and prepared the Intel bundle in 63.8 seconds including initialization |
| Transport | Localhost TLS 1.3 with a valid client certificate succeeded. Missing client certificate and TLS 1.2 were rejected. No public ingress was tested |
| Calibration and batch | Generated ChArUco board views passed the 0.5 pixel gate. In-memory MP4 decoding, notice gate and deletion passed |
| Native code | Standalone C++ person-box test passed. CUDA source compiled as host C++ with the shim. No NVIDIA device compilation or numeric parity test |
| Operations | Python dependency check, Compose configuration, development model inventory and source policy scan passed. Docker daemon unavailable for an image run |
| Release checks | Inventory exited 1 with seven outstanding model reviews and two missing weight hashes. Benchmark exited 2 with seven unmeasured categories |

The synthetic harness reported 98.33% head-hit precision, 87.0% recall and 0.363° RMS filter jitter under the configured simulated noise. These figures do not establish real-world precision, fairness or latency.

## Outstanding production requirements

| Area | Work remaining |
|---|---|
| FR-01 and FR-02 | Test physical lens calibration and extrinsics. Integrate target RTSP, GigE and hardware video capture |
| FR-03 through FR-09 | Obtain or train both permitted eye checkpoints, validate their export conventions and review all seven model lineages. Measure angular error and scene-target performance on approved labeled data |
| FR-10 through FR-17 | Validate calibrated tracking, uncertainty and zone attribution. Complete the NVIDIA pipeline, multi-camera tests and CPU/device parity. Measure cloud and edge p95 latency and run a 24-hour GPU memory soak |
| FR-18 through FR-21 | Verify raw-frame writes on the target host, deployment TLS and proxy configuration, backup and restoration, retention, durable state and webhook delivery. Build and smoke-test the container |
| FR-22 and release governance | Keep real sessions adult-only. The operator notice cannot verify parental consent; synthetic consent registration is disabled outside explicit automated-test configuration. Complete independent subgroup analysis, access-control and privacy review before field use |

See [deployment guidance](DEPLOYMENT.md) for service restrictions. The [NVIDIA integration notes](../deepstream/pipeline.md) distinguish the build script from the remaining application work.

## Engineering assumptions from the original reference build

The simulator widens its uncertainty multiplier to 1.05 at L1 and treats temperatures from 84°C up to 85°C as L3. The evaluation harness counts predicted Z01 and Z02 hits on the expected person as head predictions. These choices need review before the benchmark is frozen. The fixation, fusion and uncertainty parameters in constants.py remain provisional.
