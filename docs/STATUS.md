# SightLine v2.0 — build status vs PRD SL-PRD-2026-002

Build date: Dec 21, 2026 (kickoff day, W1). Environment: Windows workstation with OpenVINO CPU/GPU, no DeepStream/TensorRT. Local webcam gaze was smoke-tested on synthetic images only, not validated on labeled real-person data.

Legend: ✅ built + tested · 🟡 built, only partly verifiable here · 📐 scaffold/spec only · ⛔ blocked (needs GPU/weights/data/people)

## FR traceability
| FR | Req | Status | Where / note |
|---|---|---|---|
| FR-01 | Multi-source ingest, NVDEC zero-copy | 🟡 | Local server captures laptop webcam frames in RAM and serves an authenticated live preview (capped 640×480); optional experimental OpenVINO gaze-direction estimate; DeepStream/NVDEC ingest remains unrun |
| FR-02 | ChArUco/PnP calibration, <0.5 px gate | 🟡 | `core/calibration.py` (intrinsics, PnP, gate) ✅; server hard-gates `start` ✅; board-capture UI + aruco detection untested |
| FR-03 | Apache-2.0 person/head detector | ⛔ | no RF-DETR/D-FINE weights; SBOM gate ✅ |
| FR-04 | Ephemeral within-session ReID | 🟡 | `perception/tracker.py` (Kalman-lite + Hungarian + depth continuity, RAM-only ids, reset per session) ✅ incl. full-overlap crossover test; crowded multi-person scenes and the real 4-person HOTA suite untested; nvtracker ⛔ |
| FR-05 | Eye-crop & EAR | 🟡 | EAR from 68 face landmarks, head pose via PnP, blur score ✅ (`perception/glue.py`); local OpenVINO webcam path adds 35-point landmarks and eye crops; blink/EAR integration and the ≤2.5 px anchor-error criterion remain unvalidated |
| FR-06 | 3D eye vector on S² | 🟡 | S² maths ✅ (`core/geometry.py`); local webcam path returns experimental camera-relative gaze vector/angles and supports a per-page nine-point mapping to a visual-only dashboard pointer; no real-data accuracy validation; L2CS/CapStARE ⛔ |
| FR-07 | Gaze-LLE heatmap | ⛔ | fusion consumes heatmaps ✅ |
| FR-08 | Metric depth unprojection | 🟡 | robust depth sampling + 2D→3D lift with [0.3, 15] m clamp ✅; Depth-Anything-V2-**Small** weights ⛔ |
| FR-09 | Cone-gated DWPose 18 zones | 🟡 | capsule builder from 133 kp ✅, cone gating wired into the backend (−55% pose calls in sim) ✅; DWPose weights/latency ⛔ |
| FR-10 | 4 micro-zones (L0, ≥120 px) | ✅ | `core/capsules.py` |
| FR-11 | Ray–capsule SDF + Z-buffer | ✅ CPU / 🟡 CUDA | CPU verified vs optimiser (2000 cases); `.cu` host-syntax-checked only |
| FR-12 | 3DFoV fusion | ✅ | `core/raycast.py`; weights are PLACEHOLDERS |
| FR-13 | Spherical One Euro | ✅ | `core/one_euro.py` |
| FR-14 | Dynamic uncertainty cone | ✅ | strict monotonic (see PRD issue #1) |
| FR-15 | Gaze FSM | ✅ | thresholds PLACEHOLDERS |
| FR-16 | L0–L4 governor | ✅ | thresholds from Fig 6; tegrastats feed ⛔ |
| FR-17 | Multi-cam triangulation | 🟡 | solver ✅; sync/PTP, multi-node ⛔ (P2) |
| FR-18 | RAM-only purge | 🟡 | code path writes no frames; test asserts none; the real `strace`/eBPF 24 h audit ⛔ |
| FR-19 | WS telemetry, JSON Schema | 🟡 | `api/server.py`, `api/schema.json`, backpressure drop-oldest; current stream source is synthetic in development and blocked in production until real inference is configured; TLS at ingress |
| FR-20 | HMAC webhooks | ✅ | sign/verify/rotate/retry |
| FR-21 | 365-day hash-chained audit | ✅ | + offline CLI; tail-truncation needs off-box checkpoint |
| FR-22 | Consent gate + 5-screen UI | 🟡 | consent gate ✅; dashboard is Canvas2D (no WebGPU SDK), no bystander blur, no Playwright E2E |

Not built: production model adapters integrated with `ModelBackend`, TensorRT engine builds, WebGPU SDK, bystander-face-blur, batch **video** decode (refused with 501 rather than
risk writing temp files), Playwright tests, fairness/COGS work (Phase 4), mTLS/SSO.

## Phase 1 addition (Dec 21): model-integration layer
`sightline/perception/`: `ModelBackend` composes injected detector / eye-vector (Stream A, with periocular landmarks) / Gaze-LLE / depth /
pose callables into `FrameObservation`: tracker, 2D→3D lift, EAR, head pose, blur, One Euro smoothing of keypoints and eye origin,
lost-track handling, and **cone-gated DWPose** (only bodies whose body- or head-centre falls inside another subject's gaze cone are parsed).
`weights.py` refuses any weight that is not allow-listed, hash-pinned, licence-clean and audit-cleared; `scripts/pin_weights.py` pins it
after legal review. The tracker association is now depth-aware (R-05): same pixels, different depth => different person.

Closed-loop result on simulated models (3D truth → 2D keypoints/depth/heatmaps → backend → engine; 215 frames, 6 targets):
| keypoint noise | smoothing | fixation frames | right person | right zone |
|---|---|---|---|---|
| 0.5 px | off / on | 162 / 162 | 100% | 98% |
| 2 px | off / on | 157 / 163 | 100% | 97% / 98% |
| 6 px | off / on | 98 / 161 | 100% | 96% / 94% |
Cone gating cut pose-model calls from 645 to 288 (−55%) over the same run (3 people, one off-cone distractor).
Smoothing costs a little zone accuracy at 6 px (96→94%) in exchange for +64% fixation yield — tune `min_cutoff/beta` on real data.

Known gaps: the simulator has no occlusion and idealised depth, so these numbers are an upper bound; the tracker's head-centre depth is
still fooled when a person is fully occluded by another; head pose uses a generic face model (±5° expected); first frames (no gaze
history) parse everyone; real eye-vector/landmark models must output the contract in `EyeOut` (ray in OpenCV RDF, 68 landmarks, eye centre px).

## Local webcam gaze demo
An optional four-model Intel Open Model Zoo/OpenVINO path (face detection, 35-point landmarks, head pose, gaze vector) is downloaded with pinned official hashes and checked against the local weight allow-list. It runs locally on the largest detected face, abstains when eye crops are invalid, and reports experimental camera-relative direction. The dashboard collects nine unique estimates at each of nine screen targets, fits a per-page quadratic mapping, and renders a smoothed visual pointer; calibration is not persisted and the pointer never controls the OS cursor. A separate five-target held-out check reports median, mean, and worst page-pixel mapping error for that user's session; it is not a standardized or population accuracy result. The nine-point flow completed in a live browser session and displayed the pointer, but this is a functional check, not an accuracy result. Camera-read, inference, JPEG-encoding, and total-loop timings are exposed independently. GPU smoke test on five synthetic 640×480 images: median 55 ms, p95 90 ms (~18 processed FPS); model compilation took about 11 seconds on this workstation. A prior live webcam check returned estimates on all 8 sampled frames at about 10 processed FPS, with 59–77 ms inference times. A subsequent 20-unique-frame GPU sample measured median 11.8 capture FPS (range 7.6–13.7), median 67.8 ms inference (49.2–143.8), and median 78.0 ms total loop (55.3–154.8); a brief five-frame sample was faster but not representative. These measurements do not establish production performance or real-world gaze accuracy. The webcam path is not integrated with `ModelBackend` or attention-zone/heatmap analytics; synthetic streams and batches remain separate.

## PRD issues found while building (need an owner decision)
1. **FR-14 vs Eq 7.5/Fig 6**: FR-14 demands the cone *strictly* widen L0→L4, but m_tier is 1.00 for both L0 and L1. Implemented L1 = 1.05.
2. **"Head-Hit Precision ≥ 88%" is undefined** (what is TP/FP, which zones, which frames). Harness uses precision over Z01/Z02 predictions; confirm.
3. **Listing C.1 bugs**: self-exclusion uses `blockIdx.x` as person id; `t<0` case not handled; `C_depth` compares ray range `t` with a camera-Z map; uses capsule midpoint though Eq 7.4 says s(u*); `││` typo for `||`. All fixed in CPU ref + `.cu`.
4. **Fig 6 thermal gap**: L3 is 81–84 °C and L4 is ≥85 °C; 84–85 °C unspecified (treated as L3).
5. **FSM/fusion/uncertainty numbers are not in the PRD** (ω_fix, ω_saccade, τ_*, α/β/δ/γ/φ_max, uncertainty coefficients) — all PLACEHOLDERS in `constants.py`.
6. **DPDP penalty "₹150 crore"/dates** and legal claims were taken as given; Legal/DPO should verify. Also note the PRD asserts "no biometric data": gaze direction + body keypoints of identifiable people may still be personal data under DPDP/GDPR — RAM-only reduces but does not eliminate that; get counsel's view.
7. **Latency budget** is a serial sum (90 ms) while Streams A/B are parallel — fine, but the gate should measure glass-to-glass p95, not the sum.
8. Several model licences/lineages (CapStARE, L2CS weights, Gaze-LLE checkpoints) are "audit required" — release SBOM gate fails until cleared (by design).

## Next steps (Phase 1, W1–W4)
Validate the local gaze estimate on licensed, labeled real-person data; add calibration and evaluate accuracy/fairness; integrate only approved outputs with `ModelBackend`; get a production GPU box; run nightly evaluation on approved datasets; collect first Tier-3 data; wire DeepStream probe; nvcc-build kernel + diff vs CPU reference.
