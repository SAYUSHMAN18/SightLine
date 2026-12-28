# Runtime Validation Report

This report describes the earlier desktop release candidate. See the [subsequent CPU eye tracking checks](EYE_TRACKING.md) for iris, blink, drift and MobileOne results.

**Generated:** 2026-12-24 11:56 +05:30

**Target:** SightLine 2.2.1, Windows local development build

## Summary

| Step | Status | Exit code | Evidence |
|---|---|---:|---|
| Startup | PASS | 0 | Production-mode smoke reached `/readyz` in 5.48s; `/healthz` and dashboard returned HTTP 200. |
| Python integration | PASS | 0 | 182 passed, 4 skipped; 1 existing Starlette deprecation warning. Includes local activity, image validation, explicit Sarvam consent, event-only and still-image payload checks, and policy scanning. |
| Browser E2E | PASS | 0 | Playwright fake-camera suite passed local grid rendering, explicit still-image consent, bounded Sarvam image request, nine-region output, and the existing calibration, capture cleanup, exports, simulator, audit, system, responsive layout and logout flows. |
| Desktop tests | PASS | 0 | URL, camera-permission, IPC, display bounds, click-through configuration, and rejection cases passed. |
| Electron runtime smoke | PASS | 0 | Electron 45.8.2 loaded the local dashboard, exposed its sandbox bridge, enumerated one display, and rejected an external overlay URL. |
| Compose configuration | PASS | 0 | `docker compose config --quiet` passed with test-only secrets after the Dockerfile update. |
| Python advisory review | PASS | 0 | OSV batch review queried 46 installed/declared package versions with zero findings. The GitHub Advisory API cross-check covered 34; 12 were rate-limited. |

**Overall:** NEEDS_SIGNOFF. Automated checks pass for the tested scope, but this is not a complete feature-for-feature integration of all five reference projects.

## Test evidence

- Python: `PYTHONDONTWRITEBYTECODE=1 .\.venv\Scripts\python.exe -m pytest -q` — exit code 0; 182 passed, 4 skipped, 106.24 seconds. Includes regressions for token-safe bind failure, tracking gaps, JPEG bounds, explicit Sarvam consent, event-only and inline-image payloads, and the repository policy scanner.
- Browser: `node tests\browser.cjs` — exit code 0. The fake-camera run verified continuously refreshed local region cells, explicit still-image consent, a bounded inline JPEG request and nine safe text-only region descriptions, alongside the existing camera, calibration, simulation and responsive UI flows.
- Desktop logic and IPC: `npm test --prefix desktop` — exit code 0.
- Dependencies and deployment config: `python -m pip check` and `docker compose config --quiet` — exit code 0. `pip check` passed after a temporary pip 26.3.1 upgrade; tracked virtualenv files were restored afterward.
- Startup smoke: production-mode `python -m scripts.serve` on loopback port 18874; `/readyz` returned `ready` in 5.48 seconds, `/healthz` returned `ok`, and `/` returned HTTP 200. The server and its temporary state were stopped/removed afterward.
- Authentication persistence: admin-only `/v2/auth/revoke`, unique token IDs, digest-only audit/storage, restart persistence and unavailable-store rejection are covered by `tests/test_auth_state.py`.
- Electron smoke: Electron 45.8.2 ran from temporary D: storage against a local SightLine service; `/healthz` returned `{"status":"ok","schema_version":"2.0"}`. The dashboard preload returned one monitor and rejected a non-loopback overlay. The test app, service, and temporary files were stopped/removed afterward.
- Dependency advisory review: the shared `appmod-cve-assessment` tool does not accept the PyPI ecosystem. An OSV batch check covered all 46 installed/declared package versions while pip 26.3.1 was installed and returned zero findings with no unresolved version ranges. A GitHub Advisory API cross-check covered 34 of 46 before unauthenticated rate limiting blocked 12; PyJWT 2.15.1 is outside the returned affected ranges. The tracked baseline pip 25.0.1 matched six pip-tooling advisories; Dockerfile now pins pip 26.3.1 (the advisories' patched threshold was 26.2.0). The local virtualenv was restored after validation to avoid unrelated tracked-file changes. Advisory databases are best-effort and do not establish absence of unknown vulnerabilities.

The browser camera was Playwright's synthetic camera. The Electron smoke test did not request camera access or display a validated gaze overlay. Only one physical display was available.

Sarvam behavior was verified with mocked SDK/API responses and intercepted browser requests. No live provider request was made: the local virtual environment does not currently have `sarvamai` installed, and no replacement key was configured. Install the pinned requirements and provide a rotated key through `SARVAM_API_KEY` before enabling either optional provider action. A requested scene explanation transmits one still image to Sarvam; the service does not store that image, but provider processing is subject to Sarvam's terms.

## Environment and capability verdict

```yaml
environment:
  docker: UNAVAILABLE — `docker info` exit 1; `dockerDesktopLinuxEngine` named pipe was not found
  node: AVAILABLE — v24.15.0
  playwright: AVAILABLE — Chromium fake-camera browser suite exited 0
  infra-tier: FALLBACK(embedded SQLite/local) — durable token revocation uses SQLite; Docker daemon unavailable, so container build/runtime was not tested
  browser-tier: PRIMARY(Playwright) — Node and Chromium available; no browser-tier fallback used
startup: PASS — .venv Python 3.12 service; /healthz returned 200 within the 30-second readiness window
integration: PASS — exit_code: 0; 182 passed, 4 skipped; FastAPI/Python suite, including persistent token revocation, fail-closed readiness, token-safe bind failure, local activity and bounded Sarvam scene-image handling
e2e: PARTIAL — exit_code: 0; one sequential Playwright suite passed; synthetic camera and browser journeys covered; physical camera, visible native overlay, and multi-monitor behavior remain unverified
overall: NEEDS_SIGNOFF — integration and browser tests pass, but upstream feature gaps and hardware/model-rights limits remain
```

## Dependency security follow-up

The Docker build now upgrades its bundled installer to pip 26.3.1 before installing the pinned application requirements. `pip check` passed while pip 26.3.1 was temporarily installed, and the tracked virtualenv was restored to its original state afterward. OSV reviewed all 46 package versions with no findings; the independent GitHub cross-check remains partial because the public API rate-limited the final 12 lookups. Use authenticated access if a second-source cross-check is required by release policy.

## Remaining integration gaps and risks

- **EyeTrax:** the Windows Electron shell now supports monitor enumeration and a click-through overlay, but SightLine does not implement EyeTrax's virtual-camera CLI. A virtual-camera driver and the intended video output/compositing behavior need a separate decision and hardware validation. True KDE contour visualization also remains absent.
- **screen-eye-tracking:** no ONNX Runtime Web/LiteRT inference backend, physical camera/display projection, or camera-placement geometry. The desktop overlay is a partial equivalent, not a complete port.
- **Python-Gaze-Face-Tracker:** MediaPipe's 468-point/iris signal is not integrated. Its Python package conflicts with the core NumPy/OpenCV pins, and the model asset's rights/provenance have not been cleared. SightLine's existing blink telemetry is limited to the calibrated scene path.
- **gaze-detection:** its GPL-3.0 code was not copied. SightLine provides calibrated screen-region dwell, not the repository's discrete direction-classifier experience.
- **gaze-estimation:** the MobileOne adapter exists, but trained weights remain disabled pending a reviewed hash, license, and lineage.
- **Hardware and release:** no physical camera accuracy evaluation, native-overlay visual test, multi-monitor test, virtual-camera driver test, signed installer, or production release review was performed. The C: Electron binary install ran out of disk space; runtime smoke validation used temporary D: storage instead.
- **Production control plane:** JWT revocation is now durable only for a single host using the configured SQLite file. SSO, consent persistence, durable webhook delivery/configuration, multi-host state coordination, and deployment-level ingress/backup restoration remain unverified or unimplemented.
