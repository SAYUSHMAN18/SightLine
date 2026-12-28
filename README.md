# SightLine 2.2.1 · CPU evaluation build

**Eye tracking update** · [Implementation, measurements and remaining limitations](docs/EYE_TRACKING.md)

**Creative QA** runs technical checks plus optional CPU-only product matching, speech transcription, on-screen text, product-reveal, reframe, and caption-overlap review cues. See the [setup and test guide](docs/CREATIVE_QA.md).

**Track irises, pupils and blinks** is available on the local development server when the optional model is present. Disable it before a session for lower CPU use. Run `"Start SightLine.cmd" --basic` from Command Prompt to skip loading that model entirely. After validation, choose **Check drift** to test the center position. The three-minute reminder is optional. Export your dwell report before correcting the mapping.

## Start here on a CPU laptop

Double-click **Start SightLine.cmd** in this folder. Wait for application startup, visit [the local console](http://127.0.0.1:8000), paste the one-hour token and select **Connect**. After confirming permission, run **15 s check**. Correct any lighting, distance or focus warnings. Then use **Start camera → Calibrate → Validate**. The pointer and screen map appear after a successful five-target check. Keep the camera, head position and window size fixed. For an offline diagnostic after dependency installation, run `".\Start SightLine.cmd" --check` in Command Prompt. This uses generated data and leaves the camera off.

Use **Start SightLine Scene.cmd** only when depth or in-frame targets are needed. It takes longer to initialize and uses a separate environment. On that server, start the camera in **Face & direction** and select **Analyze one scene frame** for an occasional snapshot while live direction continues. Wait for each result. Continuous scene analysis is available under **Scene · slow CPU snapshots**. See [CPU product review and test evidence](docs/CPU_PRODUCT_REVIEW.md).

**Local evaluation only.** Five of the seven requested scene components run on CPU. Intel OpenVINO ADAS provides eye direction. L2CS-Net and CapStARE have no approved trained weights in this build. Production scene startup fails until the required reviews pass. See [verification and outstanding requirements](docs/STATUS.md).

## Run the installed scene workspace on this Windows PC

1. Double-click **Start SightLine Scene.cmd**. It uses the separate Python environment and model bundle at `D:\SightLine-2.2`. Allow a few minutes for the first startup. Keep the console open.
2. After startup, open [the local scene workspace](http://127.0.0.1:8010). Copy only the one-hour token from the console into **Bearer token** and choose **Connect**. The server listens on loopback.
3. In **Live view**, select **Scene · depth & gaze target** under **Analysis mode**. Use only footage of consenting adults. Confirm permission, then choose **Open video** or **Start camera**. Wait several seconds for each result. A missing target means the system could not provide an in-frame estimate. The JSON export holds up to 500 recent scene samples.
4. For lens calibration, choose **3D scene · calibrate camera** and download the board. Print it flat without stretching, ideally with 30 mm squares. Keep camera settings fixed. Show at least 12 inner corners in each of eight or more positions, varying tilt, distance and placement. After the fit passes the 0.5 pixel threshold the same session starts 3D analysis. Stopping discards the calibration.
5. Choose **Stop session** to release capture and Ctrl+C to end the server. Keep exported data and audit files private. Run `"Start SightLine Scene.cmd" --check` from Command Prompt to check the installed networks offline with generated input.

## Rebuild the scene environment

The archive includes the Intel assets. The five scene checkpoints and Python runtime live outside the archive. On a fresh Windows machine use an empty, writable directory on a drive with several GB available. The following PowerShell commands assume Python 3.12 and internet access. Review [third-party terms](THIRD_PARTY.md) before downloading. Use a fresh shell for the basic launcher.

```powershell
$env:SIGHTLINE_HOME = "D:\SightLine-2.2"
py -3.12 -m venv "$env:SIGHTLINE_HOME\runtime"
$python = "$env:SIGHTLINE_HOME\runtime\Scripts\python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu
& $python -m pip install -r requirements-scene.txt
& $python -m pip check
& $python -m scripts.fetch_scene_models "$env:SIGHTLINE_HOME\models"
& ".\Start SightLine Scene.cmd" --check
& ".\Start SightLine Scene.cmd"
```

On a source checkout that excludes model files, run `python -m scripts.download_gaze_models` in the project environment first. For offline verification add `--offline` to the scene fetch command. Startup also checks the hashes.

## Run the lightweight direction workspace on Windows

1. Extract the project to a writable directory. Double-click **Start SightLine.cmd**. It checks for a project virtual environment and uses Python 3.12 to create one if needed. The first package installation requires access to a Python package index.
2. Wait for “Application startup complete” and open [SightLine on this computer](http://127.0.0.1:8000). Copy only the one-hour token printed in the terminal, paste it into **Bearer token**, and click **Connect**. Keep the terminal open.
3. In **Live view**, confirm permission, then choose **Start camera** or **Open video**. Use a supported video format such as WebM. For the webcam, allow camera access in the browser. The browser sends frames to the displayed server. On localhost, processing stays on this computer. Remote deployments send frames over the network.
4. Use **Stop session** to end capture. The same happens when the tab becomes hidden or you leave Live view. Disconnect to clear results from the page. Stop the local server with Ctrl+C.

The supplied project includes all eight verified FP16 model files. The Git ignore list excludes weights. On a fresh checkout, run the following from the project root with a Python 3.12 virtual environment activated.

```sh
python -m pip install -r requirements-dev.txt
python -m scripts.download_gaze_models --with-iris
python -m scripts.serve
```

A missing bundle enables face presence only in development. Incomplete bundles and failed checksums stop model loading. Both Windows launchers use CPU. Direct server runs default to CPU and support an explicit SIGHTLINE_OPENVINO_DEVICE override. AUTO tries a detected GPU first and falls back to CPU on compilation failure. Model compilation can slow the first startup. The default cache lives in models/openvino/.cache.

## Camera check

Connect, choose **Face & direction**, confirm permission and select **15 s check**. Allow the browser to use the camera. The test stops on its own after 15 seconds of camera access, including connection time. **Stop** and **Stop session** end it earlier. Hiding the tab also cancels pending requests.

**Results** counts replies received before the browser stopped. The server may finish a frame that was still processing when capture stopped. The live rate uses up to 24 recent results. The summary reports the mean response rate between the first and last result plus server-processing and end-to-end 95th-percentile delays over at most the latest 1,000 frames. Missing estimates stay blank. A high detection count does not measure where someone is actually looking. Disconnect to clear the summary. Scene mode shows a small live camera preview beside the last analyzed frame while the next result is pending.

## Live movement labels and full-scene descriptions

The live camera grid updates locally with each received frame. Its installed models report face/person regions and available pose or depth estimates; they do not identify every object or action, and an empty cell means only that the local model reported no person there. These experimental detections do not establish attention, intent or health.

For a broader description, configure `SARVAM_API_KEY`, then explicitly check the scene-image consent box and click **Describe this frame**. SightLine sends one resized JPEG still (maximum 640 × 480) through its server to Sarvam's image-capable `glm5.3-flash` model. The response contains one overall caption and descriptions for a coarse 3 × 3 image grid, not a literal explanation or segmentation of every pixel. Frames are not sent automatically or continuously to Sarvam. SightLine does not save the still image, but Sarvam processes it under its provider terms and may charge for it. This server handles one Sarvam explanation at a time: a concurrent request receives a short retry hint instead of waiting in a queue. After an explanation finishes, there is no fixed cooldown.

The separate **Explain recent activity** action is text-only: it sends up to 20 recent local event labels and relative times, never images or video. Install the pinned project requirements before enabling either Sarvam action. Store the key in the project-root `.env` file as `SARVAM_API_KEY=your_rotated_key`; `.env.example` provides a blank template. The server loads this file automatically, while values already set in the process environment take precedence. The real `.env` file is ignored by Git. Never commit a key or paste it into chat. If a key has been exposed, revoke it and configure a replacement.

A non-empty key only confirms that configuration is present; it does not confirm the key is valid or that the account can use the selected model. Scene-request failures now distinguish authentication, model access/not-found, request compatibility, credits, provider rate limits, connection failures and unexpected responses without logging the key or image. A scene explanation has a 12-second provider timeout; actual latency depends on Sarvam and has not been measured with a live request. Restart the server after updating its code or `.env` configuration.

## Workflows

- **Windows desktop shell** is an optional native wrapper around the loopback console. Start the service first, then open a second PowerShell window in `desktop` and run `npm install` followed by `npm start`. The shell exposes monitor selection and a click-through overlay only after a validated OBS overlay URL is created. It does not start camera capture by itself and does not provide a virtual camera.
- **Face & direction** shows source frames, detected boxes, direction and server/end-to-end delay. Keep one face visible. The model abstains when multiple valid face boxes are detected. It cannot determine age or verify consent. The optional CPU iris model's blink counts are experimental: they need an open-eye baseline and observed bilateral closure/reopening; low frame rates, uncertain eye landmarks, and long frame gaps can miss events. Do not use these estimates for medical or safety decisions. The CSV contains up to the most recent 10,000 samples and leaves missing angles blank. Video playback is sampled at inference speed. Frames can be skipped. No server-side MP4 upload is required.
- **Pointer calibration** offers dense 5 × 5 and medium 4 × 4 grids, nine-target quadratic fit, quick five-target linear fit and a continuous 18-second Lissajous path, each followed by a separate five-target validation. Enter full-screen mode on the target display before calibration. The pointer normally remains inside the SightLine page. After validation, select **OBS overlay URL** to use an OBS Browser Source, or launch the optional Electron shell for a transparent, click-through overlay on a selected monitor. The native shell loads only the loopback SightLine service, uses a sandboxed renderer, and grants video capture only to that service origin. The random overlay URL expires after 10 minutes or when the session stops; it transmits normalized pointer coordinates only, not camera frames. Neither overlay is a virtual-camera device. Exiting full-screen or resizing invalidates the mapping. To run the shell, start the server, then run `npm install` and `npm start` from `desktop`; set `SIGHTLINE_URL` if the local service uses a non-default port. You may explicitly export or import a versioned JSON calibration profile; imported profiles must pass fresh validation with the live camera. Profiles contain mapping coefficients, not images or camera samples. Available filters are raw, time-aware EMA, Kalman, Kalman+EMA and a 0.5-second KDE density mode with a spread ellipse. Filters change smoothing and lag, not gaze-model accuracy.
- **Screen dwell** estimates time in nine regions of the visible browser viewport after validation. Download the aggregate CSV before starting another session, recalibrating, validating again, clearing or disconnecting. Stopping capture keeps this report available while clearing the personal mapping. The directions CSV also includes per-frame status and head angles. Gaps never become zero-degree measurements.
- **Live session timeline** shows up to 240 recent summaries, newest first, from the current camera or local-video session and exports those same frame summaries as CSV. Each row is one processed frame; labels such as eyes-closed, blink, coarse image-left/right gaze and head movement are local estimates, not conclusions about attention or intent. Sustained labels can span adjacent frames; a blink belongs only to its detected frame. The timeline contains no images and is cleared on a new session or disconnect.
- **Minor sessions** are unavailable until a verifiable parental-consent provider and jurisdiction-specific controls are integrated. The old synthetic simulator, test-consent endpoints and synthetic batch input are disabled in normal runs; automated tests may opt in explicitly, and production refuses that setting.
- **Privacy** shows storage settings and an admin-only audit verifier and export. The log contains actor IDs, actions, timestamps and digests. Keep exports private. Admins can revoke a token with `POST /v2/auth/revoke`; production revocations persist in the local state database. The webhook rotation action changes the process key until restart.
- **System** reports service health, live-session counts, processing latency, dropped telemetry frames and webhook failures. Server processing time excludes browser rendering and network latency.

## Before deployment

Read [the deployment guide](docs/DEPLOYMENT.md) and [release status](docs/STATUS.md). Normal runtime disables the legacy synthetic simulator, synthetic batch input, test-consent registry and manual-intrinsics shortcut. Production also disables server webcam access, generated admin credentials and browser inference by default; the live path requires explicit activation. Readiness describes the configured service only.

## Verify changes

```sh
python -m pytest -q
python -m pip check
npm test --prefix desktop
python -m sightline.compliance.redlines .
python -m sightline.compliance.sbom sightline/compliance/weights_manifest.json
python -m sightline.eval.harness
bash scripts/check_cuda_syntax.sh
```

Set SIGHTLINE_TEST_SCENE_DIR to the downloaded model directory to include its integrity checks. Set SIGHTLINE_TEST_TLS to a directory with disposable ca.pem, server.pem, server.key, client.pem and client.key files for loopback transport tests. The server certificate must cover 127.0.0.1.

The browser test uses a generated clip and Chromium’s fake camera. Set SIGHTLINE_SCENE_DIR to the installed models to include scene and board flows in this test. Use Node 24 with Playwright installed and the Python environment activated.

```sh
npm install --no-save --package-lock=false playwright@1.62.1
npx playwright install chromium
node tests/browser.cjs
```

Run the following release checks separately. Both are expected to block a full-product release while required evidence is missing.

```sh
python -m sightline.compliance.sbom sightline/compliance/weights_manifest.json --release
python -m sightline.eval.harness --release
```

## Troubleshooting

- If a second server cannot bind to port 8000, stop the earlier instance. The token must come from the server currently listening.
- If live input is unavailable, check camera permission, model initialization, the read and write scopes and WebSocket forwarding. The browser needs localhost or HTTPS for camera capture.
- If a session has no direction, check lighting, face position and whether more than one face is visible. Verify that Live view identifies OpenVINO. No-face frames are valid results.
- If the audit verifier rejects the log, stop the service and preserve the file. Compare it against the external checkpoint and restore a verified backup before restart. Do not replace it with an empty file to clear an error.
