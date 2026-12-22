# SightLine 2.2.1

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
python -m scripts.download_gaze_models
python -m scripts.serve
```

A missing bundle enables face presence only in development. Incomplete bundles and failed checksums stop model loading. Set SIGHTLINE_OPENVINO_DEVICE to CPU if the GPU driver has trouble. Automatic selection attempts the GPU first and falls back to CPU. Model compilation can slow the first startup. The default cache lives in models/openvino/.cache.

## Camera check

Connect, choose **Face & direction**, confirm permission and select **15 s check**. Allow the browser to use the camera. The test stops on its own after 15 seconds of camera access, including connection time. **Stop** and **Stop session** end it earlier. Hiding the tab also cancels pending requests.

**Results** counts replies received before the browser stopped. The server may finish a frame that was still processing when capture stopped. The live rate uses up to 24 recent results. The summary uses the mean rate between the first and last result and reports the 95th percentile of server processing times over the last 1,000 frames at most. Missing estimates stay blank. A high detection count does not measure where someone is actually looking. Disconnect to clear the summary. Scene mode shows a small live camera preview beside the last analyzed frame while the next result is pending.

## Workflows

- **Face & direction** shows source frames, detected boxes, direction and processing time. Keep one face visible. The model abstains when multiple valid face boxes are detected. It cannot determine age or verify consent. The CSV contains up to the most recent 10,000 samples and leaves missing angles blank. Video playback is sampled at inference speed. Frames can be skipped. No server-side MP4 upload is required.
- **Pointer calibration** uses nine targets and a separate five-target validation. Look at each dot until it advances. Press Escape to cancel. Repeat after moving the camera or resizing the window. This personal mapping is visual only. The validation error in CSS pixels describes this session.
- **Simulator** creates a development stream, submits demo intrinsics and checks the calibration and consent gates before running. Use a new stream ID for changed consent settings. An admin can register a test reference in Privacy for the ID entered on the Simulator tab. Revocation or expiry stops the associated simulation. These references are for testing only.
- **Timeline** shows the last 240 simulated frames and exports per-zone fixation counts. Simulator batch export is synthetic JSON. Live results never enter simulated zone totals.
- **Privacy** shows storage settings and an admin-only audit verifier and export. The log contains actor IDs, actions, timestamps and digests. Keep exports private. The webhook rotation action changes the process key until restart.
- **System** reports live frame totals, recent processing latency, active streams, dropped telemetry frames and webhook failures. Server processing time excludes browser rendering and network latency.

## Before deployment

Read [the deployment guide](docs/DEPLOYMENT.md) and [release status](docs/STATUS.md). Production mode disables simulator execution, server webcam access, generated admin credentials and browser inference by default. The live path requires explicit activation. Readiness describes the configured service only.

## Verify changes

```sh
python -m pytest -q
python -m pip check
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
