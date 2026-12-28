# SightLine on a CPU laptop

**Historical baseline.** The [subsequent eye tracking integration](EYE_TRACKING.md) updates the comparison, model inventory, blink support and benchmark evidence below.

## Recommended product

Start with a local tool for consenting adults to test where they look within a browser window. Show broad screen regions, coverage and validation error together. Keep depth and scene targets available for occasional review. The measurements below support local evaluation. They do not establish attention, intent or accuracy on real users.

## What to run

1. Double-click **Start SightLine.cmd**. After startup open [the local console](http://127.0.0.1:8000), paste the one-hour token and connect. After dependency installation, `"Start SightLine.cmd" --check` in Command Prompt verifies all four Intel networks on generated inputs with the camera off.
2. With permission from every adult in view, run **15 s check**. Correct any lighting, distance or focus warnings. Coverage tells you how often the tracker returned an angle. Validation tells you how far its screen positions were from known targets.
3. Select **Start camera → Calibrate → Validate**. Look at each dot until it advances. Hold your head still. A failed check keeps the pointer and map off. Reposition the camera and retry. Repeat after camera or window changes.
4. **Screen dwell** reports time in nine browser regions. Export its CSV before restarting, calibrating, validating again, clearing or disconnecting. Stop clears the mapping and keeps the report available. Direction CSV preserves its original first five columns and appends status plus three head angles. Both exports exclude images. Treat the files as private.
5. For depth, run **Start SightLine Scene.cmd** and connect to [port 8010](http://127.0.0.1:8010) with its own token. Stay in **Face & direction**, start the camera and choose **Analyze one scene frame**. A second connection analyzes one frame. The still and timestamp stay separate from the live overlay. Stop clears the image. CPU contention can lower the live rate. The external scene runtime and five checkpoints still reside under `D:\SightLine-2.2` on this PC.

## Findings on this computer

I tested an Intel Core i5-1334U on Windows with Python 3.12.10, OpenVINO CPU, generated inputs and the [scikit-image astronaut fixture](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/astronaut.png) at 480 × 480. I did not access the physical webcam. Both existing audit logs verified. The basic environment matched its pins and passed dependency checks.

| Check | Observation | Product implication |
|---|---|---|
| Original direction | 50 warm photo calls took 30.0 ms median and 76.4 ms p95 | Test live interaction here. Camera and browser overhead are excluded. |
| Full scene | Model initialization took 140 s. Two calls took 7.75 and 7.05 s. Target prediction alone took 4.35 and 3.73 s, depth 2.35 and 2.15 s. | Use the timestamped snapshot for occasional measurements. |
| Exposure | Dividing pixel values by five moved yaw from −7.23° to +10.40°. Face detection scores stayed above 0.999. | The update flagged low light and omitted angles. This test measures exposure sensitivity, not angular accuracy. |
| Blur | Heavy Gaussian blur previously produced a direction. The update returned low detail. The original and zoomed photos still yielded estimates. A blank frame yielded no face. | Setup hints and explicit gaps replace unreliable samples. |
| Paired CPU comparison | 100 warm calls per build in alternating blocks under load. Original median/p95 was 68.7/270.7 ms. Updated median/p95 was 62.8/196.9 ms. A repeat measured 42.3/100.0 ms original and 36.6/89.0 ms updated. | The four-thread limit leaves capacity for other tasks. Processing varied substantially with load. No guaranteed camera speed follows from these measurements. |

### How to interpret the new checks

- The tracker skips angles for faces smaller than 72 px, very dark or overexposed eye regions and low image detail. This can reduce coverage for distant faces. Thresholds are provisional and need testing across skin tones, eyewear, cameras and lighting. Blink detection remains unimplemented in the browser direction path.
- The 16-dot fit rejects stale, unstable and missing samples, poorly conditioned fits and large target residuals. Five other dots check the result. For each, take the larger of horizontal and vertical error after dividing by the corresponding viewport dimension. The median must be at most 10% and the worst at most 20%. The interface also reports Euclidean error in CSS pixels.
- The pointer uses time-based smoothing and hides off-window predictions. The 3 × 3 map counts unsmoothed visits lasting at least 250 ms. A missing estimate, region change or frame interval over 350 ms breaks a visit. Timing uses browser frame submission. Scrolling changes which content a region covers. Use this for rough regions only.

## GitHub comparison

I reviewed the READMEs of all 16 repositories listed on the [Python gaze-detection topic](https://github.com/topics/gaze-detection?l=python) at review time, plus GazeTracking. I did not benchmark the third-party implementations or import their code, dependencies or weights.

| Project | Useful idea and decision |
|---|---|
| [GazeTracking](https://github.com/antoinelame/GazeTracking) | Pupil coordinates, ratios and blinks. Test an eye-open signal next. Eye boxes alone cannot locate pupils. |
| [Eye-tracking-module](https://github.com/Shashank13-02/Eye-tracking-module) | Independent validation, quality checks and dwell informed this update. Keep user profiles temporary. |
| [gaze-orientation-demo](https://github.com/paul-ang/gaze-orientation-demo) | Separate head orientation from eye estimates. Direction CSV now exposes both signals. |
| [AI-Proctor](https://github.com/Nirant07/AI-Proctor) | Use framing and lighting feedback during setup. Leave behavioral conclusions out. |
| [gaze-estimation](https://github.com/yakhyo/gaze-estimation) | Test the 4.8 MB MobileOne S0 ONNX alternative after reviewing Gaze360 training and weight rights. Size alone cannot predict CPU latency. |
| [Keyboard-Typing-with-Eyes](https://github.com/kbhujbal/Keyboard-Typing-with-Eyes) | Explore large accessible targets after measuring false activations. Require deliberate confirmation. |
| [Real-Time-Gaze-Detection-System](https://github.com/SamaTawfik/Real-Time-Gaze-Detection-System) | Duration thresholds can filter brief changes. Use them for visits without inferring distraction. |
| [gazetimation](https://github.com/paul-shuvo/gazetimation) | Keep camera and file analysis in a common workflow. Prefer numeric exports by default. |
| [gaze-detection-video](https://github.com/parsakhaz/gaze-detection-video) | Consider offline clip processing. Defer another large vision model on this CPU. |
| [data_analysis](https://github.com/vedb/data_analysis) | Compare marker and scene-coordinate methods when testing physical geometry. |
| [Gaze-Detector](https://github.com/khritish17/Gaze-Detector) | Expects infrared eye imagery. A standard webcam requires separate evaluation. |
| [LittleAntispoof](https://github.com/IdentiMood/LittleAntispoof) | Guided prompts are useful for onboarding. Calibration cannot authenticate someone. |
| [ScreenPrivacySystem](https://github.com/vineshbhaskar/ScreenPrivacySystem) | Keep the multiple-face pause in single-user mode. Avoid identity checks and automatic screen control. |
| [ai-focus-detector](https://github.com/Biswajitn23/ai-focus-detector) | Report measurable tracking conditions. Skip inferred focus labels. |
| [A.R.A.K](https://github.com/Ziadelshazly22/A.R.A.K) | Adapt operator feedback and clear session status. Leave out proctoring. |
| [Examify](https://github.com/prodev717/Examify) | Keep explicit session controls. Avoid unrelated desktop and tab monitoring. |
| [anxiety_helper](https://github.com/ya0002/anxiety_helper) | Retain simple user guidance. Avoid clinical and social judgments. |

### Requested repository comparison

These are source-repository feature claims, not independently reproduced accuracy or speed results. No third-party code or model weights were copied into SightLine.

| Repository | Verified approach and license | SightLine disposition |
|---|---|---|
| [EyeTrax](https://github.com/ck-zhang/EyeTrax) | MIT. Its README documents 5- and 9-point, Lissajous and dense-grid calibration; optional Kalman, Kalman+EMA and KDE filters; model save/load; and an OBS virtual-camera CLI. | SightLine offers five-point linear, nine-point quadratic, dense 4 × 4 and serpentine 5 × 5 grids, and a continuous 18-second Lissajous path; five held-out validation targets; raw, EMA, Kalman, Kalman+EMA and 0.5-second KDE mode filters with a density ellipse; explicit versioned JSON profile export/import; an expiring OBS Browser Source pointer overlay; and an optional Windows Electron shell with monitor selection and a transparent click-through desktop overlay. Imported profiles require live-camera held-out validation and do not import EyeTrax pickles. Calibration stays in memory unless exported. The native virtual-camera CLI and true KDE contour visualization remain absent. Electron startup, preload IPC, display enumeration and URL rejection were tested on this single-display PC; creating a visible overlay and physical multi-monitor placement still need operator validation. |
| [screen-eye-tracking](https://github.com/PINTO0309/screen-eye-tracking) | MIT. Electron/React overlay with Python ONNX Runtime or browser ONNX Runtime Web/LiteRT paths, several detector choices, display geometry, camera placement and binocular screen-projection modes. README documents both calibration and runtime/backend selection. | SightLine supports full-display browser calibration in fullscreen, an optional OBS Browser Source pointer overlay, and a Windows Electron click-through overlay on a selected monitor, all driven by expiring local coordinates. It does not include the upstream ONNX Runtime Web/LiteRT inference backends, physical camera/display projection, or camera-placement geometry. Its optional lip-motion OS click feature is intentionally excluded. |
| [Python-Gaze-Face-Tracker](https://github.com/alireza787b/Python-Gaze-Face-Tracker) | MIT. README describes MediaPipe's 468 facial landmarks, iris-relative tracking, head pose, blink detection, filtering, CSV logging and optional UDP telemetry. | SightLine exports numeric gaze/head-pose CSV and has blink-state handling plus a per-track blink count in calibrated scene telemetry when 68-point face landmarks are available. The count resets when a lost track is reacquired. The browser OpenVINO path has 35 landmarks and no validated iris signal. MediaPipe is not yet integrated: runtime/package compatibility, model-asset provenance, and camera accuracy need resolution. Raw-landmark persistence and unsolicited UDP are not enabled. |
| [gaze-detection](https://github.com/charliegerard/gaze-detection) | GPL-3.0. Uses TensorFlow.js face landmarks to classify coarse directions (left/right/up/straight) in a browser. | SightLine's calibrated 3 × 3 screen-region dwell already provides coarse screen location from continuous angles. The discrete classifier adds no demonstrated accuracy. Do not incorporate its GPL code or library without a licensing decision. |
| [gaze-estimation](https://github.com/yakhyo/gaze-estimation) | MIT source. README lists ResNet, MobileNetV2 and MobileOne backbones with ONNX inference and Gaze360-only training; it reports MobileOne S0 at 4.8 MB and 12.58° MAE on its stated benchmark. | SightLine now has an optional `yakhyo-mobileone-s0` scene-provider adapter for its 448 × 448 Gaze360 ONNX input and named `yaw`/`pitch` logits. Set `SIGHTLINE_SCENE_EYE=yakhyo-mobileone-s0` after placing the model at `yakhyo-mobileone-s0/model.onnx`. It remains disabled by the weight allowlist until the exact file is hash-pinned and its trained-weight license/lineage is reviewed; no weights are bundled. A controlled bake-off is still needed before comparing it with Intel ADAS. |

Across these projects, the compatible ideas reflected in this build are dense personal calibration, sample stability checks, missing/low-quality-frame abstention, time-aware smoothing, held-out validation, broad-region dwell and explicit runtime/status reporting. The meaningful next model work is an apples-to-apples, permissioned evaluation—not combining multiple unvalidated predictors into an ensemble. Preserve the screen-pointer-only boundary unless a separate, user-approved physical-screen/control workflow is designed and tested.

## Release decision and next investments

**Hold commercial release.** The Python suite passed 153 tests, with 4 skipped, using the external scene assets and disposable loopback certificates. One Starlette test-client deprecation warning remains. Browser checks using a simulated camera passed for capture, permission denial, successful and failed validation, stale samples, dwell gaps, exports, concurrent snapshots, scene controls, mobile width and cleanup. The development model inventory and source checks passed.

The full release inventory blocks seven model reviews. L2CS-Net and CapStARE also lack approved pinned weights. Seven benchmark categories remain unmeasured, including real angular error, scene-target quality, privacy and subgroup performance. GPU-specific checks belong to the current full-system specification. Define a separate CPU release scope and acceptance tests. Preserve the existing gates for the full system.

1. **Validate the CPU edition.** Use consenting adults, randomized held-out dots, repeated sessions and different laptop cameras. Measure startup, camera FPS, p95 latency, usable coverage, calibration completion, per-axis error, region confusion and drift after head movement. Report failed sessions too.
2. **Reduce false estimates.** Compare an eye-visibility model and a one-point drift check with the current pipeline. Measure lost coverage, false acceptance and CPU cost with glasses, backlighting and partially closed eyes.
3. **Package for local use.** Add a signed installer, guided first run, explicit retention controls and a CPU-only component inventory. Keep snapshots optional. Verify dependency and model rights before distribution.
