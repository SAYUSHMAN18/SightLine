# SightLine • CPU eye tracking integration

## Recommended setup

Use **Start SightLine.cmd** for one person on a CPU laptop. Connect to [the local dashboard](http://127.0.0.1:8000), confirm permission from every adult in view, and run **15 s check**. Compare with **Track irises, pupils and blinks** off to measure the difference on your camera. Turn it on again before using the new features. Select the nine-point routine for a shorter session or the 25-point grid for denser coverage, then complete **Validate**. A high detection rate can accompany a poor mapping.

For low memory, run `"Start SightLine.cmd" --basic` in Command Prompt to skip compiling the extra model. Both Windows launchers still target CPU. The basic launcher reuses the installed SightLine OpenVINO cache on D: when available. The D: scene environment now has the project's pinned PyJWT dependency. Full scene analysis is still expensive. Use **Analyze one scene frame** from direction mode on [the scene server](http://127.0.0.1:8010) when needed.

## What the five references contributed

The earlier [Python topic survey](https://github.com/topics/gaze-detection?l=python) identified [GazeTracking](https://github.com/antoinelame/GazeTracking) as a useful reference for pupil positions and blink state. This update implements those signals with the existing CPU runtime. The earlier product review in the project records the initial state and its roadmap. The findings below supersede its notes on eye detail and calibration.

| Source examined | Decision in SightLine |
|---|---|
| [EyeTrax feature extraction](https://github.com/ck-zhang/eyetrax/blob/84e13a16af168ac7c383f7d50ec901cd6c0ad61d/src/eyetrax/gaze.py) and [ridge model](https://github.com/ck-zhang/eyetrax/blob/84e13a16af168ac7c383f7d50ec901cd6c0ad61d/src/eyetrax/models/ridge.py) | EyeTrax uses facial and eye landmarks, head angles and relative eyelid separation. SightLine keeps the Intel direction estimate and runs a compact model on two aligned eye crops. The multi-point fit compares affine, ridge-regularized quadratic and ordinary quadratic estimates on training samples. Existing profile import, calibration grids, moving targets and smoothing options remain available. |
| [PINTO screen projection and calibration](https://github.com/PINTO0309/screen-eye-tracking/blob/48b7e3794ba1d96224b9acd16fe5bc30f105206c/web/src/inference/core.ts) | Separate screen calibration from raw direction. Keep the five-point affine routine, guard against large changes from the validated head pose, and use a known target for drift correction. The mapping covers the viewport. This build does not estimate physical monitor geometry or camera extrinsics. |
| [Python-Gaze-Face-Tracker](https://github.com/alireza787b/Python-Gaze-Face-Tracker/blob/92b82f28c9f025d2769799321b807036e9f74721/main.py) | Adapt the eyelid ratio, iris drawing and blink-counter concepts. Use elapsed capture time and require a complete bilateral closure and reopening. Missing frames break the sequence. No UDP sender or full mesh recording. |
| [Charlie Gerard's browser event logic](https://github.com/charliegerard/gaze-detection/blob/bd3868a326493744b6dd2c5a7f9cabbfef7a980e/index.js) | Implemented a local browser event independently. A stable visit emits one `sightline:region` event with a region name and index 0–8. Gaps and region changes reset the visit. No source copied from the GPL-3.0 project, no WebGL dependency and no automatic desktop actions. |
| [MobileOne inference](https://github.com/yakhyo/gaze-estimation/blob/417c5962e71c65074b5970f980a129f87440f040/onnx_inference.py) and [vector conventions](https://github.com/yakhyo/gaze-estimation/blob/417c5962e71c65074b5970f980a129f87440f040/utils/helpers.py) | Checked the release checksum, 448 × 448 RGB normalization, named yaw/pitch outputs and 90-bin decoding. Corrected the horizontal sign in the optional adapter to match the upstream projected arrow. Kept MobileOne isolated for benchmarking. Its Gaze360 model review remains open. |

## How the measurements work

- The [MediaPipe iris graph](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/iris_landmark/iris_landmark_cpu.pbtxt) describes a 64 × 64 crop. OpenVINO runs both eyes in a batch. The model provides eye contours and iris landmarks. A separate contrast test looks for a compact dark area inside each iris. Pupil centers are approximate and blank if contrast, size or geometry is insufficient. Neither pixel position nor pupil size is a medical measurement.
- A green ring marks the iris. A gold dot marks a pupil estimate. The CSV reports unmirrored source coordinates ordered by image left and image right. Eye openness is eyelid separation divided by eye width. A value below 0.15 pauses the direction estimate; both eyes must be below this absolute threshold for the per-frame `eyes_closed` status. Blink events use a separate server-side temporal tracker: it learns each eye's open baseline from at least three clear open samples, requires bilateral closure and reopening, and emits once on reopening only when the observed interval is 50–800 ms. A sample gap above 750 ms, missing eye data, a wink or a prolonged closure breaks or rejects the event. This conservative logic intentionally undercounts when evidence is weak; counts are experimental, not an accuracy guarantee.
- The browser sends one frame after each response, so effective blink sampling is limited by full-model inference speed. A frame gap above 450 ms is shown as **Low sample rate**; events may be missed even though a bounded close/reopen sequence can still be counted. The live panel and session summary separately report server-processing time and end-to-end delay. In the recorded CPU observation below, full eye-detail inference reached 595.4 ms p95 under system pressure, near the tracker's 750 ms rejection limit; this should not be treated as a real-time blink stream.
- Larger calibration routines compare fitted mappings using leave-one-out residuals with a fixed normalized basis. The regularization penalty is 0.25 and excludes the intercept. Five separate targets still determine whether to show a pointer. The head guard pauses the pointer when yaw deviates by over 18° or pitch or roll by over 15° from the validation median. These thresholds are provisional.
- Choose **Check drift** or opt into a center target every three minutes. A shift up to 3% on each axis keeps the current map. A shift over 12% on either axis pauses the pointer for recalibration. A shift between these limits proposes an offset and requires five new validation targets before applying it. Export the map first. New validation or a large shift clears it, and revalidation closes any overlay. No adjustment is inferred from ordinary browsing.
- The gaze history CSV appends the blink event, eye openness, iris and pupil coordinates. The screen dwell report stays separate. A missing sample is not a zero-degree direction. Exports can be sensitive and should be kept private.

## CPU observations

Intel Core i5-1334U, Windows, Python 3.12, OpenVINO CPU. I alternated 60 timed calls per path after five warm-ups on the [public astronaut photograph](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/astronaut.png), resized to 480 × 480. Windows was under storage and memory pressure. These measurements include preprocessing and exclude camera capture and browser transport.

| Path | Median | p95 |
|---|---:|---:|
| Basic Intel direction, full frame | 111.2 ms | 542.2 ms |
| Direction with both eyes and pupil estimates, full frame | 146.5 ms | 595.4 ms |
| MobileOne S0 on a face crop only | 169.6 ms | 1,072.5 ms |

The full frame paths include detection. MobileOne received a preselected crop, so its timings omit face detection. The file size did not translate to faster inference here. These results cannot establish which model is more accurate. Use the dashboard check on the target laptop before choosing the richer mode.

## Reproduction and evidence

The Python suite and Chromium fake-camera tests check behavior under controlled inputs, including timestamped blink sequences, tracking gaps and reported latency. They do not measure live camera accuracy. The blink model still requires evaluation with consenting people, independently annotated blinks, different cameras, eyewear, lighting and measured end-to-end latency before production use.

The packaged build includes the Intel and iris assets. On a clean checkout, run `python -m scripts.download_gaze_models --with-iris` after installing dependencies. For the timing comparison, use a public test portrait or consenting adult and an independently obtained, reviewed [MobileOne S0 file](https://github.com/yakhyo/gaze-estimation/releases/tag/weights). The benchmark checks the exact SHA-256 before parsing the graph.

```powershell
python -m scripts.check_cpu
python -m scripts.benchmark_cpu .\portrait.png --runs 60
python -m scripts.benchmark_cpu .\portrait.png --mobileone .\mobileone_s0_gaze.onnx --runs 60
```

The [public open and closed eye examples](https://github.com/openvinotoolkit/open_model_zoo/tree/2023.0.0/models/public/open-closed-eye-0001/assets) returned openness ratios of 0.316 and 0.139. The astronaut photo and mirrored copy returned bilateral estimates. These are functional checks on a few images. The physical webcam, pupil accuracy, blink recall, real drift, camera placement, eyewear, varied lighting and accuracy across people still require evaluation. Model distribution reviews are open. The live MobileOne adapter and production iris path remain disabled.
