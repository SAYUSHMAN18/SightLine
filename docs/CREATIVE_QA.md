# SightLine Creative QA · CPU pilot

The local pilot reviews short MP4 exports against a versioned campaign brief. It measures displayed dimensions, decoded video duration, designated audio availability, black intervals, suspected freezes, and silence. Optional Phase 2 checks compare approved package images, transcribe the selected audio locally, and OCR exact on-screen phrases. Phase 3 adds sampled product-reveal duration, reframe bounds, and OCR caption-overlap cues. Results include timestamped evidence and require human review where model certainty is not validated.

## Run the Windows pilot

1. In an existing SightLine Python 3.12 environment, install `requirements-creative.txt`. PyAV 16.1.0 supplies the media libraries; a separate FFmpeg executable and GPU drivers are unnecessary. Phase 1 works without the additional Phase 2 runtimes.
2. Double-click **Start SightLine Creative QA.cmd**. Use [Creative QA](http://127.0.0.1:8013/creative) and paste the short-lived operator token printed in the console.
3. Create an organization and a campaign. For product identity checks, upload authorized front-of-pack PNG/JPEG references before saving a brief. Select the applicable SKUs and enter exact required/forbidden phrases for speech or on-screen text. The first audio track is track 1 in the interface.
4. Upload the exports, then select a job and refresh after the worker has processed it. Click a time range to play the source at the indicated point. Record approval or request changes with a note. Technical failures must be corrected before approval. To compare a fix, upload one new version and select the previous export in **Revision of**. Select the same brief version on both runs.

The launcher uses PostgreSQL binaries already installed on the machine. It creates a private cluster and media directory under the Windows user's local application data. It uses separate application and worker database logins. Set `CREATIVE_PILOT_HOME`, `CREATIVE_PILOT_DB_PORT`, or `CREATIVE_PORT` to use different local locations or ports. The launcher starts a separate CPU worker. Stop with Ctrl+C.

## Phase 2 CPU runtimes

OCR uses the locally installed Tesseract executable. Install its `eng` trained data for English, `hin` for Hindi, or both for `eng+hin`. Set `CREATIVE_TESSERACT_PATH` if the executable is not on `PATH`; set `TESSDATA_PREFIX` if trained data is stored separately. Missing executable or language data is reported as `not_assessable`, never as a successful check.

Speech uses the Whisper.cpp CLI and a multilingual model, entirely within the worker process. On Windows, build the upstream CPU-only CLI and download its multilingual model outside the repository:

```powershell
$whisperRoot = Join-Path $env:LOCALAPPDATA 'SightLine\whisper.cpp'
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp $whisperRoot
cmake -S $whisperRoot -B (Join-Path $whisperRoot 'build') -DGGML_CUDA=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF
cmake --build (Join-Path $whisperRoot 'build') --config Release --target whisper-cli
$modelDir = Join-Path $env:LOCALAPPDATA 'SightLine\models'
New-Item -ItemType Directory -Force $modelDir
$model = Join-Path $modelDir 'ggml-small.bin'
curl.exe -L --fail -o $model 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin?download=true'
```

Configure `CREATIVE_WHISPER_CLI` to `build\bin\Release\whisper-cli.exe` and `CREATIVE_WHISPER_MODEL` to the downloaded model in the worker environment or project `.env`. The model is approximately 466 MiB. The worker explicitly passes `-ng` and limits inference to two CPU threads. Keep the binary and model outside source control and verify them against the upstream release/model records. Whisper.cpp and OpenAI Whisper are MIT-licensed; review upstream terms and your deployment's data policies before use.

Briefs can select `auto`, English (`en`), or Hindi (`hi`) for each spoken clip; multilingual auto-detection is not a guarantee for code-switched speech. Whisper output is timestamped and always marked for human review. Required speech phrases are checked against that transcript, but a transcription match is not proof that the recording is correct. OCR uses Tesseract on at most one frame per second; exact phrase matches are reported with evidence timestamps. Product identity uses CPU ORB feature matching against up to eight authorized campaign references and reports candidate matches for human confirmation. The visual matcher has not been benchmarked on real SKU variation; it does not claim a verified product identity or packaging accuracy. Use authorized references and human review until representative customer benchmarks pass.

Phase 2 remains opt-in per brief. If a runtime or trained-data asset is missing, the affected check reports `not_assessable` and the overall job moves to `review`; it cannot silently pass. Product and speech results also retain review status because the pilot has no customer-approved accuracy benchmark. The worker bounds references, sampled frames, audio duration, output size and analysis to 20 minutes per job. Phase 2 adds migration `0003`; apply the matching Creative QA migrations before starting the updated API or worker.

## Phase 3 movement and visibility cues

Phase 3 is opt-in per brief and reuses the approved package references and OCR language. Set a minimum continuous product-reveal duration, a safe-frame edge margin, and/or a maximum caption/product overlap duration. The caption text region is configurable as a normalized vertical start position; recognized text below it is compared with product candidate bounds. Leave each duration or margin blank to disable that check.

The worker uses CPU ORB reference matching on at most one frame per second, a conservative frame-histogram cut cue, and sparse OCR line boxes. Candidate product bounds include normalized position and apparent area. Reveal intervals link only consecutive detections of the same reference with compatible bounds; a missing sample or detected cut starts a new interval. Duration is measured from the first to last observed sample, not by filling gaps. These sparse feature matches are not a validated detector or tracker, and the cut cue can miss visually similar shots. All Phase 3 checks remain `review` cues even when no violation is observed; missing visual or OCR evidence becomes `not_assessable`. They cannot block delivery automatically.

## Customer operations

The review page reports campaign export bytes, job states, and named sign-offs. It provides a per-rule CSV download and a print-optimized report view that can be saved as PDF by the browser. CSV output includes exported labels, revisions, rule states, observed values, and reasons. Evidence video can be obtained through a 5-minute signed link after operator authorization; the bearer-authenticated source media endpoint remains available. Creative actions are recorded in a tenant-scoped audit table and exposed through `/audit`. Billing is not enabled in this pilot; usage counters are operational evidence only.

## Phase 4 timeline and lip-sync review cues

When the `check_lip_sync` brief option is enabled, the worker adds a deterministic `av_timeline` check and an experimental `lip_sync` cue. Timeline checks compare selected-audio and video stream starts and ends on one presentation clock, allowing modest encoder padding. They detect delayed or truncated streams but do not infer visible-speech synchronization.

The visible-speech cue is CPU-only and samples one face-eligible window at a time. It uses the OpenCV frontal-face cascade, a bounded mouth-region motion envelope, and 100 ms audio-envelope bins. The implementation reports median estimated offset, window spread, and suspected drift for human review. It does not use a trained SyncNet checkpoint and is intentionally not a validated production detector. It remains `review` or `not_assessable` and cannot become an automatic delivery block.

## Deploy the API and worker separately

Use the same Python build, private mounted media root, and PostgreSQL database for the two processes. Apply the shared Shelf identity migrations first, then set `CREATIVE_MIGRATION_DSN` for the migration owner and run `python -m scripts.migrate_creative`. Provision LOGIN roles named `creative_qa_app` and `creative_qa_worker` with separate passwords; apply the grants listed in `scripts/migrate_creative.py` from the migration connection. Use role accounts that neither own the tables nor bypass row-level security.

| Process | Command | Required configuration |
|---|---|---|
| API | `python -m scripts.serve_creative` | `CREATIVE_APP_DSN`, `CREATIVE_MEDIA_ROOT` |
| CPU worker | `python -m scripts.creative_worker` | `CREATIVE_WORKER_DSN`, `CREATIVE_MEDIA_ROOT` |

Limit worker CPU, memory and temporary storage at the host or container level. Give the API and worker only their own credentials. The decoder runs in a separate time-limited process with a reduced environment. Restrict its network and mounted directories independently in deployment.

Use an encrypted private volume, a TLS endpoint or private TLS-terminated ingress, and a dedicated JWT configuration for external access. This milestone uses bearer tokens and the existing organization role model. Managed customer sign-in, direct signed object-store uploads, retention automation for customer video, and operational recovery and load tests are release work for a public service. The tested Phase 1 backend streams uploads to a private mounted volume. It does not start collection or expose the service to the internet.

## Measurement and test evidence

- Supported target envelope is MP4, H.264/H.265/MPEG-4 video, optional mono/stereo AAC up to 48 kHz, up to 50 MiB, and a 90-second brief. The scanner bounds decoded frames, packets, resolution, reference count, OCR samples, and analysis time. Only the designated audio track is measured.
- The report distinguishes objective failures from review cues. Frozen images, black sections, and silence can be intentional. A decoder failure appears as a job error. Stream start offset is a file-timeline measurement. Phase 3 does not detect arbitrary actions or establish product identity, reveal quality, or caption safety without reviewer confirmation.
- Tests generate controlled clean, corrupt, rotated, delayed-audio, and variable-frame-rate clips. PostgreSQL integration tests check access isolation, upload validation, idempotent queueing, lease recovery, stale completion, and revision comparisons. Chromium exercises upload, queue, review and video evidence with GPU acceleration disabled.

Run `python -m pytest tests -k 'creative or shelf_migrations'`. The Phase 2 CPU test uses synthetic package artwork and a test-only Whisper-compatible CLI fixture; it validates wiring and evidence handling, not model accuracy. With Tesseract installed, it exercises OCR on generated video. With a disposable migrated database, set `CREATIVE_TEST_APP_DSN` and `CREATIVE_TEST_WORKER_DSN` to the restricted roles to enable API/worker integration tests. The CI workflow installs Tesseract and runs the synthetic Phase 2 job end to end. For the browser test set `CREATIVE_TEST_CHROMIUM` to a Chromium executable, or `playwright` after Playwright's Chromium installation. Tests create fixture campaigns and media. Use a disposable database.
