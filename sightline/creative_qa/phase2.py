"""CPU-only product reference matching, local ASR, and on-screen text checks."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave

import av
import cv2
import numpy as np

from .contracts import MAX_SECONDS, Brief
from .phase3 import analyze_phase3
from .storage import native_path

SAMPLE_INTERVAL_SECONDS = 1.0
MAX_SAMPLES = 90
MAX_REFERENCE_PIXELS = 4_000_000
MAX_REFERENCE_SIDE = 4096
MAX_SAMPLED_BYTES = 32 * 1024 * 1024
ASR_TIMEOUT_SECONDS = 600
TESSERACT_TIMEOUT_SECONDS = 5
SHOT_CUT_DISTANCE = 0.5


def analyze_phase2(path, brief: Brief, references, audio_offset_ms=0):
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    checks = []
    text_requested = bool(
        brief.required_on_screen_text or brief.forbidden_on_screen_text
    )
    caption_requested = brief.max_caption_overlap_seconds is not None
    visual_requested = bool(
        brief.product_reference_ids or text_requested or caption_requested
    )
    frames, frame_error = _sample_frames(path) if visual_requested else (None, None)
    detections = []
    shot_boundaries = []
    product_error = frame_error
    if brief.product_reference_ids:
        check, detections, shot_boundaries, product_error = _product_check(
            brief, references, frames, frame_error
        )
        checks.append(check)
    if brief.transcribe_speech:
        transcript = _transcribe(path, brief, audio_offset_ms)
        checks.append(transcript)
        if brief.required_speech_text:
            checks.append(_speech_text_check(brief, transcript))
    ocr_observations = []
    ocr_error = frame_error
    if text_requested or caption_requested:
        if not frame_error:
            ocr_observations, ocr_error = _screen_text_observations(
                frames, brief.ocr_language
            )
        if text_requested:
            checks.append(
                _screen_text_check(brief, ocr_observations, ocr_error)
            )
    checks.extend(
        analyze_phase3(
            brief,
            detections,
            shot_boundaries,
            ocr_observations,
            visual_error=product_error,
            ocr_error=ocr_error,
        )
    )
    return checks


def _sample_frames(path):
    options = {
        "enable_drefs": "0",
        "use_absolute_path": "0",
        "protocol_whitelist": "pipe",
        "max_pixels": str(1920 * 1080),
    }
    samples = []
    sample_bytes = 0
    try:
        with (
            open(native_path(path), "rb") as source,
            av.open(source, format="mov", options=options, timeout=12) as media,
        ):
            if len(media.streams.video) != 1:
                return None, "Expected one video stream"
            stream = media.streams.video[0]
            origin = (
                max(0.0, float(stream.start_time * stream.time_base))
                if stream.start_time is not None
                else 0.0
            )
            next_sample = 0.0
            for frame in media.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    return None, "Timestamped video frames are required"
                timestamp = float(frame.pts * frame.time_base) - origin
                if timestamp < 0 or timestamp > MAX_SECONDS:
                    continue
                if timestamp + 1e-6 < next_sample:
                    continue
                image = frame.to_ndarray(format="bgr24")
                ok, encoded = cv2.imencode(
                    ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82]
                )
                if not ok:
                    return None, "Could not encode a sampled frame"
                sample_bytes += len(encoded)
                if sample_bytes > MAX_SAMPLED_BYTES:
                    return None, "Sampled frame data exceeds the memory budget"
                samples.append((round(timestamp * 1000), encoded.tobytes()))
                next_sample = timestamp + SAMPLE_INTERVAL_SECONDS
                if len(samples) >= MAX_SAMPLES:
                    break
    except (OSError, av.FFmpegError, ValueError, cv2.error) as exc:
        return None, f"Could not sample video frames: {type(exc).__name__}"
    if not samples:
        return None, "No timestamped video frames were available"
    return samples, None


def _product_check(brief, references, frames, frame_error):
    expected = [
        {
            "id": reference["id"],
            "name": reference["name"],
            "sha256": reference.get("sha256"),
        }
        for reference in references
    ]
    def unavailable(reason):
        return (
            _check(
                "product_identity",
                "not_assessable",
                expected,
                None,
                reason=reason,
            ),
            [],
            [],
            reason,
        )

    if frame_error:
        return unavailable(frame_error)
    if len(references) != len(brief.product_reference_ids):
        return unavailable("One or more approved product references are unavailable")

    orb = cv2.ORB_create(nfeatures=800)
    reference_features = []
    for reference in references:
        image = _read_image(reference["path"])
        if image is None:
            return unavailable("A product reference could not be decoded")
        if image.shape[0] * image.shape[1] > MAX_REFERENCE_PIXELS:
            return unavailable("A product reference exceeds the image budget")
        keypoints, descriptors = orb.detectAndCompute(image, None)
        if descriptors is None or len(keypoints) < 10:
            return unavailable("A product reference has too few visual features")
        reference_features.append(
            (reference, keypoints, descriptors, image.shape[1], image.shape[0])
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    candidates = []
    detections = []
    shot_boundaries = []
    previous_gray = None
    shot_id = 0
    for timestamp, frame in frames:
        decoded = cv2.imdecode(
            np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if decoded is None:
            continue
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        if max(gray.shape) > 1280:
            ratio = 1280 / max(gray.shape)
            gray = cv2.resize(gray, None, fx=ratio, fy=ratio)
        if previous_gray is not None and _is_shot_cut(previous_gray, gray):
            shot_id += 1
            shot_boundaries.append(timestamp)
        previous_gray = gray
        frame_height, frame_width = gray.shape
        frame_points, frame_descriptors = orb.detectAndCompute(gray, None)
        if frame_descriptors is None or len(frame_points) < 10:
            continue
        for reference, reference_points, descriptors, ref_width, ref_height in reference_features:
            matches = _good_matches(matcher, descriptors, frame_descriptors)
            if len(matches) < 10:
                continue
            source = np.float32(
                [reference_points[match.queryIdx].pt for match in matches]
            )
            target = np.float32([frame_points[match.trainIdx].pt for match in matches])
            try:
                homography, inlier_mask = cv2.findHomography(
                    source, target, cv2.RANSAC, 5.0
                )
            except cv2.error:
                continue
            if homography is None or inlier_mask is None:
                continue
            inliers = int(np.count_nonzero(inlier_mask))
            if inliers >= 8 and inliers / len(matches) >= 0.15:
                inlier_source = source[inlier_mask.ravel().astype(bool)]
                reference_coverage = cv2.contourArea(
                    cv2.convexHull(inlier_source)
                ) / (ref_width * ref_height)
                bounds = _projected_bounds(
                    homography,
                    reference_coverage,
                    ref_width,
                    ref_height,
                    frame_width,
                    frame_height,
                )
                candidate = {
                    "reference_id": reference["id"],
                    "product": reference["name"],
                    "start_ms": timestamp,
                    "end_ms": timestamp + round(SAMPLE_INTERVAL_SECONDS * 1000),
                    "shot_id": shot_id,
                    "inliers": inliers,
                    "matches": len(matches),
                    "inlier_ratio": round(inliers / len(matches), 3),
                    "bounds_normalized": bounds,
                    "area_fraction": (
                        round(bounds["width"] * bounds["height"], 5)
                        if bounds
                        else None
                    ),
                }
                candidates.append(candidate)
                if bounds is not None:
                    detections.append(candidate)
    check = _check(
        "product_identity",
        "review",
        expected,
        {
            "candidates": candidates[:30],
            "sampled_frames": len(frames),
            "shot_boundaries_ms": shot_boundaries[:30],
        },
        reason="Reference matches are candidate evidence and require human confirmation"
        if candidates
        else "No reference matched; visual coverage and reference quality need review",
        evidence=candidates[:30],
    )
    spatial_error = (
        "Product matches did not provide spatially reliable package bounds"
        if candidates and not detections
        else None
    )
    return check, detections, shot_boundaries, spatial_error


def _is_shot_cut(previous_gray, current_gray):
    def histogram(image):
        reduced = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
        value = cv2.calcHist([reduced], [0], None, [32], [0, 256])
        return cv2.normalize(value, value).flatten()

    distance = cv2.compareHist(
        histogram(previous_gray),
        histogram(current_gray),
        cv2.HISTCMP_BHATTACHARYYA,
    )
    return distance >= SHOT_CUT_DISTANCE


def _good_matches(matcher, reference_descriptors, frame_descriptors):
    forward = matcher.knnMatch(reference_descriptors, frame_descriptors, k=2)
    reverse = matcher.knnMatch(frame_descriptors, reference_descriptors, k=2)
    reverse_best = {
        pair[0].queryIdx: pair[0].trainIdx
        for pair in reverse
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    }
    return [
        pair[0]
        for pair in forward
        if len(pair) == 2
        and pair[0].distance < 0.75 * pair[1].distance
        and reverse_best.get(pair[0].trainIdx) == pair[0].queryIdx
    ]


def _projected_bounds(
    homography,
    reference_coverage,
    ref_width,
    ref_height,
    frame_width,
    frame_height,
):
    if reference_coverage < 0.1:
        return None
    corners = np.float32(
        [
            [
                [0, 0],
                [ref_width - 1, 0],
                [ref_width - 1, ref_height - 1],
                [0, ref_height - 1],
            ]
        ]
    )
    try:
        projected = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    except cv2.error:
        return None
    if not np.isfinite(projected).all():
        return None
    if (
        (projected[:, 0] < -0.15 * frame_width).any()
        or (projected[:, 0] > 1.15 * frame_width).any()
        or (projected[:, 1] < -0.15 * frame_height).any()
        or (projected[:, 1] > 1.15 * frame_height).any()
    ):
        return None
    projected_area = cv2.contourArea(projected.astype(np.float32))
    if not 0.01 <= projected_area / (frame_width * frame_height) <= 0.95:
        return None
    left, top = projected.min(axis=0)
    right, bottom = projected.max(axis=0)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    bounds = {
        "x": round(float(left) / frame_width, 5),
        "y": round(float(top) / frame_height, 5),
        "width": round(float(width) / frame_width, 5),
        "height": round(float(height) / frame_height, 5),
    }
    if bounds["width"] * bounds["height"] > 4:
        return None
    return bounds


def _screen_text_observations(frames, language):
    executable = _configured_executable(
        os.environ.get("CREATIVE_TESSERACT_PATH"), "tesseract"
    )
    if executable is None:
        return [], "Tesseract is not installed or CREATIVE_TESSERACT_PATH is invalid"
    try:
        language_process = subprocess.run(
            [executable, "--list-langs"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TESSERACT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"Tesseract language check failed: {type(exc).__name__}"
    available = {
        line.strip()
        for line in language_process.stdout.splitlines()
        if line.strip()
        and not line.lower().startswith("list of available languages")
    }
    languages = language.split("+")
    if language_process.returncode or not set(languages).issubset(available):
        missing = sorted(set(languages) - available)
        return [], "Missing Tesseract language data: " + ", ".join(missing)

    observations = []
    recognized = {}
    for timestamp, image in frames:
        fingerprint = hashlib.sha256(image).digest()
        cached = recognized.get(fingerprint)
        if cached is None:
            try:
                result = subprocess.run(
                    [
                        executable,
                        "stdin",
                        "stdout",
                        "-l",
                        language,
                        "--psm",
                        "11",
                        "tsv",
                    ],
                    input=image,
                    capture_output=True,
                    timeout=TESSERACT_TIMEOUT_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return observations, f"Tesseract frame scan failed: {type(exc).__name__}"
            if result.returncode:
                return observations, "Tesseract could not read a sampled frame"
            dimensions = _encoded_dimensions(
                np.frombuffer(image, dtype=np.uint8)
            )
            if dimensions is None or min(dimensions) <= 0:
                return observations, "Could not determine sampled-frame dimensions"
            try:
                reader = csv.DictReader(
                    result.stdout.decode("utf-8", "replace").splitlines(),
                    delimiter="\t",
                )
                required_fields = {
                    "page_num",
                    "block_num",
                    "par_num",
                    "line_num",
                    "left",
                    "top",
                    "width",
                    "height",
                    "conf",
                    "text",
                }
                if not reader.fieldnames or not required_fields.issubset(
                    reader.fieldnames
                ):
                    return observations, "Tesseract returned an invalid TSV result"
                groups = {}
                for row in reader:
                    text = row.get("text", "").strip()
                    confidence = _confidence(row.get("conf", "-1"))
                    if not text or confidence < 30:
                        continue
                    key = tuple(
                        row[name]
                        for name in ("page_num", "block_num", "par_num", "line_num")
                    )
                    left, top, width, height = (
                        int(row[name]) for name in ("left", "top", "width", "height")
                    )
                    group = groups.setdefault(
                        key,
                        {
                            "texts": [],
                            "confidences": [],
                            "left": left,
                            "top": top,
                            "right": left + width,
                            "bottom": top + height,
                        },
                    )
                    group["texts"].append(text)
                    group["confidences"].append(confidence)
                    group["left"] = min(group["left"], left)
                    group["top"] = min(group["top"], top)
                    group["right"] = max(group["right"], left + width)
                    group["bottom"] = max(group["bottom"], top + height)
                frame_width, frame_height = dimensions
                lines = []
                for group in groups.values():
                    lines.append(
                        {
                            "text": " ".join(group["texts"])[:300],
                            "mean_confidence": round(
                                sum(group["confidences"])
                                / len(group["confidences"]),
                                1,
                            ),
                            "bounds_normalized": {
                                "x": round(group["left"] / frame_width, 5),
                                "y": round(group["top"] / frame_height, 5),
                                "width": round(
                                    (group["right"] - group["left"]) / frame_width,
                                    5,
                                ),
                                "height": round(
                                    (group["bottom"] - group["top"]) / frame_height,
                                    5,
                                ),
                            },
                        }
                    )
            except (KeyError, ValueError, csv.Error):
                return observations, "Tesseract returned an invalid TSV result"
            lines.sort(
                key=lambda item: (
                    item["bounds_normalized"]["y"],
                    item["bounds_normalized"]["x"],
                )
            )
            text = " ".join(line["text"] for line in lines)
            confidences = [
                line["mean_confidence"] for line in lines
            ]
            cached = (
                text[:500],
                round(sum(confidences) / len(confidences), 1)
                if confidences
                else 0.0,
                lines[:40],
            )
            recognized[fingerprint] = cached
        text, mean_confidence, lines = cached
        observations.append(
            {
                "start_ms": timestamp,
                "end_ms": timestamp + round(SAMPLE_INTERVAL_SECONDS * 1000),
                "text": text,
                "mean_confidence": mean_confidence,
                "lines": lines,
            }
        )
    return observations, None


def _screen_text_check(brief, observations, ocr_error):
    expected = {
        "required": brief.required_on_screen_text,
        "forbidden": brief.forbidden_on_screen_text,
    }
    if ocr_error:
        text_observations = [item for item in observations if item["text"]]
        partial_samples = [
            {
                "start_ms": item["start_ms"],
                "end_ms": item["end_ms"],
                "text": item["text"],
                "mean_confidence": item["mean_confidence"],
            }
            for item in text_observations[:30]
        ]
        return _check(
            "on_screen_text",
            "not_assessable",
            expected,
            {
                "frames_with_text": len(text_observations),
                "samples": partial_samples,
            }
            if text_observations
            else None,
            reason=ocr_error,
            evidence=partial_samples,
        )
    text_observations = [item for item in observations if item["text"]]
    matches = []
    missing = []
    for phrase in brief.required_on_screen_text:
        evidence = _phrase_evidence(phrase, text_observations)
        if evidence:
            matches.extend(evidence)
        else:
            missing.append(phrase)
    prohibited = []
    for phrase in brief.forbidden_on_screen_text:
        prohibited.extend(_phrase_evidence(phrase, text_observations))
    status = "fail" if missing or prohibited else "pass"
    return _check(
        "on_screen_text",
        status,
        expected,
        {
            "required_found": [phrase for phrase in brief.required_on_screen_text if phrase not in missing],
            "required_missing": missing,
            "forbidden_found": [item["phrase"] for item in prohibited],
            "frames_with_text": len(text_observations),
            "samples": [
                {
                    "start_ms": item["start_ms"],
                    "end_ms": item["end_ms"],
                    "text": item["text"],
                    "mean_confidence": item["mean_confidence"],
                }
                for item in text_observations[:30]
            ],
        },
        reason=None if status == "pass" else "Required or forbidden text did not match",
        evidence=(matches + prohibited)[:30],
    )


def _transcribe(path, brief, audio_offset_ms):
    executable = _configured_executable(
        os.environ.get("CREATIVE_WHISPER_CLI"), "whisper-cli"
    )
    model = os.environ.get("CREATIVE_WHISPER_MODEL")
    model_path = Path(model).expanduser().resolve() if model else None
    if executable is None or model_path is None or not model_path.is_file():
        return _check(
            "speech_transcription",
            "not_assessable",
            {"language": brief.speech_language},
            None,
            reason="Configure a local Whisper.cpp executable and multilingual model",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="creative-asr-") as folder:
            audio_path = Path(folder) / "selected-audio.wav"
            sample_count = _extract_audio(path, brief.audio_stream, audio_path)
            if sample_count <= 0:
                return _check(
                    "speech_transcription",
                    "not_assessable",
                    {"language": brief.speech_language},
                    None,
                    reason="The selected audio stream contains no samples",
                )
            prefix = Path(folder) / "transcript"
            command = _command_prefix(executable) + [
                "-m",
                str(model_path),
                "-f",
                str(audio_path),
                "-l",
                brief.speech_language,
                "-t",
                "2",
                "-ng",
                "-ojf",
                "-of",
                str(prefix),
                "-np",
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=ASR_TIMEOUT_SECONDS,
                check=False,
            )
            if result.returncode:
                return _check(
                    "speech_transcription",
                    "not_assessable",
                    {"language": brief.speech_language},
                    None,
                    reason=f"Whisper.cpp exited with code {result.returncode}",
                )
            output = prefix.with_suffix(".json")
            if not output.is_file() or output.stat().st_size > 2_000_000:
                return _check(
                    "speech_transcription",
                    "not_assessable",
                    {"language": brief.speech_language},
                    None,
                    reason="Whisper.cpp did not produce a bounded JSON transcript",
                )
            payload = json.loads(output.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return _check(
            "speech_transcription",
            "not_assessable",
            {"language": brief.speech_language},
            None,
            reason="Whisper.cpp exceeded the CPU analysis time limit",
        )
    except (OSError, ValueError, json.JSONDecodeError, wave.Error, av.FFmpegError) as exc:
        return _check(
            "speech_transcription",
            "not_assessable",
            {"language": brief.speech_language},
            None,
            reason=f"Speech analysis failed: {type(exc).__name__}",
        )

    segments = _parse_segments(payload, audio_offset_ms)
    transcript = " ".join(segment["text"] for segment in segments).strip()
    if not segments:
        return _check(
            "speech_transcription",
            "not_assessable",
            {"language": brief.speech_language},
            {"transcript": transcript},
            reason="Whisper.cpp returned no timestamped speech segments",
        )
    metadata = payload.get("result")
    detected_language = (
        metadata.get("language") if isinstance(metadata, dict) else None
    )
    return _check(
        "speech_transcription",
        "review",
        {"language": brief.speech_language},
        {
            "engine": "whisper.cpp",
            "model": model_path.name,
            "detected_language": detected_language,
            "transcript": transcript[:12000],
            "segments": segments[:300],
        },
        reason="Machine transcription is evidence for human review, not a verified transcript",
        evidence=segments[:100],
    )


def _extract_audio(path, stream_index, output_path):
    options = {
        "enable_drefs": "0",
        "use_absolute_path": "0",
        "protocol_whitelist": "pipe",
        "max_pixels": str(1920 * 1080),
    }
    with (
        open(native_path(path), "rb") as source,
        av.open(source, format="mov", options=options, timeout=12) as media,
    ):
        streams = media.streams.audio
        if stream_index >= len(streams):
            raise ValueError("The selected audio stream does not exist")
        audio = streams[stream_index]
        if (
            audio.codec_context.name != "aac"
            or not 0 < audio.codec_context.sample_rate <= 48000
            or not 0 < audio.codec_context.channels <= 2
        ):
            raise ValueError("The selected AAC stream is outside the supported limits")
        audio.codec_context.thread_count = 2
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        samples_written = 0
        with wave.open(str(output_path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)

            def write_frames(frames):
                nonlocal samples_written
                for frame in frames:
                    count = frame.samples
                    if count <= 0 or samples_written + count > 16000 * MAX_SECONDS:
                        raise ValueError("Audio exceeds the analysis duration budget")
                    pcm = frame.to_ndarray().astype("<i2", copy=False).tobytes()
                    output.writeframesraw(pcm)
                    samples_written += count

            for packet in media.demux(audio):
                for frame in packet.decode():
                    write_frames(resampler.resample(frame))
            write_frames(resampler.resample(None))
        return samples_written


def _parse_segments(payload, audio_offset_ms):
    if not isinstance(payload, dict):
        return []
    source = payload.get("transcription")
    if not isinstance(source, list):
        return []
    segments = []
    for item in source:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        times = item.get("timestamps", {})
        if not isinstance(text, str) or not isinstance(times, dict):
            continue
        text = text.strip()
        if not text:
            continue
        start = _timestamp_ms(times.get("from"))
        end = _timestamp_ms(times.get("to"))
        if start is None or end is None or end <= start:
            continue
        segments.append(
            {
                "start_ms": max(0, audio_offset_ms + start),
                "end_ms": max(0, audio_offset_ms + end),
                "text": text.strip(),
            }
        )
    return segments


def _timestamp_ms(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or value < 0:
            return None
        return round(value * 1000)
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    try:
        seconds = float(parts[-1])
        minutes = int(parts[-2]) if len(parts) > 1 else 0
        hours = int(parts[-3]) if len(parts) > 2 else 0
    except ValueError:
        return None
    if (
        not math.isfinite(seconds)
        or seconds < 0
        or minutes < 0
        or hours < 0
    ):
        return None
    return round((hours * 3600 + minutes * 60 + seconds) * 1000)


def _speech_text_check(brief, transcript_check):
    if transcript_check["status"] == "not_assessable":
        return _check(
            "speech_script",
            "not_assessable",
            brief.required_speech_text,
            None,
            reason="Speech could not be transcribed",
        )
    text = transcript_check["observed"]["transcript"]
    matches = [
        phrase
        for phrase in brief.required_speech_text
        if _contains_phrase(text, phrase)
    ]
    missing = [
        phrase for phrase in brief.required_speech_text if phrase not in matches
    ]
    evidence = []
    for segment in transcript_check["observed"]["segments"]:
        for phrase in brief.required_speech_text:
            if _contains_phrase(segment["text"], phrase):
                evidence.append({**segment, "phrase": phrase})
    return _check(
        "speech_script",
        "pass" if not missing else "review",
        brief.required_speech_text,
        {"found": matches, "missing": missing},
        reason=(
            None
            if not missing
            else "A required phrase was not found in machine-generated speech text"
        ),
        evidence=evidence[:30],
    )


def _phrase_evidence(phrase, observations):
    evidence = []
    for item in observations:
        if not _contains_phrase(item["text"], phrase):
            continue
        evidence.append(
            {
                "start_ms": item["start_ms"],
                "end_ms": item["end_ms"],
                "text": item["text"],
                "mean_confidence": item["mean_confidence"],
                "phrase": phrase,
            }
        )
    return evidence


def _normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _contains_phrase(text, phrase):
    normalized_phrase = _normalize(phrase)
    if not normalized_phrase:
        return False
    pattern = r"(?<!\w)" + r"\s+".join(
        re.escape(part) for part in normalized_phrase.split()
    ) + r"(?!\w)"
    return re.search(pattern, _normalize(text), flags=re.UNICODE) is not None


def _confidence(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return -1.0


def _read_image(path):
    try:
        raw = np.fromfile(native_path(Path(path)), dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    dimensions = _encoded_dimensions(raw)
    if (
        dimensions is None
        or dimensions[0] <= 0
        or dimensions[1] <= 0
        or dimensions[0] > MAX_REFERENCE_SIDE
        or dimensions[1] > MAX_REFERENCE_SIDE
        or dimensions[0] * dimensions[1] > MAX_REFERENCE_PIXELS
    ):
        return None
    try:
        image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        return None
    if image is None or image.size == 0:
        return None
    return image


def _encoded_dimensions(raw):
    data = memoryview(raw)
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    offset = 2
    frame_markers = {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            return None
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset >= len(data):
            return None
        marker = data[offset]
        offset += 1
        if marker in {0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if offset + 2 > len(data):
            return None
        length = int.from_bytes(data[offset : offset + 2], "big")
        if length < 2 or offset + length > len(data):
            return None
        if marker in frame_markers and length >= 7:
            height = int.from_bytes(data[offset + 3 : offset + 5], "big")
            width = int.from_bytes(data[offset + 5 : offset + 7], "big")
            return width, height
        offset += length
    return None


def _configured_executable(configured, default_name):
    if configured and Path(configured).is_file():
        return str(Path(configured).resolve())
    return shutil.which(configured or default_name)


def _command_prefix(executable):
    if Path(executable).suffix.lower() == ".py":
        import sys

        return [sys.executable, executable]
    return [executable]


def _check(rule, status, expected, observed, *, reason=None, evidence=()):
    return {
        "rule": rule,
        "status": status,
        "expected": expected,
        "observed": observed,
        "intervals": [],
        "evidence": list(evidence),
        "reason": reason,
    }
