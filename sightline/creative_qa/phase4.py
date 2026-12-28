"""Experimental CPU-only audiovisual timing cues for human review."""

from pathlib import Path

import av
import cv2
import numpy as np

from .contracts import MAX_SECONDS, Brief
from .phase2 import _is_shot_cut
from .storage import native_path
from .technical import _timestamp

SAMPLE_INTERVAL_SECONDS = 0.1
SAMPLE_RATE = 8000
SAMPLES_PER_BIN = int(SAMPLE_RATE * SAMPLE_INTERVAL_SECONDS)
MAX_BINS = int(MAX_SECONDS / SAMPLE_INTERVAL_SECONDS) + 1
MAX_PACKETS = 30000
MAX_VIDEO_FRAMES = 11700
WINDOW_BINS = 60
WINDOW_STRIDE_BINS = 30
MAX_LAG_BINS = 5
MIN_CORRELATION = 0.3
MIN_PEAK_MARGIN = 0.03
REVIEW_OFFSET_MS = 80
DRIFT_REVIEW_SPAN_MS = 200


def analyze_lip_sync(path: Path, brief: Brief):
    try:
        mouth, audio, shots, face_counts = _extract_signals(
            path, brief.audio_stream
        )
    except (OSError, av.FFmpegError, ValueError, cv2.error) as exc:
        return _unavailable(f"Lip-sync evidence could not be decoded: {type(exc).__name__}")

    estimates = _estimate_windows(mouth, audio, shots, face_counts)
    if not estimates:
        if not np.any(face_counts):
            reason = "No usable frontal face track was detected"
        elif np.count_nonzero(face_counts > 1) >= 3:
            reason = "Multiple faces prevent reliable speaker attribution"
        else:
            reason = "No window contained enough speech and stable mouth-motion evidence"
        return _unavailable(reason)

    offsets = np.asarray([row["offset_ms"] for row in estimates], dtype=float)
    centers = np.asarray(
        [(row["start_ms"] + row["end_ms"]) / 2000 for row in estimates],
        dtype=float,
    )
    drift_rate = 0.0
    drift_span = 0.0
    if len(estimates) >= 3 and centers[-1] > centers[0]:
        drift_rate = float(np.polyfit(centers, offsets, 1)[0])
        drift_span = drift_rate * (centers[-1] - centers[0])
    suspected_drift = abs(drift_span) >= DRIFT_REVIEW_SPAN_MS
    median_offset = int(round(float(np.median(offsets))))
    cues = []
    if abs(median_offset) > REVIEW_OFFSET_MS:
        cues.append("possible_constant_offset")
    if suspected_drift:
        cues.append("possible_drift")
    if not cues:
        cues.append("no_large_offset_estimated")

    return {
        "rule": "lip_sync",
        "status": "review",
        "expected": {
            "review_offset_ms": REVIEW_OFFSET_MS,
            "maximum_search_offset_ms": MAX_LAG_BINS * 100,
            "window_seconds": WINDOW_BINS * SAMPLE_INTERVAL_SECONDS,
        },
        "observed": {
            "method": "cpu_face_motion_audio_envelope_correlation",
            "model": "experimental-heuristic-v1",
            "estimated_offset_ms": median_offset,
            "offset_spread_ms": int(round(float(np.ptp(offsets)))),
            "suspected_drift": suspected_drift,
            "drift_rate_ms_per_second": round(drift_rate, 2),
            "drift_span_ms": int(round(drift_span)),
            "review_cues": cues,
            "windows": estimates,
        },
        "intervals": [],
        "evidence": estimates,
        "reason": (
            "Experimental envelope correlation is unvalidated and must not block delivery"
        ),
    }


def _extract_signals(path, audio_stream_index):
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    face_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(face_path))
    if face_detector.empty():
        raise ValueError("OpenCV frontal-face cascade is unavailable")

    options = {
        "enable_drefs": "0",
        "use_absolute_path": "0",
        "protocol_whitelist": "pipe",
        "max_pixels": str(1920 * 1080),
    }
    mouth = np.full(MAX_BINS, np.nan, dtype=np.float32)
    audio = np.full(MAX_BINS, np.nan, dtype=np.float32)
    shots = np.full(MAX_BINS, -1, dtype=np.int16)
    face_counts = np.zeros(MAX_BINS, dtype=np.uint8)
    with (
        open(native_path(path), "rb") as source,
        av.open(source, format="mov", options=options, timeout=12) as media,
    ):
        if len(media.streams.video) != 1:
            raise ValueError("Expected one video stream")
        if len(media.streams.audio) <= audio_stream_index:
            raise ValueError("The selected audio stream is unavailable")
        video = media.streams.video[0]
        selected_audio = media.streams.audio[audio_stream_index]
        video.codec_context.thread_count = 1
        selected_audio.codec_context.thread_count = 1
        streams = [video, selected_audio]
        starts = [
            float(stream.start_time * stream.time_base)
            for stream in streams
            if stream.start_time is not None
        ]
        origin = max(0.0, min(starts, default=0.0))
        resampler = av.AudioResampler(
            format="fltp", layout="mono", rate=SAMPLE_RATE
        )
        previous_gray = None
        previous_crop = None
        previous_box = None
        previous_tick = None
        next_video_sample = 0.0
        shot_id = 0
        packet_count = 0
        decoded_frames = 0

        for packet in media.demux(*streams):
            packet_count += 1
            if packet_count > MAX_PACKETS:
                raise ValueError("Lip-sync packet limit reached")
            for frame in packet.decode():
                timestamp = _timestamp(frame) - origin
                if timestamp < 0 or timestamp > MAX_SECONDS:
                    continue
                if isinstance(frame, av.VideoFrame):
                    decoded_frames += 1
                    if decoded_frames > MAX_VIDEO_FRAMES:
                        raise ValueError("Lip-sync video frame limit reached")
                    if timestamp + 1e-6 < next_video_sample:
                        continue
                    next_video_sample = timestamp + SAMPLE_INTERVAL_SECONDS
                    gray = frame.to_ndarray(format="gray")
                    rotation = int(round(frame.rotation)) % 360
                    if rotation == 90:
                        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
                    elif rotation == 180:
                        gray = cv2.rotate(gray, cv2.ROTATE_180)
                    elif rotation == 270:
                        gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    height, width = gray.shape
                    scale = min(1.0, 320 / max(width, height))
                    if scale < 1:
                        gray = cv2.resize(
                            gray,
                            None,
                            fx=scale,
                            fy=scale,
                            interpolation=cv2.INTER_AREA,
                        )
                    tick = int(round(timestamp / SAMPLE_INTERVAL_SECONDS))
                    if not 0 <= tick < MAX_BINS:
                        continue
                    if previous_gray is not None and _is_shot_cut(
                        previous_gray, gray
                    ):
                        shot_id += 1
                        previous_crop = None
                        previous_box = None
                        previous_tick = None
                    previous_gray = gray
                    shots[tick] = shot_id
                    faces = face_detector.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(48, 48),
                    )
                    face_counts[tick] = min(len(faces), 255)
                    if len(faces) != 1:
                        previous_crop = None
                        previous_box = None
                        previous_tick = None
                        continue
                    box = tuple(int(value) for value in faces[0])
                    crop = _mouth_crop(gray, box)
                    if crop is None:
                        previous_crop = None
                        previous_box = None
                        previous_tick = None
                        continue
                    if (
                        previous_crop is not None
                        and previous_box is not None
                        and previous_tick is not None
                        and tick == previous_tick + 1
                        and _same_face(previous_box, box)
                    ):
                        mouth[tick] = float(
                            np.mean(
                                cv2.absdiff(crop, previous_crop),
                                dtype=np.float64,
                            )
                            / 255
                        )
                    previous_crop = crop
                    previous_box = box
                    previous_tick = tick
                else:
                    for resampled in resampler.resample(frame):
                        _store_audio_bins(resampled, origin, audio)
        for resampled in resampler.resample(None):
            _store_audio_bins(resampled, origin, audio)

    return mouth, audio, shots, face_counts


def _store_audio_bins(frame, origin, output):
    if frame.pts is None or frame.time_base is None:
        raise ValueError("Timestamped audio samples are required")
    timestamp = float(frame.pts * frame.time_base) - origin
    samples = frame.to_ndarray()
    if samples.ndim == 2:
        samples = samples[0]
    for offset in range(0, len(samples), SAMPLES_PER_BIN):
        segment = samples[offset : offset + SAMPLES_PER_BIN]
        if not len(segment):
            continue
        center = timestamp + (offset + len(segment) / 2) / SAMPLE_RATE
        tick = int(round(center / SAMPLE_INTERVAL_SECONDS))
        if 0 <= tick < len(output):
            rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
            output[tick] = (
                rms if not np.isfinite(output[tick]) else max(rms, output[tick])
            )


def _mouth_crop(gray, box):
    x, y, width, height = box
    left = max(0, x + int(width * 0.2))
    right = min(gray.shape[1], x + int(width * 0.8))
    top = max(0, y + int(height * 0.62))
    bottom = min(gray.shape[0], y + int(height * 0.9))
    if right - left < 8 or bottom - top < 6:
        return None
    return cv2.resize(gray[top:bottom, left:right], (32, 16))


def _same_face(first, second):
    x1, y1, width1, height1 = first
    x2, y2, width2, height2 = second
    scale = max(width1, height1, width2, height2)
    center_delta = np.hypot(
        x1 + width1 / 2 - x2 - width2 / 2,
        y1 + height1 / 2 - y2 - height2 / 2,
    )
    size_ratio = max(width1, width2) / max(1, min(width1, width2))
    return center_delta <= scale * 0.2 and size_ratio <= 1.35


def _estimate_windows(mouth, audio, shots, face_counts):
    estimates = []
    last_start = min(len(mouth), len(audio), len(shots)) - WINDOW_BINS
    for start in range(0, last_start + 1, WINDOW_STRIDE_BINS):
        end = start + WINDOW_BINS
        shot_ids = np.unique(shots[start:end][shots[start:end] >= 0])
        if len(shot_ids) != 1:
            continue
        if np.count_nonzero(face_counts[start:end] > 1) >= 6:
            continue
        window = _estimate_offset(mouth[start:end], audio[start:end])
        if window is None:
            continue
        estimates.append(
            {
                "start_ms": start * round(SAMPLE_INTERVAL_SECONDS * 1000),
                "end_ms": end * round(SAMPLE_INTERVAL_SECONDS * 1000),
                **window,
            }
        )
    return estimates


def _estimate_offset(mouth_motion, audio_energy):
    mouth = np.asarray(mouth_motion, dtype=np.float64)
    audio = np.asarray(audio_energy, dtype=np.float64)
    if mouth.ndim != 1 or audio.ndim != 1 or len(mouth) != len(audio):
        return None
    valid_audio = audio[np.isfinite(audio)]
    if len(valid_audio) < 30:
        return None
    p90 = float(np.percentile(valid_audio, 90))
    if p90 <= 0:
        return None
    threshold = max(0.003, p90 * 0.18)
    speech = np.isfinite(audio) & (audio >= threshold)
    if np.count_nonzero(speech) < 20:
        return None
    if float(np.std(valid_audio)) / max(float(np.mean(valid_audio)), 1e-6) < 0.05:
        return None

    scores = []
    for lag in range(-MAX_LAG_BINS, MAX_LAG_BINS + 1):
        if lag > 0:
            first, second = mouth[:-lag], audio[lag:]
            active = speech[lag:]
        elif lag < 0:
            first, second = mouth[-lag:], audio[:lag]
            active = speech[:lag]
        else:
            first, second, active = mouth, audio, speech
        usable = np.isfinite(first) & np.isfinite(second) & active
        if np.count_nonzero(usable) < 20:
            continue
        x, y = first[usable], second[usable]
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        score = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(score):
            scores.append((lag, score))
    if not scores:
        return None
    lag, best = max(scores, key=lambda item: item[1])
    runner_up = max(
        (score for candidate_lag, score in scores if abs(candidate_lag - lag) > 1),
        default=-1.0,
    )
    margin = best - runner_up
    if best < MIN_CORRELATION or margin < MIN_PEAK_MARGIN:
        return None
    return {
        "offset_ms": lag * round(SAMPLE_INTERVAL_SECONDS * 1000),
        "correlation_score": round(best, 3),
        "peak_margin": round(margin, 3),
    }


def _unavailable(reason):
    return {
        "rule": "lip_sync",
        "status": "not_assessable",
        "expected": {
            "review_offset_ms": REVIEW_OFFSET_MS,
            "maximum_search_offset_ms": MAX_LAG_BINS * 100,
        },
        "observed": None,
        "intervals": [],
        "evidence": [],
        "reason": reason,
    }
