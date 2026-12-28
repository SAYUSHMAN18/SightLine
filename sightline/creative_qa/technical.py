"""Bounded technical QA using FFmpeg libraries via PyAV on CPU."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import av
import numpy as np

from .contracts import BUNDLE, MAX_SECONDS, Brief
from .storage import native_path

TIMELINE_START_TOLERANCE_MS = 80
TIMELINE_DURATION_TOLERANCE_MS = 200


class InvalidMedia(ValueError):
    pass


@dataclass
class Intervals:
    minimum: float
    start: float | None = None
    end: float = 0.0
    hits: list = field(default_factory=list)

    def add(self, start, end, active):
        if not active or (self.start is not None and start > self.end + 0.05):
            self.flush()
        if active and end > start:
            if self.start is None:
                self.start = start
            self.end = max(self.end if self.start < start else start, end)

    def flush(self):
        if self.start is not None and self.end - self.start >= self.minimum - 1e-6:
            self.hits.append(
                {"start_ms": round(self.start * 1000), "end_ms": round(self.end * 1000)}
            )
        self.start = None

    def finish(self):
        self.flush()
        return self.hits


def _timestamp(frame):
    # Video and audio each carry their own rational time base.
    if frame.pts is None or frame.time_base is None:
        raise InvalidMedia("Frame timestamps required")
    seconds = float(frame.pts * frame.time_base)
    if not isfinite(seconds):
        raise InvalidMedia("Invalid timestamp")
    return seconds


def analyze(path: Path, brief: Brief, *, include_timeline_check=True):
    with path.open("rb") as handle:
        if handle.read(12)[4:8] != b"ftyp":
            raise InvalidMedia("Expected MP4")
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
        if len(media.streams.video) != 1 or len(media.streams.audio) > 8:
            raise InvalidMedia(
                "Expected one video stream and up to eight audio streams"
            )
        video = media.streams.video[0]
        if video.codec_context.name not in ("h264", "hevc", "mpeg4"):
            raise InvalidMedia("Unsupported video codec")
        if video.disposition.attached_pic & video.disposition:
            raise InvalidMedia("Expected playable video rather than a cover image")
        if not (
            0 < video.width <= 1920
            and 0 < video.height <= 1920
            and video.width * video.height <= 2073600
        ):
            raise InvalidMedia("Video dimensions exceed the decode budget")
        audio = (
            media.streams.audio[brief.audio_stream]
            if len(media.streams.audio) > brief.audio_stream
            else None
        )
        if audio is not None and (
            audio.codec_context.name != "aac"
            or not 0 < audio.codec_context.sample_rate <= 48000
            or not 0 < audio.codec_context.channels <= 2
        ):
            raise InvalidMedia(
                "Select an AAC mono or stereo audio stream at 48 kHz or below"
            )
        streams = [video] + ([audio] if audio is not None else [])
        for stream in streams:
            stream.codec_context.thread_count = 2
        video.codec_context.options = {"max_pixels": str(1920 * 1080)}
        starts = [
            float(s.start_time * s.time_base)
            for s in streams
            if s.start_time is not None
        ]
        origin = max(0.0, min(starts, default=0.0))
        if media.duration and media.duration / av.time_base > MAX_SECONDS:
            raise InvalidMedia("Media exceeds the analysis duration budget")
        black, freeze, silence = (
            Intervals(brief.black_seconds),
            Intervals(brief.freeze_seconds),
            Intervals(brief.silence_seconds),
        )
        video_start = audio_start = None
        video_end = 0.0
        audio_end = 0.0
        previous = anchor = None
        decoded = 0
        sample_rate = None
        rotation = 0
        resampler = (
            av.AudioResampler(format="fltp", layout="mono", rate=8000)
            if audio is not None
            else None
        )
        # Chunk audio in its native packet time base before resampling to keep the evidence clock aligned.
        for packet_number, packet in enumerate(media.demux(*streams), start=1):
            if packet_number > 30000:
                raise InvalidMedia("Packet limit reached")
            for frame in packet.decode():
                t = _timestamp(frame) - origin
                if t > MAX_SECONDS or t < -2:
                    raise InvalidMedia("Timestamp outside the analysis budget")
                if isinstance(frame, av.VideoFrame):
                    decoded += 1
                    if (
                        decoded > 11700
                        or frame.width > 1920
                        or frame.height > 1920
                        or frame.width * frame.height > 2073600
                        or (frame.width, frame.height) != (video.width, video.height)
                    ):
                        raise InvalidMedia("Frame limit exceeded or dimensions changed")
                    if video_start is None:
                        video_start = t
                        rotation = int(round(frame.rotation)) % 360
                        if rotation % 90:
                            raise InvalidMedia("Unsupported display rotation")
                    image = frame.reformat(
                        width=64, height=36, format="gray"
                    ).to_ndarray()
                    duration = (
                        float(frame.duration * frame.time_base)
                        if frame.duration
                        else 0.0
                    )
                    if previous is not None:
                        prev_t, prev_duration, prev_black = previous
                        gap = t - prev_t
                        if gap <= 0:
                            raise InvalidMedia(
                                "Video presentation timestamps must increase"
                            )
                        # Long gaps are unobserved. Use at most the frame's declared duration there.
                        end = (
                            t
                            if gap <= 0.25
                            else prev_t + min(0.25, max(0.0, prev_duration))
                        )
                        black.add(max(0.0, prev_t), end, prev_black)
                        same = (
                            gap <= 0.25
                            and not prev_black
                            and np.mean(np.abs(image.astype(np.int16) - anchor)) <= 1.5
                        )
                        freeze.add(max(0.0, prev_t), end, bool(same))
                        if not same:
                            anchor = image.astype(np.int16)
                    else:
                        anchor = image.astype(np.int16)
                    previous = (t, duration, bool(np.mean(image <= 24) >= 0.98))
                    video_end = t + max(0.0, duration)
                else:
                    if audio_start is None:
                        audio_start = t
                        sample_rate = frame.sample_rate
                    audio_end = max(audio_end, t + frame.samples / frame.sample_rate)
                    if (
                        audio_end > MAX_SECONDS
                        or frame.samples > 8192
                        or frame.sample_rate != sample_rate
                    ):
                        raise InvalidMedia("Audio samples exceed the analysis budget")
                    for low in resampler.resample(frame):
                        _audio_intervals(low, origin, silence)
        if resampler is not None:
            for low in resampler.resample(None):
                _audio_intervals(low, origin, silence)
        if previous is None or video_end <= 0:
            raise InvalidMedia("No timestamped video frames decoded")
        final_t, duration, final_black = previous
        black.add(
            max(0.0, final_t), final_t + min(0.25, max(duration, 0.0)), final_black
        )
        if video_end > MAX_SECONDS:
            raise InvalidMedia("Decoded video exceeds the analysis budget")
        return report(
            brief,
            video.width,
            video.height,
            video_end,
            video_start,
            audio_start,
            audio_end,
            black.finish(),
            freeze.finish(),
            silence.finish(),
            display_rotation=rotation,
            include_timeline_check=include_timeline_check,
        )


def _audio_intervals(frame, origin, silence):
    t = _timestamp(frame) - origin
    samples = frame.to_ndarray()[0]
    for offset in range(0, len(samples), 160):
        segment = samples[offset : offset + 160]
        start = t + offset / 8000
        end = start + len(segment) / 8000
        rms = float(np.sqrt(np.mean(np.square(segment))))
        silence.add(max(0.0, start), end, bool(rms <= 0.0031623))


def report(
    brief,
    width,
    height,
    end,
    video_start,
    audio_start,
    audio_end,
    black,
    freeze,
    silence,
    *,
    display_rotation=0,
    include_timeline_check=True,
):
    if display_rotation % 180:
        width, height = height, width
    seconds = end - max(0.0, video_start)
    checks = []

    def add(rule, status, expected, observed, intervals=(), reason=None):
        check = dict(
            rule=rule,
            status=status,
            expected=expected,
            observed=observed,
            intervals=list(intervals),
        )
        if reason is not None:
            check["reason"] = reason
        checks.append(check)

    add(
        "dimensions",
        "pass"
        if (width, height) == (brief.width, brief.height)
        else "fail"
        if brief.width is not None
        else "not_configured",
        [brief.width, brief.height] if brief.width is not None else None,
        [width, height],
    )
    add(
        "duration",
        "pass" if brief.min_seconds <= seconds <= brief.max_seconds else "fail",
        [brief.min_seconds, brief.max_seconds],
        round(seconds, 3),
    )
    add(
        "audio_track",
        "pass" if audio_start is not None or not brief.require_audio else "fail",
        {"required": brief.require_audio, "selected_index": brief.audio_stream},
        audio_start is not None,
    )
    if include_timeline_check:
        if audio_start is None:
            add(
                "av_timeline",
                "not_assessable",
                {
                    "start_tolerance_ms": TIMELINE_START_TOLERANCE_MS,
                    "duration_tolerance_ms": TIMELINE_DURATION_TOLERANCE_MS,
                },
                None,
                reason="The selected audio stream has no decoded presentation timeline",
            )
        else:
            start_delta_ms = round((audio_start - video_start) * 1000)
            audio_duration_ms = round((audio_end - audio_start) * 1000)
            video_duration_ms = round(seconds * 1000)
            duration_delta_ms = audio_duration_ms - video_duration_ms
            end_delta_ms = round((audio_end - end) * 1000)
            status = (
                "review"
                if abs(start_delta_ms) > TIMELINE_START_TOLERANCE_MS
                or abs(duration_delta_ms) > TIMELINE_DURATION_TOLERANCE_MS
                else "pass"
            )
            add(
                "av_timeline",
                status,
                {
                    "start_tolerance_ms": TIMELINE_START_TOLERANCE_MS,
                    "duration_tolerance_ms": TIMELINE_DURATION_TOLERANCE_MS,
                },
                {
                    "audio_start_minus_video_ms": start_delta_ms,
                    "audio_end_minus_video_ms": end_delta_ms,
                    "audio_duration_ms": audio_duration_ms,
                    "video_duration_ms": video_duration_ms,
                    "audio_duration_minus_video_ms": duration_delta_ms,
                },
                reason=(
                    "Container presentation timing differs beyond the review tolerances"
                    if status == "review"
                    else "Audio and video presentation timelines are within review tolerances"
                ),
            )
    for rule, hits, threshold in (
        ("black", black, brief.black_seconds),
        ("freeze", freeze, brief.freeze_seconds),
        ("silence", silence, brief.silence_seconds),
    ):
        status = (
            "not_assessable"
            if rule == "silence" and audio_start is None
            else "review"
            if hits
            else "pass"
        )
        add(rule, status, {"minimum_seconds": threshold}, len(hits), hits)
    decision = (
        "fail"
        if any(c["status"] == "fail" for c in checks)
        else "review"
        if any(c["status"] == "review" for c in checks)
        else "pass"
    )
    return {
        "bundle": BUNDLE,
        "decision": decision,
        "checks": checks,
        "timeline": {
            "video_start_ms": round(video_start * 1000),
            "video_end_ms": round(end * 1000),
            "audio_start_ms": None
            if audio_start is None
            else round(audio_start * 1000),
            "audio_end_ms": None if audio_start is None else round(audio_end * 1000),
            "audio_start_minus_video_ms": None
            if audio_start is None
            else round((audio_start - video_start) * 1000),
            "rotation_deg": display_rotation,
        },
    }
