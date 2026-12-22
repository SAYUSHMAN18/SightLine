"""Bounded, sequential MP4 sampling with no filenames or disk-backed upload spools."""

import io
import time
from fractions import Fraction

MAX_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 900
MAX_SAMPLES = 30


def sample_clip(data, detector, active, timeout=90):
    import av

    if len(data) > MAX_BYTES or len(data) < 12 or data[4:8] != b"ftyp":
        raise ValueError("Expected a complete MP4 file")
    started = time.monotonic()
    rows = []
    try:
        # Disallow external resource references, protocol handlers and automatic format probing.
        options = {
            "enable_drefs": "0",
            "use_absolute_path": "0",
            "protocol_whitelist": "pipe",
            "max_pixels": str(1920 * 1080),
        }
        with av.open(io.BytesIO(data), mode="r", format="mov", options=options) as clip:
            if len(clip.streams.video) != 1:
                raise ValueError("Expected one video stream")
            stream = clip.streams.video[0]
            if stream.codec_context.name not in ("h264", "hevc", "mpeg4"):
                raise ValueError("Use H.264, H.265 or MPEG-4 video")
            if not 0 < stream.width * stream.height <= 1920 * 1080:
                raise ValueError("Maximum frame size is 2,073,600 pixels")
            stream.codec_context.thread_count = 2
            stream.codec_context.options = {"max_pixels": str(1920 * 1080)}
            fps = stream.average_rate or Fraction(30, 1)
            if not 0 < float(fps) <= 120:
                raise ValueError("Invalid frame rate")
            next_t = 0
            origin = None
            for index, frame in enumerate(clip.decode(stream)):
                if not active():
                    raise PermissionError("Session ended")
                if time.monotonic() - started > timeout:
                    raise TimeoutError("Video processing timed out")
                if index >= MAX_FRAMES or frame.width * frame.height > 1920 * 1080:
                    raise ValueError("Clip exceeds decoder budget")
                t = float(frame.time) if frame.time is not None else float(index / fps)
                if origin is None:
                    origin = t
                t -= origin
                if t >= 30:
                    raise ValueError("Use a clip shorter than 30 seconds")
                if t < next_t:
                    continue
                if len(rows) >= MAX_SAMPLES:
                    raise ValueError("Sample limit exceeded")
                scale = min(640 / frame.width, 480 / frame.height, 1.0)
                w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
                image = frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
                faces = detector.detect(image)
                del image
                rows.append({"timestamp_ms": round(t * 1000), "size_px": [w, h], "faces": faces})
                next_t = int(t) + 1
    except av.error.FFmpegError as exc:
        raise ValueError("Invalid or unsupported MP4 stream") from exc
    if not rows:
        raise ValueError("Video contains no usable frames")
    return rows
