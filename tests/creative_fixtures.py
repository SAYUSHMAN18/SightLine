"""Synthetic frames and calibration tones for CPU media QA tests."""

from fractions import Fraction
import struct
import av
import cv2
import numpy as np


def make_mp4(
    path,
    *,
    broken=False,
    delay=0,
    variable=False,
    rotation=None,
    audio=True,
    width=160,
    height=96,
    second_delay=None,
):
    with av.open(str(path), "w", format="mp4") as container:
        video = container.add_stream(
            "libx264", rate=25, options={"preset": "ultrafast", "tune": "zerolatency"}
        )
        video.width = width
        video.height = height
        video.pix_fmt = "yuv420p"
        tracks = [] if not audio else [container.add_stream("aac", rate=16000)]
        if audio and second_delay is not None:
            tracks.append(container.add_stream("aac", rate=16000))
        for track in tracks:
            track.layout = "mono"
        for i in range(125):
            image = np.zeros((height, width, 3), np.uint8)
            if not broken or not 25 <= i < 50:
                level = 115 if broken and 55 <= i < 107 else 110 + (i % 2) * 70
                image[:] = (level, level, level)
                image[:, width // 2 :] = level // 2
            frame = av.VideoFrame.from_ndarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB), format="rgb24"
            )
            frame.pts = i + (i // 3 if variable else 0)
            frame.time_base = Fraction(1, 25)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        for track, offset in zip(tracks, [delay, second_delay]):
            for i in range(80):
                start = i * 1024
                pcm = (
                    np.sin(2 * np.pi * 440 * np.arange(start, start + 1024) / 16000)
                    * 0.12
                )
                if broken and 32 <= i < 65:
                    pcm.fill(0)
                af = av.AudioFrame.from_ndarray(
                    pcm.astype(np.float32)[None, :], format="fltp", layout="mono"
                )
                af.sample_rate = 16000
                af.time_base = Fraction(1, 16000)
                af.pts = start + int(offset * 16000)
                for packet in track.encode(af):
                    container.mux(packet)
            for packet in track.encode():
                container.mux(packet)
    if rotation is not None:
        assert rotation == 90
        data = bytearray(path.read_bytes())
        mark = data.index(b"tkhd")
        matrix = mark + 44 + (12 if data[mark + 4] == 1 else 0)
        struct.pack_into(
            ">9i", data, matrix, 0, 65536, 0, -65536, 0, 0, height * 65536, 0, 1 << 30
        )
        path.write_bytes(data)
    return path


def make_product_reference(path):
    image = np.full((260, 360, 3), (238, 232, 215), np.uint8)
    cv2.rectangle(image, (8, 8), (351, 251), (35, 60, 125), 8)
    cv2.rectangle(image, (24, 24), (336, 92), (40, 110, 165), -1)
    cv2.putText(
        image,
        "SIGHTLINE",
        (42, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "SKU 42",
        (65, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (20, 35, 90),
        3,
        cv2.LINE_AA,
    )
    random = np.random.default_rng(427)
    for _ in range(180):
        point = (
            int(random.integers(28, 332)),
            int(random.integers(100, 242)),
        )
        color = tuple(int(value) for value in random.integers(25, 220, size=3))
        cv2.circle(image, point, int(random.integers(1, 4)), color, -1)
    for x in range(28, 330, 24):
        cv2.line(image, (x, 190), (x + 12, 225), (30, 90, 130), 2)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def make_phase2_mp4(
    path,
    reference_path,
    *,
    cut_after_frame=None,
    product_position=(140, 70),
):
    reference = cv2.imdecode(
        np.fromfile(str(reference_path), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    width, height = 640, 360
    with av.open(str(path), "w", format="mp4") as container:
        video = container.add_stream(
            "libx264", rate=25, options={"preset": "ultrafast", "tune": "zerolatency"}
        )
        video.width = width
        video.height = height
        video.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=16000)
        audio.layout = "mono"
        for index in range(75):
            background = (
                (20, 40, 220)
                if cut_after_frame is not None and index >= cut_after_frame
                else (115, 125, 135)
            )
            image = np.full((height, width, 3), background, np.uint8)
            product_x, product_y = product_position
            image[
                product_y : product_y + reference.shape[0],
                product_x : product_x + reference.shape[1],
            ] = reference
            cv2.rectangle(image, (12, 12), (628, 58), (20, 25, 30), -1)
            cv2.putText(
                image,
                "SPECIAL OFFER 50 ML",
                (32, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        for index in range(48):
            start = index * 1024
            pcm = (
                np.sin(2 * np.pi * 440 * np.arange(start, start + 1024) / 16000)
                * 0.12
            )
            frame = av.AudioFrame.from_ndarray(
                pcm.astype(np.float32)[None, :], format="fltp", layout="mono"
            )
            frame.sample_rate = 16000
            frame.time_base = Fraction(1, 16000)
            frame.pts = start
            for packet in audio.encode(frame):
                container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)
    return path
