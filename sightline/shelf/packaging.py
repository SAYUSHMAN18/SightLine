"""Encode bounded RGB product artwork as metadata-free PNG."""

import struct
import zlib


def pack_png(width: int, height: int, pixels: bytes) -> bytes:
    if not (
        1 <= width <= 640 and 1 <= height <= 640 and len(pixels) == width * height * 3
    ):
        raise ValueError(
            "Artwork must contain three RGB bytes per pixel, up to 640 by 640"
        )
    stride = width * 3
    rows = b"".join(
        b"\x00" + pixels[i : i + stride] for i in range(0, len(pixels), stride)
    )

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
