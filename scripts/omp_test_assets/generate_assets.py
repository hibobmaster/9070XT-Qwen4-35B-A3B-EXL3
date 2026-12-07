#!/usr/bin/env python3
"""Deterministic pure-stdlib generator for multimodal test assets in scripts/omp_test_assets/."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Callable


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgb(width: int, height: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    """Encode an 8-bit RGB PNG (color_type=2) using only Python stdlib."""
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            raw_rows.extend((r & 0xFF, g & 0xFF, b & 0xFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_bmp_rgb24(width: int, height: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    """Encode an uncompressed 24-bit bottom-up BMP using only Python stdlib."""
    row_stride = (width * 3 + 3) & ~3
    pixel_data_size = row_stride * height
    offset = 14 + 40
    file_size = offset + pixel_data_size

    buf = bytearray()
    buf.extend(struct.pack("<2sIHHI", b"BM", file_size, 0, 0, offset))
    buf.extend(struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0, pixel_data_size, 2835, 2835, 0, 0))

    pad = b"\x00" * (row_stride - width * 3)
    for y in range(height - 1, -1, -1):
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            buf.extend((b & 0xFF, g & 0xFF, r & 0xFF))
        buf.extend(pad)
    return bytes(buf)


def _build_huffman_lut(bits: list[int], vals: list[int]) -> dict[int, tuple[int, int]]:
    lut: dict[int, tuple[int, int]] = {}
    code = 0
    k = 0
    for length_minus1, count in enumerate(bits):
        length = length_minus1 + 1
        for _ in range(count):
            lut[vals[k]] = (code, length)
            k += 1
            code += 1
        code <<= 1
    return lut


class _JpegBitWriter:
    def __init__(self) -> None:
        self.out = bytearray()
        self.acc = 0
        self.nbits = 0

    def write_bits(self, code: int, length: int) -> None:
        for shift in range(length - 1, -1, -1):
            self.acc = (self.acc << 1) | ((code >> shift) & 1)
            self.nbits += 1
            if self.nbits == 8:
                byte = self.acc & 0xFF
                self.out.append(byte)
                if byte == 0xFF:
                    self.out.append(0x00)
                self.acc = 0
                self.nbits = 0

    def flush(self) -> bytes:
        if self.nbits > 0:
            pad = 8 - self.nbits
            self.write_bits((1 << pad) - 1, pad)
        return bytes(self.out)


def encode_jpeg_solid(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Encode a valid baseline YCbCr 4:4:4 JPEG for a solid-color image using pure stdlib."""
    if width % 8 != 0 or height % 8 != 0:
        raise ValueError("width and height must be multiples of 8")
    r, g, b = rgb
    y_val = max(-128, min(127, round(0.299 * r + 0.587 * g + 0.114 * b) - 128))
    cb_val = max(-128, min(127, round(-0.168736 * r - 0.331264 * g + 0.5 * b)))
    cr_val = max(-128, min(127, round(0.5 * r - 0.418688 * g - 0.081312 * b)))

    # Standard Annex K luminance/chrominance DC Huffman tables; minimal 1-symbol AC table (EOB = 0x00).
    dc_lum_bits = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    dc_lum_vals = list(range(12))
    dc_chr_bits = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    dc_chr_vals = list(range(12))
    ac_eob_bits = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ac_eob_vals = [0x00]

    dc_lum_lut = _build_huffman_lut(dc_lum_bits, dc_lum_vals)
    dc_chr_lut = _build_huffman_lut(dc_chr_bits, dc_chr_vals)
    ac_eob_lut = _build_huffman_lut(ac_eob_bits, ac_eob_vals)

    def encode_dc_diff(bw: _JpegBitWriter, lut: dict[int, tuple[int, int]], diff: int) -> None:
        if diff == 0:
            c, l = lut[0]
            bw.write_bits(c, l)
        else:
            mag = abs(diff)
            ssss = mag.bit_length()
            c, l = lut[ssss]
            bw.write_bits(c, l)
            bits_val = diff if diff > 0 else ((1 << ssss) - 1 + diff)
            bw.write_bits(bits_val, ssss)
        eob_c, eob_l = ac_eob_lut[0x00]
        bw.write_bits(eob_c, eob_l)

    bw = _JpegBitWriter()
    num_blocks = (width // 8) * (height // 8)
    for idx in range(num_blocks):
        if idx == 0:
            encode_dc_diff(bw, dc_lum_lut, 8 * y_val)
            encode_dc_diff(bw, dc_chr_lut, 8 * cb_val)
            encode_dc_diff(bw, dc_chr_lut, 8 * cr_val)
        else:
            encode_dc_diff(bw, dc_lum_lut, 0)
            encode_dc_diff(bw, dc_chr_lut, 0)
            encode_dc_diff(bw, dc_chr_lut, 0)
    scan_data = bw.flush()

    def seg(marker: int, body: bytes) -> bytes:
        return struct.pack(">HH", marker, len(body) + 2) + body

    qtable_ones = bytes([1] * 64)
    app0 = seg(0xFFE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    dqt0 = seg(0xFFDB, bytes([0x00]) + qtable_ones)
    sof0 = seg(
        0xFFC0,
        struct.pack(">BHHB", 8, height, width, 3)
        + bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]),
    )
    dht = seg(
        0xFFC4,
        bytes([0x00]) + bytes(dc_lum_bits) + bytes(dc_lum_vals)
        + bytes([0x01]) + bytes(dc_chr_bits) + bytes(dc_chr_vals)
        + bytes([0x10]) + bytes(ac_eob_bits) + bytes(ac_eob_vals)
        + bytes([0x11]) + bytes(ac_eob_bits) + bytes(ac_eob_vals),
    )
    sos = seg(0xFFDA, bytes([3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]))
    return b"\xFF\xD8" + app0 + dqt0 + sof0 + dht + sos + scan_data + b"\xFF\xD9"


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    assets: dict[str, bytes] = {
        "red_128.png": encode_png_rgb(128, 128, lambda _x, _y: (255, 0, 0)),
        "blue_128.png": encode_png_rgb(128, 128, lambda _x, _y: (0, 0, 255)),
        "split_red_green_128.png": encode_png_rgb(
            128, 128, lambda x, _y: (255, 0, 0) if x < 64 else (0, 255, 0)
        ),
        "red_128.bmp": encode_bmp_rgb24(128, 128, lambda _x, _y: (255, 0, 0)),
        "red_128.jpg": encode_jpeg_solid(128, 128, (255, 0, 0)),
    }

    for name, payload in assets.items():
        target = out_dir / name
        target.write_bytes(payload)
        print(f"wrote {target} ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
