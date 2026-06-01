"""Pipeline unit tests.

Fixture-based accuracy tests (§14) live here.  Tests that require a real
photo fixture are marked xfail when the fixture is absent so CI stays green
while development continues.
"""
from __future__ import annotations

import io
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from app.frame import load_frame
from app.pipeline import (
    PipelineError,
    decode_image,
    scale_paths_to_mm,
    _encode_pbm,
)
from app.svg import build_svg

FIXTURES = Path(__file__).parent / "fixtures"


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_png_bytes(w: int = 64, h: int = 64) -> bytes:
    """Minimal valid PNG (solid white)."""
    def chunk(name: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + name + data
        return c + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    # Image data: each row is filter byte 0 + RGB pixels
    row = b"\x00" + b"\xff" * (w * 3)
    raw = row * h
    idat = zlib.compress(raw)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


# ── frame loading ─────────────────────────────────────────────────────────────

def test_load_default_frame():
    frame = load_frame("default")
    assert frame.width_mm > 0
    assert frame.height_mm > 0
    assert len(frame.markers) == 4
    assert frame.marker_ids == [0, 1, 2, 3]


def test_load_nonexistent_frame():
    with pytest.raises(FileNotFoundError):
        load_frame("nonexistent_xyzzy")


# ── decode ────────────────────────────────────────────────────────────────────

def test_decode_valid_png():
    img = decode_image(_make_png_bytes(100, 80))
    assert img.shape == (80, 100, 3)


def test_decode_invalid_bytes():
    with pytest.raises(PipelineError) as exc_info:
        decode_image(b"not an image at all")
    assert exc_info.value.stage == "decode"


# ── PBM encoding ──────────────────────────────────────────────────────────────

def test_pbm_header():
    binary = np.zeros((8, 8), dtype=np.uint8)
    pbm = _encode_pbm(binary)
    assert pbm.startswith(b"P4\n8 8\n")


def test_pbm_black_pixel():
    binary = np.zeros((8, 8), dtype=np.uint8)
    binary[0, 0] = 255  # one black pixel at TL
    pbm = _encode_pbm(binary)
    header_end = pbm.index(b"\n", pbm.index(b"\n") + 1) + 1
    data = pbm[header_end:]
    # First byte: bit 7 = pixel (0,0) = 1 → 0x80
    assert data[0] == 0x80


# ── scale_paths_to_mm ─────────────────────────────────────────────────────────
#
# Combined scale is 1/(POTRACE_SUBPIXEL × PX_PER_MM) = 1/100.  Output is a
# polyline path with only M/L/Z commands (no Béziers), after Douglas-Peucker.

def test_scale_paths_triangle_absolute():
    # A triangle in raw potrace coords; expect 3 vertices in mm with Y flipped.
    out = scale_paths_to_mm(
        ["M 100 200 L 300 400 L 100 400 Z"], height_mm=120.0
    )
    assert out[0].startswith("M ") and out[0].endswith(" Z")
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", out[0])]
    # M abs: (100/100, 120-200/100) = (1.0, 118.0)
    assert nums[0] == pytest.approx(1.0)
    assert nums[1] == pytest.approx(118.0)
    # L abs: (300/100, 120-400/100) = (3.0, 116.0)
    assert nums[2] == pytest.approx(3.0)
    assert nums[3] == pytest.approx(116.0)
    # L abs: (100/100, 120-400/100) = (1.0, 116.0)
    assert nums[4] == pytest.approx(1.0)
    assert nums[5] == pytest.approx(116.0)


def test_scale_paths_relative_lineto():
    # potrace mostly emits relative; relative dy is sign-flipped on the way to mm.
    out = scale_paths_to_mm(
        ["M 0 1200 l 100 -100 l 100 100 Z"], height_mm=120.0
    )
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", out[0])]
    # M abs: (0, 120-12=108)
    assert nums[0] == pytest.approx(0.0)
    assert nums[1] == pytest.approx(108.0)
    # l rel: pen += (1.0, 1.0)  → (1.0, 109.0)
    assert nums[2] == pytest.approx(1.0)
    assert nums[3] == pytest.approx(109.0)
    # l rel: pen += (1.0, -1.0) → (2.0, 108.0)
    assert nums[4] == pytest.approx(2.0)
    assert nums[5] == pytest.approx(108.0)


def test_scale_paths_simplify_drops_collinear():
    # 5 collinear points on a triangle's edge — Douglas-Peucker should drop them.
    # All Y values match in raw potrace, so after flip they still match.
    out = scale_paths_to_mm(
        ["M 0 0 L 100 0 L 200 0 L 300 0 L 300 100 L 0 100 Z"], height_mm=120.0
    )
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", out[0])]
    # Original is 6 vertices; after simplify the 3 collinear points on the top
    # edge should collapse to 2, leaving 4 vertices.
    assert len(nums) // 2 <= 5  # 4 unique vertices, possibly with closing repeat


# ── API integration (no real photo) ─────────────────────────────────────────

def test_api_bad_image():
    """POST with garbage bytes → 422 decode."""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.post(
        "/trace",
        files={"photo": ("test.jpg", b"garbage", "image/jpeg")},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["stage"] == "decode"


def test_api_no_markers():
    """Solid white image → markers not found → 422 markers."""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    png = _make_png_bytes(200, 200)
    resp = client.post(
        "/trace",
        files={"photo": ("test.png", png, "image/png")},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["stage"] == "markers"


def test_healthz():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.text == "ok"


# ── fixture-based accuracy (§14 item 1) ──────────────────────────────────────

@pytest.mark.skipif(
    not (FIXTURES / "frame_with_100mm_line.jpg").exists(),
    reason="Fixture photo not present",
)
def test_100mm_line_accuracy():
    from app.pipeline import run_pipeline

    frame = load_frame("default")
    data = (FIXTURES / "frame_with_100mm_line.jpg").read_bytes()
    paths_mm = run_pipeline(data, frame)
    svg = build_svg(paths_mm, frame.width_mm, frame.height_mm)

    # Parse all numbers from path data; find longest horizontal span
    all_x = []
    for path in paths_mm:
        coords = re.findall(r"[-\d.]+", path)
        for i in range(0, len(coords) - 1, 2):
            try:
                all_x.append(float(coords[i]))
            except ValueError:
                pass
    span = max(all_x) - min(all_x)
    assert abs(span - 100.0) <= 0.5, f"Expected ~100mm line, got {span:.2f}mm"
