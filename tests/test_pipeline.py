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
    emit_paths,
    _encode_pbm,
    _potrace_path_to_polylines,
    _simplify_polylines,
    BEZIER_SAMPLES_PER_CURVE,
    POTRACE_SUBPIXEL,
    PX_PER_MM,
    SIMPLIFY_TOLERANCE_MM,
)
from app.svg import build_svg

FIXTURES = Path(__file__).parent / "fixtures"


def _raw_to_groups(raw_paths, height_mm, mode="simplified"):
    """Mirror trace_to_polylines' inner flow on synthetic potrace `d=` strings.
    Used by tests that don't want to fake a whole pipeline run."""
    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    grouped = []
    for d in raw_paths:
        polys = _potrace_path_to_polylines(
            d, height_mm, scale, BEZIER_SAMPLES_PER_CURVE
        )
        polys = _simplify_polylines(polys, SIMPLIFY_TOLERANCE_MM)
        if polys:
            grouped.append(polys)
    return emit_paths(grouped, mode)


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


# ── potrace path → mm polylines + emit ──────────────────────────────────────
#
# Combined scale is 1/(POTRACE_SUBPIXEL × PX_PER_MM) = 1/100.  emit_paths
# wraps the polylines into one (group_id, [path_data]) tuple per non-empty
# group; in "simplified" mode there is only the "trace" group.

def test_simplified_triangle_absolute():
    groups = _raw_to_groups(["M 100 200 L 300 400 L 100 400 Z"], height_mm=120.0)
    assert len(groups) == 1
    group_id, paths = groups[0]
    assert group_id == "trace"
    assert paths[0].startswith("M ") and paths[0].endswith(" Z")
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", paths[0])]
    # M abs → (1.0, 118.0); L → (3.0, 116.0); L → (1.0, 116.0)
    assert nums[:6] == pytest.approx([1.0, 118.0, 3.0, 116.0, 1.0, 116.0])


def test_simplified_relative_lineto():
    groups = _raw_to_groups(["M 0 1200 l 100 -100 l 100 100 Z"], height_mm=120.0)
    paths = groups[0][1]
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", paths[0])]
    # M abs → (0, 108); l rel +(1,1) → (1, 109); l rel +(1,-1) → (2, 108)
    assert nums[:6] == pytest.approx([0.0, 108.0, 1.0, 109.0, 2.0, 108.0])


def test_simplify_drops_collinear():
    groups = _raw_to_groups(
        ["M 0 0 L 100 0 L 200 0 L 300 0 L 300 100 L 0 100 Z"], height_mm=120.0
    )
    paths = groups[0][1]
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", paths[0])]
    # 6 input vertices → ≤5 after Douglas-Peucker (collinear top edge collapses)
    assert len(nums) // 2 <= 5


def test_emit_primitives_split_separates_groups():
    # A circle-like input that should fit a primitive, and a long polyline that
    # shouldn't.  In primitives_split mode they end up in different groups.
    import math
    n = 60
    parts = [f"M {1000 + 200:.4f} {1000:.4f}"]
    for k in range(1, n + 1):
        t = 2 * math.pi * k / n
        parts.append(f"L {1000 + 200 * math.cos(t):.4f} {1000 + 200 * math.sin(t):.4f}")
    parts.append("Z")
    circle_d = " ".join(parts)
    line_d = "M 100 100 L 5000 100 L 5000 110 L 100 110 Z"

    groups = _raw_to_groups([circle_d, line_d], height_mm=120.0, mode="primitives_split")
    by_id = dict(groups)
    assert "trace" in by_id and "primitives" in by_id
    # The fitted circle ends up in #primitives as an arc-based path; the
    # long thin contour stays in #trace as a polyline.
    assert any("A " in p for p in by_id["primitives"])
    assert all("A " not in p for p in by_id["trace"])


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
    from app.pipeline import trace_to_polylines

    frame = load_frame("default")
    data = (FIXTURES / "frame_with_100mm_line.jpg").read_bytes()
    result = trace_to_polylines(data, frame)
    groups = emit_paths(result.polylines, "simplified")
    svg = build_svg(groups, frame.width_mm, frame.height_mm)

    # Pull all X coordinates out of every emitted path, find the longest span.
    all_x = []
    for _, paths in groups:
        for path in paths:
            coords = re.findall(r"[-\d.]+", path)
            for i in range(0, len(coords) - 1, 2):
                try:
                    all_x.append(float(coords[i]))
                except ValueError:
                    pass
    span = max(all_x) - min(all_x)
    assert abs(span - 100.0) <= 0.5, f"Expected ~100mm line, got {span:.2f}mm"
