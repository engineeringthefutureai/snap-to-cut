"""Tests for app.pipeline.

Fixture-based accuracy tests (CLAUDE.md §14) live here.  Tests that need
real photo fixtures skip when the fixture isn't checked in.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.frame import load_frame
from app.main import app
from app.pipeline import PipelineError, decode_image, _encode_pbm
from app.svg import build_svg
from app.vectorize import emit_paths

FIXTURES = Path(__file__).parent / "fixtures"


# ── helpers ─────────────────────────────────────────────────────────────────

def _make_solid_white_png(w: int = 64, h: int = 64) -> bytes:
    """Minimal valid PNG, solid white — just enough to round-trip a decode."""

    def chunk(name: bytes, data: bytes) -> bytes:
        size_and_name = struct.pack(">I", len(data)) + name + data
        crc = struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        return size_and_name + crc

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    row = b"\x00" + b"\xff" * (w * 3)
    idat = zlib.compress(row * h)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# ── frame loading ───────────────────────────────────────────────────────────

def test_load_default_frame():
    frame = load_frame("default")
    assert frame.width_mm > 0
    assert frame.height_mm > 0
    assert len(frame.markers) == 4
    assert frame.marker_ids == [0, 1, 2, 3]


def test_load_nonexistent_frame():
    with pytest.raises(FileNotFoundError):
        load_frame("nonexistent_xyzzy")


# ── stage 1: decode ─────────────────────────────────────────────────────────

def test_decode_valid_png():
    img = decode_image(_make_solid_white_png(100, 80))
    assert img.shape == (80, 100, 3)


def test_decode_invalid_bytes_raises_with_stage():
    with pytest.raises(PipelineError) as exc_info:
        decode_image(b"not an image at all")
    assert exc_info.value.stage == "decode"


# ── stage 6: PBM encoding ──────────────────────────────────────────────────

def test_pbm_header_matches_dimensions():
    binary = np.zeros((8, 8), dtype=np.uint8)
    pbm = _encode_pbm(binary)
    assert pbm.startswith(b"P4\n8 8\n")


def test_pbm_packs_top_left_pixel_into_high_bit():
    binary = np.zeros((8, 8), dtype=np.uint8)
    binary[0, 0] = 255
    pbm = _encode_pbm(binary)
    header_end = pbm.index(b"\n", pbm.index(b"\n") + 1) + 1
    # First byte of data: bit 7 (MSB) = pixel (0, 0) → 0x80.
    assert pbm[header_end] == 0x80


# ── API integration (no real photo required) ────────────────────────────────

def test_trace_endpoint_rejects_bad_image_bytes(client):
    resp = client.post(
        "/trace",
        files={"photo": ("test.jpg", b"garbage", "image/jpeg")},
    )
    assert resp.status_code == 422
    assert resp.json()["stage"] == "decode"


def test_trace_endpoint_rejects_image_without_markers(client):
    png = _make_solid_white_png(200, 200)
    resp = client.post("/trace", files={"photo": ("test.png", png, "image/png")})
    assert resp.status_code == 422
    assert resp.json()["stage"] == "markers"


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.text == "ok"


def test_frame_svg_download(client):
    resp = client.get("/frame.svg")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")
    assert "snap-to-cut-frame-default.svg" in resp.headers["content-disposition"]
    assert "<svg" in resp.text


def test_frame_svg_rejects_missing_and_traversal(client):
    assert client.get("/frame.svg?frame=nonexistent").status_code == 404
    assert client.get("/frame.svg?frame=../etc/passwd").status_code == 400


# ── fixture-based accuracy (CLAUDE.md §14 item 1) ──────────────────────────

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
    build_svg(groups, frame.width_mm, frame.height_mm)  # smoke-check

    xs = [
        float(x)
        for _, paths in groups
        for path in paths
        for x in re.findall(r"[-\d.]+", path)[::2]   # every other token: x's
    ]
    span = max(xs) - min(xs)
    assert abs(span - 100.0) <= 0.5, f"Expected ~100 mm line, got {span:.2f} mm"
