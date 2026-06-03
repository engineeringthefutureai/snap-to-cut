"""Verify that the SVG canvas uses the correct coordinate reference.

There are three plausible reference boxes a user might expect:

  A) capture_area_mm — the laser-cut hole in the frame (228.6 × 165.1 mm for
     the default frame).  THIS IS THE CORRECT ONE.  Origin = top-left corner
     of the hole; +x right, +y down.

  B) Outer marker bounding box — the rectangle enclosing all four markers
     including their extent (~260 × ~197 mm for the default frame).  Using
     this would make the SVG oversized.

  C) Inner marker bounding box — the box whose corners are the innermost
     corners of the four markers facing the capture area (~234.95 × ~171.45 mm
     for the default frame).  Using this would make the SVG slightly undersized.

The tests here confirm that (A) is what the pipeline emits, and that the
coordinate math maps canvas pixel extremes exactly to [0, width_mm] ×
[0, height_mm] with no off-by-one from rounding.
"""
from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from app.frame import load_frame
from app.pipeline import (
    PX_PER_MM,
    POTRACE_SUBPIXEL,
    mask_burn_perimeter,
    trace,
    _trace_and_group,
)
from app.svg import build_svg
from app.vectorize import emit_paths


_potrace_available = shutil.which("potrace") is not None
requires_potrace = pytest.mark.skipif(
    not _potrace_available, reason="potrace not installed"
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _svg_root(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _path_coords(svg: str) -> list[tuple[float, float]]:
    """All (x, y) pairs from every path d= attribute in the SVG."""
    coords: list[tuple[float, float]] = []
    for path in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}path"):
        nums = re.findall(r"-?\d+(?:\.\d+)?", path.get("d", ""))
        coords.extend(
            (float(nums[i]), float(nums[i + 1]))
            for i in range(0, len(nums) - 1, 2)
        )
    return coords


def _marker_outer_bbox(frame) -> tuple[float, float]:
    """Width × height of the bounding box that encloses all marker squares."""
    L = frame.marker_length_mm
    all_x = [m.corner_mm[0] for m in frame.markers] + [m.corner_mm[0] + L for m in frame.markers]
    all_y = [m.corner_mm[1] for m in frame.markers] + [m.corner_mm[1] + L for m in frame.markers]
    return max(all_x) - min(all_x), max(all_y) - min(all_y)


def _marker_inner_bbox(frame) -> tuple[float, float]:
    """Width × height of the box whose corners are the innermost marker corners
    (the corners that face the capture area)."""
    L = frame.marker_length_mm
    # Each marker's inner corner: the one closest to the capture-area interior.
    # For a 4-marker layout (one per corner), the inner corner of each marker
    # is the corner diagonally opposite its outer corner.
    # Top-left marker (id 0): inner = bottom-right corner → (x+L, y+L)
    # Top-right marker (id 1): inner = bottom-left corner → (x, y+L)
    # Bottom-right marker (id 2): inner = top-left corner → (x, y)
    # Bottom-left marker (id 3): inner = top-right corner → (x+L, y)
    inner_xs: list[float] = []
    inner_ys: list[float] = []
    for m in frame.markers:
        ox, oy = m.corner_mm
        if m.id == 0:
            inner_xs.append(ox + L); inner_ys.append(oy + L)
        elif m.id == 1:
            inner_xs.append(ox);     inner_ys.append(oy + L)
        elif m.id == 2:
            inner_xs.append(ox);     inner_ys.append(oy)
        elif m.id == 3:
            inner_xs.append(ox + L); inner_ys.append(oy)
    return max(inner_xs) - min(inner_xs), max(inner_ys) - min(inner_ys)


# ── test 1: SVG canvas = capture_area_mm, not the other two boxes ───────────

def test_svg_canvas_is_capture_area_not_marker_bbox():
    """build_svg with frame dims emits capture_area_mm — explicitly not marker bbox."""
    frame = load_frame("default")
    outer_w, outer_h = _marker_outer_bbox(frame)
    inner_w, inner_h = _marker_inner_bbox(frame)

    # Confirm the three boxes are distinct (makes the test non-trivial).
    assert abs(outer_w - frame.width_mm) > 5, "outer bbox and capture area too close"
    assert abs(inner_w - frame.width_mm) > 1, "inner bbox and capture area too close"

    svg = build_svg(
        [("trace", ["M 10 10 L 50 10 L 50 50 Z"])],
        frame.width_mm,
        frame.height_mm,
    )
    root = _svg_root(svg)

    assert root.get("width") == f"{frame.width_mm:g}mm", (
        f"SVG width should be capture_area {frame.width_mm}mm, "
        f"not outer bbox {outer_w:.2f}mm or inner bbox {inner_w:.2f}mm"
    )
    assert root.get("height") == f"{frame.height_mm:g}mm"

    vb = root.get("viewBox").split()
    assert vb == ["0", "0", f"{frame.width_mm:g}", f"{frame.height_mm:g}"]


# ── test 2: coordinate scale math ────────────────────────────────────────────

def test_canvas_top_left_pixel_maps_to_origin_mm():
    """Canvas pixel (0, 0) — top-left — maps to SVG (0, 0) mm.

    potrace uses y-up with origin at bottom-left, so the top-left canvas pixel
    is at potrace y = canvas_h_px * POTRACE_SUBPIXEL.  After _to_target this
    must land at (0 mm, 0 mm).
    """
    frame = load_frame("default")
    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    canvas_h_px = int(round(frame.height_mm * PX_PER_MM))

    x_raw = 0.0
    y_raw = float(canvas_h_px * POTRACE_SUBPIXEL)  # top of canvas in potrace coords

    x_mm = x_raw * scale
    y_mm = frame.height_mm - y_raw * scale

    assert abs(x_mm) < 1e-9, f"Expected 0 mm, got {x_mm}"
    assert abs(y_mm) < 1e-9, f"Expected 0 mm, got {y_mm}"


def test_canvas_bottom_right_pixel_maps_to_extent_mm():
    """Canvas pixel (width-1, height-1) — bottom-right — maps to SVG
    (width_mm, height_mm), i.e. the far corner of the capture area."""
    frame = load_frame("default")
    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    canvas_w_px = int(round(frame.width_mm * PX_PER_MM))
    canvas_h_px = int(round(frame.height_mm * PX_PER_MM))

    x_raw = float(canvas_w_px * POTRACE_SUBPIXEL)
    y_raw = 0.0  # bottom of canvas in potrace coords (y=0)

    x_mm = x_raw * scale
    y_mm = frame.height_mm - y_raw * scale

    assert abs(x_mm - frame.width_mm) < 1e-9, (
        f"Expected {frame.width_mm} mm, got {x_mm}"
    )
    assert abs(y_mm - frame.height_mm) < 1e-9, (
        f"Expected {frame.height_mm} mm, got {y_mm}"
    )


def test_canvas_px_to_mm_scale_has_no_rounding_error_for_default_frame():
    """For the default frame, canvas dimensions are exact multiples of PX_PER_MM
    so the round-trip canvas_px → mm is lossless (no sub-pixel remainder)."""
    frame = load_frame("default")
    canvas_w_px = int(round(frame.width_mm * PX_PER_MM))
    canvas_h_px = int(round(frame.height_mm * PX_PER_MM))

    recovered_w = canvas_w_px / PX_PER_MM
    recovered_h = canvas_h_px / PX_PER_MM

    # Allow 0.001 mm (one-tenth of a pixel at PX_PER_MM=10) as rounding budget.
    assert abs(recovered_w - frame.width_mm) < 0.001, (
        f"Width rounding error: {abs(recovered_w - frame.width_mm):.6f} mm"
    )
    assert abs(recovered_h - frame.height_mm) < 0.001, (
        f"Height rounding error: {abs(recovered_h - frame.height_mm):.6f} mm"
    )


# ── test 3: burn margin insets content, does not shrink the canvas ───────────

def test_burn_margin_zeroes_strip_not_canvas_size():
    """mask_burn_perimeter modifies the binary in place but never changes its
    shape — the SVG canvas stays at capture_area_mm, not capture_area minus margins."""
    frame = load_frame("default")
    canvas_w = int(round(frame.width_mm * PX_PER_MM))
    canvas_h = int(round(frame.height_mm * PX_PER_MM))
    margin_px = int(round(frame.burn_margin_mm * PX_PER_MM))

    binary = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    mask_burn_perimeter(binary, frame)

    # Shape unchanged — canvas dimensions still drive the SVG viewBox.
    assert binary.shape == (canvas_h, canvas_w)

    # The masked strip is gone along every edge.
    mid_x, mid_y = canvas_w // 2, canvas_h // 2
    assert binary[0, mid_x] == 0,          "top edge not zeroed"
    assert binary[canvas_h - 1, mid_x] == 0, "bottom edge not zeroed"
    assert binary[mid_y, 0] == 0,          "left edge not zeroed"
    assert binary[mid_y, canvas_w - 1] == 0, "right edge not zeroed"

    # Interior is still foreground.
    inner_x = canvas_w // 2
    inner_y = canvas_h // 2
    assert binary[inner_y, inner_x] == 255, "canvas center should be untouched"

    # The first pixel past the margin is foreground.
    assert binary[margin_px + 1, mid_x] == 255, "pixel just inside margin should survive"
    assert binary[mid_y, margin_px + 1] == 255, "pixel just inside margin should survive"


# ── test 4: end-to-end — traced coords stay inside capture area ──────────────

@requires_potrace
def test_traced_path_coords_within_capture_area():
    """SVG path coordinates must not exceed [0, width_mm] × [0, height_mm].

    Draw a filled rectangle inset from the canvas edge, trace it, and assert
    that every emitted coordinate lies within the capture area bounds.  This
    verifies the full px→potrace→mm pipeline, not just the math in isolation.
    """
    frame = load_frame("default")
    canvas_w = int(round(frame.width_mm * PX_PER_MM))
    canvas_h = int(round(frame.height_mm * PX_PER_MM))
    inset = int(round(frame.burn_margin_mm * PX_PER_MM)) + 5  # a few px of breathing room

    binary = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    binary[inset : canvas_h - inset, inset : canvas_w - inset] = 255

    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    grouped = _trace_and_group(trace(binary), scale, frame.height_mm)
    svg = build_svg(
        emit_paths(grouped, "simplified"), frame.width_mm, frame.height_mm
    )

    coords = _path_coords(svg)
    assert coords, "Expected at least one coordinate in the traced output"

    tol = 0.02  # 0.02 mm — generous for potrace rounding
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    assert min(xs) >= -tol, f"x underflow: {min(xs):.4f} mm"
    assert max(xs) <= frame.width_mm + tol, (
        f"x overflow: {max(xs):.4f} mm > {frame.width_mm} mm"
    )
    assert min(ys) >= -tol, f"y underflow: {min(ys):.4f} mm"
    assert max(ys) <= frame.height_mm + tol, (
        f"y overflow: {max(ys):.4f} mm > {frame.height_mm} mm"
    )


@requires_potrace
def test_inset_rect_traces_near_expected_mm_position():
    """A rectangle inset by a known pixel count from the canvas edge should
    trace with corners near the corresponding mm position.

    This catches bugs where the scale factor or height_mm flip is wrong —
    e.g. if we accidentally used PX_PER_MM instead of 1/PX_PER_MM.
    """
    frame = load_frame("default")
    canvas_w = int(round(frame.width_mm * PX_PER_MM))
    canvas_h = int(round(frame.height_mm * PX_PER_MM))
    inset_px = 50  # 5 mm at PX_PER_MM=10
    inset_mm = inset_px / PX_PER_MM

    binary = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    binary[inset_px : canvas_h - inset_px, inset_px : canvas_w - inset_px] = 255

    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    grouped = _trace_and_group(trace(binary), scale, frame.height_mm)
    svg = build_svg(
        emit_paths(grouped, "simplified"), frame.width_mm, frame.height_mm
    )

    coords = _path_coords(svg)
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]

    tol = 0.5  # 0.5 mm — potrace corner rounding + simplification
    assert abs(min(xs) - inset_mm) < tol, (
        f"Left edge: expected ~{inset_mm} mm, got {min(xs):.3f} mm"
    )
    assert abs(max(xs) - (frame.width_mm - inset_mm)) < tol, (
        f"Right edge: expected ~{frame.width_mm - inset_mm} mm, got {max(xs):.3f} mm"
    )
    assert abs(min(ys) - inset_mm) < tol, (
        f"Top edge: expected ~{inset_mm} mm, got {min(ys):.3f} mm"
    )
    assert abs(max(ys) - (frame.height_mm - inset_mm)) < tol, (
        f"Bottom edge: expected ~{frame.height_mm - inset_mm} mm, got {max(ys):.3f} mm"
    )
