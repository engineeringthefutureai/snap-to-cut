"""Tests for app.vectorize: Bézier flatten, simplify, fit, emit.

These tests don't need cv2 or potrace — they operate directly on synthetic
SVG ``d=`` strings, so they run anywhere shapely + numpy are installed.
"""
from __future__ import annotations

import math
import re
from typing import List

import pytest

from app.vectorize import (
    BEZIER_SAMPLES_PER_CURVE,
    CircleFit,
    GroupedPolys,
    SIMPLIFY_TOLERANCE_MM,
    bezier_path_to_polylines,
    emit_paths,
    fit_circle,
    simplify_polylines,
)


# Bake potrace's group transform into the scale: potrace emits values in
# deci-pixels (factor 10) and the pipeline runs at PX_PER_MM=10 → 1/100.
_PIPELINE_SCALE = 1.0 / (10.0 * 10.0)


def _floats(s: str) -> List[float]:
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", s)]


def _to_groups(
    raw_paths: List[str], height_mm: float, mode: str = "simplified"
) -> List:
    grouped: GroupedPolys = []
    for d in raw_paths:
        polys = bezier_path_to_polylines(
            d,
            scale=_PIPELINE_SCALE,
            height_mm=height_mm,
            samples_per_curve=BEZIER_SAMPLES_PER_CURVE,
        )
        polys = simplify_polylines(polys, SIMPLIFY_TOLERANCE_MM)
        if polys:
            grouped.append(polys)
    return emit_paths(grouped, mode)


# ── flattening + simplification ──────────────────────────────────────────────

def test_absolute_triangle_keeps_three_vertices_and_flips_y():
    groups = _to_groups(["M 100 200 L 300 400 L 100 400 Z"], height_mm=120.0)
    assert len(groups) == 1
    group_id, paths = groups[0]
    assert group_id == "trace"
    assert paths[0].startswith("M ") and paths[0].endswith(" Z")
    # M abs → (1.0, 118.0); L → (3.0, 116.0); L → (1.0, 116.0)
    assert _floats(paths[0])[:6] == pytest.approx(
        [1.0, 118.0, 3.0, 116.0, 1.0, 116.0]
    )


def test_relative_lineto_tracks_pen_position():
    groups = _to_groups(["M 0 1200 l 100 -100 l 100 100 Z"], height_mm=120.0)
    paths = groups[0][1]
    # M abs → (0, 108); l rel +(1,1) → (1, 109); l rel +(1,-1) → (2, 108)
    assert _floats(paths[0])[:6] == pytest.approx(
        [0.0, 108.0, 1.0, 109.0, 2.0, 108.0]
    )


def test_simplify_drops_collinear_points():
    # 6 input vertices: 3 of them collinear on the top edge.
    groups = _to_groups(
        ["M 0 0 L 100 0 L 200 0 L 300 0 L 300 100 L 0 100 Z"],
        height_mm=120.0,
    )
    paths = groups[0][1]
    # After Douglas-Peucker the collinear ones collapse → ≤ 5 vertices.
    assert len(_floats(paths[0])) // 2 <= 5


# ── primitive fit + emit ─────────────────────────────────────────────────────

def test_emit_primitives_split_separates_groups():
    n = 60
    parts = [f"M {1200:.4f} {1000:.4f}"]
    for k in range(1, n + 1):
        t = 2 * math.pi * k / n
        parts.append(
            f"L {1000 + 200 * math.cos(t):.4f} "
            f"{1000 + 200 * math.sin(t):.4f}"
        )
    parts.append("Z")
    circle_d = " ".join(parts)
    line_d = "M 100 100 L 5000 100 L 5000 110 L 100 110 Z"

    groups = dict(_to_groups([circle_d, line_d], 120.0, mode="primitives_split"))
    assert "trace" in groups and "primitives" in groups
    assert any("A " in p for p in groups["primitives"])
    assert all("A " not in p for p in groups["trace"])


def test_fit_circle_recognises_a_clean_circle():
    n = 32
    pts = [
        (5.0 + 1.0 * math.cos(2 * math.pi * k / n),
         5.0 + 1.0 * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]
    fit = fit_circle(pts)
    assert isinstance(fit, CircleFit)
    assert fit.radius == pytest.approx(1.0, abs=1e-6)
    assert fit.cx == pytest.approx(5.0, abs=1e-6)
    assert fit.cy == pytest.approx(5.0, abs=1e-6)
    assert fit.rms_residual < 1e-6


def test_fit_circle_rejects_a_thin_sliver():
    # 30-pixel-long thin strip: a phantom huge circle's arc could pass
    # through it, but the bbox/aspect gates should reject the fit.
    pts = [(x, 0.0) for x in range(0, 31)] + [(x, 0.1) for x in range(30, -1, -1)]
    assert fit_circle(pts) is None
