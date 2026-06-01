"""Tests for SVG assembly (§8 contract)."""
import re
import xml.etree.ElementTree as ET

import pytest

from app.svg import build_svg, CAL_SIZE_MM


def _make_svg(paths=None):
    if paths is None:
        paths = ["M 10 10 L 50 10 L 50 50 L 10 50 Z"]
    return build_svg(paths, width_mm=263.0, height_mm=173.0)


def test_svg_width_height_in_mm():
    svg = _make_svg()
    root = ET.fromstring(svg)
    assert root.get("width") == "263mm"
    assert root.get("height") == "173mm"


def test_svg_viewbox_equals_mm_extents():
    svg = _make_svg()
    root = ET.fromstring(svg)
    vb = root.get("viewBox")
    parts = vb.split()
    assert parts == ["0", "0", "263", "173"]


def test_svg_has_trace_group():
    svg = _make_svg(["M 1 1 L 2 2 Z", "M 3 3 L 4 4 Z"])
    root = ET.fromstring(svg)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    trace_g = root.find(".//{http://www.w3.org/2000/svg}g[@id='trace']")
    assert trace_g is not None
    paths = trace_g.findall("{http://www.w3.org/2000/svg}path")
    assert len(paths) == 2


def test_svg_calibration_group_present():
    svg = _make_svg()
    root = ET.fromstring(svg)
    cal_g = root.find(".//{http://www.w3.org/2000/svg}g[@id='calibration']")
    assert cal_g is not None


def test_svg_calibration_square_50mm():
    svg = _make_svg()
    root = ET.fromstring(svg)
    cal_g = root.find(".//{http://www.w3.org/2000/svg}g[@id='calibration']")
    rect = cal_g.find("{http://www.w3.org/2000/svg}rect")
    assert rect is not None
    assert float(rect.get("width")) == pytest.approx(CAL_SIZE_MM)
    assert float(rect.get("height")) == pytest.approx(CAL_SIZE_MM)


def test_svg_calibration_title():
    svg = _make_svg()
    root = ET.fromstring(svg)
    cal_g = root.find(".//{http://www.w3.org/2000/svg}g[@id='calibration']")
    title = cal_g.find("{http://www.w3.org/2000/svg}title")
    assert title is not None
    assert "50" in title.text
    assert "mm" in title.text.lower()


def test_svg_no_transform_scale():
    svg = _make_svg()
    assert "transform" not in svg or "scale" not in svg
