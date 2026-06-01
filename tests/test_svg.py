"""Tests for SVG assembly (§8 contract)."""
import xml.etree.ElementTree as ET

from app.svg import build_svg


def _make_svg(paths=None, groups=None):
    """Build an SVG with one or more groups.  `paths` is shorthand for a
    single-group SVG; pass `groups=[(id, [paths]), ...]` for multi-group."""
    if groups is None:
        if paths is None:
            paths = ["M 10 10 L 50 10 L 50 50 L 10 50 Z"]
        groups = [("trace", paths)]
    return build_svg(groups, width_mm=263.0, height_mm=173.0)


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


def test_svg_no_calibration_group():
    svg = _make_svg()
    root = ET.fromstring(svg)
    cal_g = root.find(".//{http://www.w3.org/2000/svg}g[@id='calibration']")
    assert cal_g is None


def test_svg_no_transform_scale():
    svg = _make_svg()
    assert "transform" not in svg or "scale" not in svg


def test_svg_multi_group():
    svg = _make_svg(groups=[
        ("trace", ["M 1 1 L 2 2 Z"]),
        ("primitives", ["M 5 5 L 6 6 Z"]),
    ])
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.find(f".//{ns}g[@id='trace']") is not None
    assert root.find(f".//{ns}g[@id='primitives']") is not None


def test_svg_empty_group_skipped():
    # A group with no paths shouldn't produce an empty <g> in the output.
    svg = _make_svg(groups=[
        ("trace", ["M 1 1 L 2 2 Z"]),
        ("primitives", []),
    ])
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.find(f".//{ns}g[@id='trace']") is not None
    assert root.find(f".//{ns}g[@id='primitives']") is None
