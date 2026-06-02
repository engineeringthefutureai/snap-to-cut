"""Assemble the cut-ready SVG per §8 of the spec."""
from __future__ import annotations

from typing import List, Tuple


FILL_COLOR = "#000000"
STROKE_COLOR = "#000000"
STROKE_WIDTH_MM = 0.5  # cosmetic; laser software reads path geometry, not width

SvgPathGroup = Tuple[str, List[str]]  # (group_id, [path_data, ...])


def build_svg(
    groups: List[SvgPathGroup],
    width_mm: float,
    height_mm: float,
    *,
    stroke: bool = False,
) -> str:
    """Emit one `<g id="...">` per non-empty group.

    `groups` is a list of `(group_id, [path_data, ...])` tuples.  Each path
    data string becomes one `<path>` element inside the group.  Empty groups
    are skipped — the caller doesn't have to pre-filter.

    ``stroke=True`` renders paths as hairlines (fill=none, stroke=0.1 mm),
    suitable for outline-only layers where filled shapes would be misleading.
    Stroke width is cosmetic — laser software ignores it and cuts the path
    centerline regardless.
    """
    w = f"{width_mm:g}"
    h = f"{height_mm:g}"
    g_attrs = (
        f'fill="none" stroke="{STROKE_COLOR}" stroke-width="{STROKE_WIDTH_MM}"'
        if stroke else
        f'fill="{FILL_COLOR}" fill-rule="evenodd" stroke="none"'
    )

    group_xml: List[str] = []
    for group_id, paths in groups:
        paths = [p for p in paths if p]
        if not paths:
            continue
        path_elements = "\n    ".join(f'<path d="{d}"/>' for d in paths)
        group_xml.append(
            f'  <g id="{group_id}" {g_attrs}>\n'
            f"    {path_elements}\n"
            f"  </g>"
        )

    body = "\n".join(group_xml)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        f'     width="{w}mm" height="{h}mm"\n'
        f'     viewBox="0 0 {w} {h}">\n'
        f"{body}\n"
        "</svg>"
    )
