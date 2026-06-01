"""Assemble the cut-ready SVG per §8 of the spec."""
from __future__ import annotations

from typing import List


FILL_COLOR = "#000000"


def _paths_to_svg(path_data_list: List[str], width_mm: float, height_mm: float) -> str:
    w = f"{width_mm:g}"
    h = f"{height_mm:g}"
    vw = f"{width_mm:g}"
    vh = f"{height_mm:g}"

    path_elements = "\n    ".join(
        f'<path d="{d}"/>' for d in path_data_list
    )

    # fill-rule="evenodd" handles potrace's nested inner contours as holes
    # rather than overpaint.
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{w}mm" height="{h}mm"
     viewBox="0 0 {vw} {vh}">
  <g id="trace" fill="{FILL_COLOR}" fill-rule="evenodd" stroke="none">
    {path_elements}
  </g>
</svg>"""


def build_svg(path_data_list: List[str], width_mm: float, height_mm: float) -> str:
    return _paths_to_svg(path_data_list, width_mm, height_mm)
