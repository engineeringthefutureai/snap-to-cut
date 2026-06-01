"""Assemble the cut-ready SVG per §8 of the spec."""
from __future__ import annotations

from typing import List


CAL_SIZE_MM = 50.0
CAL_OFFSET_MM = 5.0  # distance from top-left corner
STROKE_WIDTH = "0.1"


def _paths_to_svg(path_data_list: List[str], width_mm: float, height_mm: float) -> str:
    w = f"{width_mm:g}"
    h = f"{height_mm:g}"
    vw = f"{width_mm:g}"
    vh = f"{height_mm:g}"

    path_elements = "\n    ".join(
        f'<path d="{d}" fill="none" stroke="#000000" stroke-width="{STROKE_WIDTH}"/>'
        for d in path_data_list
    )

    cal_x = CAL_OFFSET_MM
    cal_y = CAL_OFFSET_MM

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{w}mm" height="{h}mm"
     viewBox="0 0 {vw} {vh}">
  <g id="trace" fill="none" stroke="#000000" stroke-width="{STROKE_WIDTH}">
    {path_elements}
  </g>
  <g id="calibration" fill="none" stroke="#000000" stroke-width="{STROKE_WIDTH}">
    <title>calibration {CAL_SIZE_MM:g}mm</title>
    <rect x="{cal_x:g}" y="{cal_y:g}"
          width="{CAL_SIZE_MM:g}" height="{CAL_SIZE_MM:g}"/>
  </g>
</svg>"""


def build_svg(path_data_list: List[str], width_mm: float, height_mm: float) -> str:
    return _paths_to_svg(path_data_list, width_mm, height_mm)
