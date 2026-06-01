#!/usr/bin/env python3
"""Generate frames/<name>.json and frames/<name>.svg from one source of truth.

The frame is a picture-frame-shaped piece of material:

  * Outer rectangle with slightly rounded corners (cut layer).
  * Inner rectangle with sharp corners — the working-area cutout (cut layer).
  * Four ArUco markers centred in the four corner squares of the border
    (engrave layer, black cells only).

``corner_mm`` in the JSON is each marker's *actual* top-left corner in
capture-area coordinates (mm-(0,0) at the working-area TL).  Markers sit fully
outside the working area; the inset from the outer edge equals
``(frame_thickness − marker_size) / 2``.

Usage::

    python scripts/make_frame.py
    python scripts/make_frame.py --width-in 12 --height-in 9
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = REPO_ROOT / "frames"

ARUCO_DICT_NAME = "DICT_4X4_50"
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

IN_TO_MM = 25.4
MARKER_GRID = 6  # 4×4 payload + 1-cell border on each side


# ── Geometry ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FrameDimensions:
    """All dimensions in mm.  ``inset`` is the gap between frame outer edge
    and marker outer edge (= half the slack inside the border)."""
    width: float
    height: float
    border: float
    marker: float
    corner_radius: float
    burn_margin: float

    @property
    def outer_w(self) -> float:
        return self.width + 2 * self.border

    @property
    def outer_h(self) -> float:
        return self.height + 2 * self.border

    @property
    def inset(self) -> float:
        return (self.border - self.marker) / 2.0

    def marker_tls_capture(self) -> List[Tuple[float, float]]:
        """Marker top-lefts in capture-area coords (mm-(0,0) at working-area TL).
        Order: TL, TR, BR, BL of the frame border."""
        x_left = -self.border + self.inset
        x_right = self.width + self.inset
        y_top = -self.border + self.inset
        y_bot = self.height + self.inset
        return [
            (x_left,  y_top),
            (x_right, y_top),
            (x_right, y_bot),
            (x_left,  y_bot),
        ]


# ── JSON output ─────────────────────────────────────────────────────────────

def _round_mm(v: float) -> float:
    """Round to 0.001 mm — well below laser kerf, kills float-repr noise."""
    return round(v, 3)


def _build_spec(dim: FrameDimensions, name: str) -> dict:
    markers_tl = dim.marker_tls_capture()
    return {
        "name": name,
        "aruco_dict": ARUCO_DICT_NAME,
        "marker_length_mm": _round_mm(dim.marker),
        "surface": "wood",
        "burn_margin_mm": _round_mm(dim.burn_margin),
        "markers": [
            {"id": i, "corner_mm": [_round_mm(x), _round_mm(y)]}
            for i, (x, y) in enumerate(markers_tl)
        ],
        "capture_area_mm": {
            "width": _round_mm(dim.width),
            "height": _round_mm(dim.height),
        },
    }


# ── SVG output ──────────────────────────────────────────────────────────────

def _marker_bits(aruco_dict, marker_id: int) -> np.ndarray:
    """Return a (MARKER_GRID, MARKER_GRID) 0/1 array — the full marker
    pattern including its 1-cell black border.  1 = black cell."""
    img = np.zeros((MARKER_GRID, MARKER_GRID), dtype=np.uint8)
    cv2.aruco.generateImageMarker(aruco_dict, marker_id, MARKER_GRID, img, 1)
    return (img == 0).astype(np.uint8)


def _cut_layer_svg(dim: FrameDimensions) -> List[str]:
    """Two rectangles: outer (rounded) and inner (sharp cutout)."""
    return [
        f'<rect x="0" y="0" width="{dim.outer_w:g}" height="{dim.outer_h:g}" '
        f'rx="{dim.corner_radius:g}" ry="{dim.corner_radius:g}" '
        f'fill="none" stroke="#ff0000" stroke-width="0.1"/>',
        f'<rect x="{dim.border:g}" y="{dim.border:g}" '
        f'width="{dim.width:g}" height="{dim.height:g}" '
        f'fill="none" stroke="#ff0000" stroke-width="0.1"/>',
    ]


def _engrave_layer_svg(dim: FrameDimensions, aruco_dict) -> List[str]:
    """One <rect> per black marker cell across all four markers."""
    elements: List[str] = []
    cell = dim.marker / MARKER_GRID
    for marker_id, (mx, my) in enumerate(dim.marker_tls_capture()):
        bits = _marker_bits(aruco_dict, marker_id)
        # Convert capture-area TL → paper-coords TL (outer-frame origin).
        paper_x = mx + dim.border
        paper_y = my + dim.border
        for row in range(MARKER_GRID):
            for col in range(MARKER_GRID):
                if bits[row, col]:
                    x = paper_x + col * cell
                    y = paper_y + row * cell
                    elements.append(
                        f'<rect x="{x:.4f}" y="{y:.4f}" '
                        f'width="{cell:.4f}" height="{cell:.4f}" '
                        f'fill="#000000" stroke="none"/>'
                    )
    return elements


def _assemble_svg(dim: FrameDimensions, aruco_dict) -> str:
    cut = _cut_layer_svg(dim)
    engrave = _engrave_layer_svg(dim, aruco_dict)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg"',
        f'     width="{dim.outer_w:g}mm" height="{dim.outer_h:g}mm"',
        f'     viewBox="0 0 {dim.outer_w:g} {dim.outer_h:g}">',
        "  <!-- Cut layer: outer rounded rect + inner sharp cutout -->",
        '  <g id="cut">',
        *(f"    {el}" for el in cut),
        "  </g>",
        "  <!-- Engrave layer: ArUco markers (black cells only) -->",
        '  <g id="engrave">',
        *(f"    {el}" for el in engrave),
        "  </g>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


# ── Top-level generator ─────────────────────────────────────────────────────

def generate(
    width_in: float = 9.0,
    height_in: float = 6.5,
    frame_in: float = 0.75,
    marker_in: float = 0.5,
    corner_radius_in: float = 0.118,   # ~3 mm; under 1/8 in so the curve doesn't nibble the marker
    burn_margin_in: float = 0.25,
    name: str = "default",
) -> None:
    if marker_in > frame_in:
        raise SystemExit(
            f"marker ({marker_in} in) cannot exceed frame thickness ({frame_in} in)"
        )

    dim = FrameDimensions(
        width=width_in * IN_TO_MM,
        height=height_in * IN_TO_MM,
        border=frame_in * IN_TO_MM,
        marker=marker_in * IN_TO_MM,
        corner_radius=corner_radius_in * IN_TO_MM,
        burn_margin=burn_margin_in * IN_TO_MM,
    )

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    json_path = FRAMES_DIR / f"{name}.json"
    json_path.write_text(json.dumps(_build_spec(dim, name), indent=2) + "\n")
    print(f"Wrote {json_path}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    svg_path = FRAMES_DIR / f"{name}.svg"
    svg_path.write_text(_assemble_svg(dim, aruco_dict))
    print(f"Wrote {svg_path}")

    print(
        f"Outer frame: {dim.outer_w / IN_TO_MM:.3f} × {dim.outer_h / IN_TO_MM:.3f} in "
        f"({dim.outer_w:.3f} × {dim.outer_h:.3f} mm)"
    )
    print(
        f"Working area: {width_in:.3f} × {height_in:.3f} in "
        f"({dim.width:.3f} × {dim.height:.3f} mm)"
    )
    print(
        f"Border: {frame_in:.3f} in  |  markers: {marker_in:.3f} in centered  "
        f"|  burn margin: {burn_margin_in:.3f} in"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Generate cut-frame JSON + SVG")
    p.add_argument("--width-in", type=float, default=9.0,
                   help="Working-area width in inches (default 9; fits US Letter landscape)")
    p.add_argument("--height-in", type=float, default=6.5,
                   help="Working-area height in inches (default 6.5; fits US Letter landscape)")
    p.add_argument("--frame-in", type=float, default=0.75,
                   help="Frame border thickness in inches (default 0.75)")
    p.add_argument("--marker-in", type=float, default=0.5,
                   help="Marker side length in inches (default 0.5)")
    p.add_argument("--corner-radius-in", type=float, default=0.118,
                   help="Outer corner rounding radius in inches (default ~3 mm)")
    p.add_argument("--burn-margin-in", type=float, default=0.25,
                   help="Burn-mask perimeter width in inches (default 0.25)")
    p.add_argument("--name", default="default",
                   help="Output basename: writes <name>.json + <name>.svg")
    args = p.parse_args()
    generate(
        width_in=args.width_in,
        height_in=args.height_in,
        frame_in=args.frame_in,
        marker_in=args.marker_in,
        corner_radius_in=args.corner_radius_in,
        burn_margin_in=args.burn_margin_in,
        name=args.name,
    )


if __name__ == "__main__":
    main()
