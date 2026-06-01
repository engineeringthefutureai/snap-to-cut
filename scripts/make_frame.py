#!/usr/bin/env python3
"""Generate frames/<name>.json and frames/<name>.svg from one source.

The frame is a picture-frame-shaped piece of material with:
  * Outer rectangle with slightly rounded corners (cut layer)
  * Inner rectangle with sharp corners — the working-area cutout (cut layer)
  * Four ArUco markers, centered in the four corner squares of the border
    (engrave layer, black cells only)

`corner_mm` in the JSON is each marker's *actual* top-left corner in
capture-area coordinates (mm-(0,0) at the working-area TL).  Markers sit
fully outside the working area; the inset from the outer edge equals
(frame_thickness − marker_size) / 2.

Usage:
    python scripts/make_frame.py
    python scripts/make_frame.py --width-in 12 --height-in 9
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = REPO_ROOT / "frames"

ARUCO_DICT_NAME = "DICT_4X4_50"
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

IN_TO_MM = 25.4


def _marker_bits(
    aruco_dict: cv2.aruco.Dictionary, marker_id: int, n: int = 6
) -> np.ndarray:
    """Return an n×n 0/1 array — the full marker pattern (including its
    1-cell black border).  0 = white cell, 1 = black cell."""
    img = np.zeros((n, n), dtype=np.uint8)
    cv2.aruco.generateImageMarker(aruco_dict, marker_id, n, img, 1)
    return (img == 0).astype(np.uint8)


def generate(
    width_in: float = 9.0,
    height_in: float = 6.5,
    frame_in: float = 0.75,
    marker_in: float = 0.5,
    corner_radius_in: float = 0.118,   # ~3 mm; just under 1/8 in so the curve doesn't nibble the marker
    burn_margin_in: float = 0.25,
    name: str = "default",
) -> None:
    width_mm = width_in * IN_TO_MM
    height_mm = height_in * IN_TO_MM
    frame_mm = frame_in * IN_TO_MM
    marker_mm = marker_in * IN_TO_MM
    corner_radius_mm = corner_radius_in * IN_TO_MM
    burn_margin_mm = burn_margin_in * IN_TO_MM

    if marker_mm > frame_mm:
        raise SystemExit(
            f"marker ({marker_in} in) cannot exceed frame thickness ({frame_in} in)"
        )

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    # Inset from frame outer edge to marker outer edge: half the leftover slack.
    inset_mm = (frame_mm - marker_mm) / 2.0

    # Marker top-lefts in capture-area coords (mm-(0,0) at working-area TL).
    markers_tl = [
        (-frame_mm + inset_mm, -frame_mm + inset_mm),      # M0 — frame TL corner
        ( width_mm  + inset_mm, -frame_mm + inset_mm),     # M1 — frame TR corner
        ( width_mm  + inset_mm,  height_mm + inset_mm),    # M2 — frame BR corner
        (-frame_mm + inset_mm,  height_mm + inset_mm),     # M3 — frame BL corner
    ]

    # ── JSON ────────────────────────────────────────────────────────────────
    # Round to 0.001 mm: well below laser kerf, kills float-repr noise.
    r = lambda v: round(v, 3)
    spec = {
        "name": name,
        "aruco_dict": ARUCO_DICT_NAME,
        "marker_length_mm": r(marker_mm),
        "surface": "wood",
        "burn_margin_mm": r(burn_margin_mm),
        "markers": [
            {"id": i, "corner_mm": [r(tl[0]), r(tl[1])]}
            for i, tl in enumerate(markers_tl)
        ],
        "capture_area_mm": {"width": r(width_mm), "height": r(height_mm)},
    }
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = FRAMES_DIR / f"{name}.json"
    json_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"Wrote {json_path}")

    # ── SVG ─────────────────────────────────────────────────────────────────
    # Paper coords: outer frame TL = (0, 0).  Capture-area coords add
    # (frame_mm, frame_mm) to reach paper coords.
    paper_w = width_mm + 2 * frame_mm
    paper_h = height_mm + 2 * frame_mm

    cut_elements: list[str] = [
        # Outer rounded rectangle.
        f'<rect x="0" y="0" width="{paper_w:g}" height="{paper_h:g}" '
        f'rx="{corner_radius_mm:g}" ry="{corner_radius_mm:g}" '
        f'fill="none" stroke="#ff0000" stroke-width="0.1"/>',
        # Inner sharp cutout (the working area).
        f'<rect x="{frame_mm:g}" y="{frame_mm:g}" '
        f'width="{width_mm:g}" height="{height_mm:g}" '
        f'fill="none" stroke="#ff0000" stroke-width="0.1"/>',
    ]

    engrave_elements: list[str] = []
    for marker_id, mt in enumerate(markers_tl):
        paper_tl_x = mt[0] + frame_mm
        paper_tl_y = mt[1] + frame_mm
        bits = _marker_bits(aruco_dict, marker_id, n=6)
        cell = marker_mm / 6.0
        for r in range(6):
            for c in range(6):
                if bits[r, c]:
                    x = paper_tl_x + c * cell
                    y = paper_tl_y + r * cell
                    engrave_elements.append(
                        f'<rect x="{x:.4f}" y="{y:.4f}" '
                        f'width="{cell:.4f}" height="{cell:.4f}" '
                        f'fill="#000000" stroke="none"/>'
                    )

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg"',
        f'     width="{paper_w:g}mm" height="{paper_h:g}mm"',
        f'     viewBox="0 0 {paper_w:g} {paper_h:g}">',
        '  <!-- Cut layer: outer rounded rect + inner sharp cutout -->',
        '  <g id="cut">',
    ]
    svg_lines += [f"    {e}" for e in cut_elements]
    svg_lines += [
        "  </g>",
        "  <!-- Engrave layer: ArUco markers (black cells only) -->",
        '  <g id="engrave">',
    ]
    svg_lines += [f"    {e}" for e in engrave_elements]
    svg_lines += ["  </g>", "</svg>"]

    svg_path = FRAMES_DIR / f"{name}.svg"
    svg_path.write_text("\n".join(svg_lines) + "\n")
    print(f"Wrote {svg_path}")
    print(
        f"Outer frame: {paper_w / IN_TO_MM:.3f} × {paper_h / IN_TO_MM:.3f} in "
        f"({paper_w:.3f} × {paper_h:.3f} mm)"
    )
    print(
        f"Working area: {width_in:.3f} × {height_in:.3f} in "
        f"({width_mm:.3f} × {height_mm:.3f} mm)"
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
