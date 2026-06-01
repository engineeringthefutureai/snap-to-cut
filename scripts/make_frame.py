#!/usr/bin/env python3
"""Generate frames/default.json and frames/default.svg from a single source.

Both artifacts share the same geometry so they cannot drift from each other.

Usage:
    python scripts/make_frame.py [--paper a4|letter] [--marker-mm 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = REPO_ROOT / "frames"

PAPER_SIZES = {
    "a4":     (297.0, 210.0),  # landscape
    "letter": (279.4, 215.9),
}

ARUCO_DICT_NAME = "DICT_4X4_50"
ARUCO_DICT_ID   = cv2.aruco.DICT_4X4_50

MARGIN_MM = 15.0       # gap between paper edge and marker corner
QUIET_MM  = 3.0        # white border around each marker


def _cell_polygons(
    origin: np.ndarray, size_mm: float, bits: np.ndarray
) -> list[tuple[float, float, float, float]]:
    """Return (x, y, w, h) in mm for each black cell in a 4x4 ArUco marker."""
    n = bits.shape[0]
    cell = size_mm / n
    rects = []
    for r in range(n):
        for c in range(n):
            if bits[r, c]:
                x = origin[0] + c * cell
                y = origin[1] + r * cell
                rects.append((x, y, cell, cell))
    return rects


def _marker_bits(aruco_dict: cv2.aruco.Dictionary, marker_id: int, n: int = 6) -> np.ndarray:
    """Return (n×n) array of 0/1 — the whole marker image (quiet zone included).

    ArUco 4×4 marker = 6×6 with 1-cell border.
    We want only the inner 4×4 payload (and the 1-cell black border).
    For engraving we engrave the border too (it's part of the marker).
    So we return the full n×n image from drawMarker.
    """
    img = np.zeros((n, n), dtype=np.uint8)
    cv2.aruco.generateImageMarker(aruco_dict, marker_id, n, img, 1)
    # img: 0=black cell, 255=white cell  (inverted vs what we want for "is black")
    return (img == 0).astype(np.uint8)


def generate(paper: str = "a4", marker_mm: float = 30.0, name: str = "default-a4") -> None:
    paper_w, paper_h = PAPER_SIZES[paper]
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    # Capture area = paper minus margins on each side
    cap_w = paper_w - 2 * MARGIN_MM - 2 * marker_mm
    cap_h = paper_h - 2 * MARGIN_MM - 2 * marker_mm

    # Marker top-left corners in capture-area coordinates
    # (origin at capture area TL, +x right, +y down)
    marker_tl = [
        (0.0,           0.0),            # id 0: top-left
        (cap_w,         0.0),            # id 1: top-right
        (cap_w,         cap_h),          # id 2: bottom-right
        (0.0,           cap_h),          # id 3: bottom-left
    ]

    markers = [
        {"id": i, "corner_mm": list(marker_tl[i])}
        for i in range(4)
    ]

    # ── Write JSON ────────────────────────────────────────────────────────────
    spec = {
        "name": name,
        "aruco_dict": ARUCO_DICT_NAME,
        "marker_length_mm": marker_mm,
        "surface": "paper",
        "markers": markers,
        "capture_area_mm": {"width": cap_w, "height": cap_h},
    }
    json_path = FRAMES_DIR / f"{name.split('-')[0]}.json"
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"Wrote {json_path}")

    # ── Write SVG ─────────────────────────────────────────────────────────────
    # Paper origin is (0,0).
    # Marker TL in paper coords = MARGIN_MM + marker_mm offset
    # (the capture area starts at MARGIN_MM + marker_mm from paper edge)
    cap_origin_x = MARGIN_MM + marker_mm
    cap_origin_y = MARGIN_MM + marker_mm

    # Marker top-lefts in paper coords
    paper_marker_tl = [
        np.array([cap_origin_x + mt[0] - marker_mm, cap_origin_y + mt[1] - marker_mm])
        for mt in marker_tl
    ]

    cut_elements: list[str] = []
    engrave_elements: list[str] = []

    # Frame outline (cut layer)
    cut_elements.append(
        f'<rect x="0" y="0" width="{paper_w:g}" height="{paper_h:g}" '
        f'fill="none" stroke="#000000" stroke-width="0.1"/>'
    )

    # Optional capture-area indicator (cut layer, dashed)
    cut_elements.append(
        f'<rect x="{cap_origin_x:g}" y="{cap_origin_y:g}" '
        f'width="{cap_w:g}" height="{cap_h:g}" '
        f'fill="none" stroke="#000000" stroke-width="0.1" '
        f'stroke-dasharray="2 2"/>'
    )

    for marker_id in range(4):
        origin = paper_marker_tl[marker_id]
        bits = _marker_bits(aruco_dict, marker_id, n=6)

        # Each cell is marker_mm/6 wide
        cell = marker_mm / 6.0

        for r in range(6):
            for c in range(6):
                if bits[r, c]:
                    x = origin[0] + c * cell
                    y = origin[1] + r * cell
                    engrave_elements.append(
                        f'<rect x="{x:.4f}" y="{y:.4f}" '
                        f'width="{cell:.4f}" height="{cell:.4f}" '
                        f'fill="#000000" stroke="none"/>'
                    )

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg"',
        f'     width="{paper_w:g}mm" height="{paper_h:g}mm"',
        f'     viewBox="0 0 {paper_w:g} {paper_h:g}">',
        '  <!-- Cut layer: frame outline -->',
        '  <g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">',
    ]
    # Re-render cut elements with red stroke
    cut_red = [e.replace('stroke="#000000"', 'stroke="#ff0000"') for e in cut_elements]
    svg_lines += [f'    {e}' for e in cut_red]
    svg_lines += [
        '  </g>',
        '  <!-- Engrave layer: marker black cells only -->',
        '  <g id="engrave" fill="#000000" stroke="none">',
    ]
    svg_lines += [f'    {e}' for e in engrave_elements]
    svg_lines += ['  </g>', '</svg>']

    svg_text = "\n".join(svg_lines) + "\n"
    svg_path = FRAMES_DIR / f"{name.split('-')[0]}.svg"
    svg_path.write_text(svg_text)
    print(f"Wrote {svg_path}")
    print(f"Capture area: {cap_w:.1f} x {cap_h:.1f} mm")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frame JSON + SVG")
    parser.add_argument("--paper", choices=list(PAPER_SIZES), default="a4")
    parser.add_argument("--marker-mm", type=float, default=30.0)
    args = parser.parse_args()
    name = f"default-{args.paper}"
    generate(paper=args.paper, marker_mm=args.marker_mm, name=name)


if __name__ == "__main__":
    main()
