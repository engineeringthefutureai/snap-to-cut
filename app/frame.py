"""Load and validate frame-configuration JSON.

A frame defines the geometry the pipeline measures against: ArUco marker
positions in mm, working-area dimensions, and an optional burn margin for
laser-cut rigid frames.  See CLAUDE.md §6 for the on-disk format.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

FRAMES_DIR = Path(__file__).parent.parent / "frames"

# OpenCV's ArUco dictionaries we support by JSON name.
ARUCO_DICTS: Dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
}


@dataclass(frozen=True)
class MarkerSpec:
    id: int
    corner_mm: np.ndarray  # shape (2,) — top-left corner in frame coords


@dataclass
class FrameSpec:
    name: str
    aruco_dict_name: str
    aruco_dict: cv2.aruco.Dictionary
    marker_length_mm: float
    surface: str                       # "paper" | "wood"
    markers: List[MarkerSpec]
    width_mm: float
    height_mm: float
    burn_margin_mm: float = 0.0        # 0 = paper frames; no perimeter mask

    @property
    def marker_ids(self) -> List[int]:
        return [m.id for m in self.markers]

    def corner_mm_for_id(self, marker_id: int) -> np.ndarray:
        for m in self.markers:
            if m.id == marker_id:
                return m.corner_mm
        raise KeyError(f"Marker id {marker_id} not in frame spec")


def load_frame(name: str = "default") -> FrameSpec:
    """Read frames/<name>.json into a validated FrameSpec."""
    path = FRAMES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Frame config not found: {path}")
    data = json.loads(path.read_text())

    dict_name = data["aruco_dict"]
    if dict_name not in ARUCO_DICTS:
        raise ValueError(f"Unknown aruco_dict: {dict_name}")

    markers = [
        MarkerSpec(
            id=m["id"],
            corner_mm=np.array(m["corner_mm"], dtype=np.float64),
        )
        for m in data["markers"]
    ]

    capture = data["capture_area_mm"]
    return FrameSpec(
        name=data["name"],
        aruco_dict_name=dict_name,
        aruco_dict=cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[dict_name]),
        marker_length_mm=float(data["marker_length_mm"]),
        surface=data.get("surface", "paper"),
        markers=markers,
        width_mm=float(capture["width"]),
        height_mm=float(capture["height"]),
        burn_margin_mm=float(data.get("burn_margin_mm", 0.0)),
    )
