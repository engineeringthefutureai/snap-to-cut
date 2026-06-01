"""Processing pipeline stages 1-7."""
from __future__ import annotations

import io
import logging
import re
import subprocess
import tempfile
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .frame import FrameSpec

log = logging.getLogger(__name__)

PX_PER_MM = 10.0          # rectified canvas resolution
REPROJ_ERR_THRESHOLD = 2.0  # pixels RMS
FOREGROUND_MAX_RATIO = 0.60
FOREGROUND_MIN_RATIO = 0.001


class PipelineError(Exception):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.message = message


# ── Stage 1: decode + orient ────────────────────────────────────────────────

def decode_image(data: bytes) -> np.ndarray:
    try:
        pil = Image.open(io.BytesIO(data))
        pil = ImageOps.exif_transpose(pil)
        pil = pil.convert("RGB")
        return np.array(pil)
    except Exception as exc:
        raise PipelineError("decode", f"Cannot decode image: {exc}") from exc


# ── Stage 2: detect markers ─────────────────────────────────────────────────

def _detector_params(surface: str) -> cv2.aruco.DetectorParameters:
    p = cv2.aruco.DetectorParameters()
    if surface == "wood":
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 53
        p.adaptiveThreshWinSizeStep = 10
        p.errorCorrectionRate = 0.9
        p.maxErroneousBitsInBorderRate = 0.5
    return p


def detect_markers(
    img_rgb: np.ndarray, frame: FrameSpec
) -> Tuple[List[int], List[np.ndarray]]:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    if frame.surface == "wood":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    params = _detector_params(frame.surface)
    detector = cv2.aruco.ArucoDetector(frame.aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        found_ids: List[int] = []
    else:
        found_ids = ids.flatten().tolist()

    missing = [mid for mid in frame.marker_ids if mid not in found_ids]
    if missing:
        raise PipelineError(
            "markers",
            f"Found IDs {sorted(found_ids)}, need {sorted(frame.marker_ids)} — "
            f"missing {sorted(missing)}. Check lighting/framing/focus.",
        )

    # Refine to sub-pixel
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = []
    for c in corners:
        pts = c.reshape(-1, 1, 2).astype(np.float32)
        cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria)
        refined.append(pts.reshape(-1, 2))

    return found_ids, refined


# ── Stage 3: homography ─────────────────────────────────────────────────────

def compute_homography(
    found_ids: List[int],
    refined_corners: List[np.ndarray],
    frame: FrameSpec,
) -> np.ndarray:
    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []

    id_to_corners = dict(zip(found_ids, refined_corners))
    marker_len = frame.marker_length_mm

    for mid in frame.marker_ids:
        if mid not in id_to_corners:
            continue
        img_corners = id_to_corners[mid]  # shape (4,2), TL TR BR BL in image
        origin = frame.corner_mm_for_id(mid)
        # ArUco corners order: TL, TR, BR, BL
        mm_corners = np.array([
            origin,
            origin + [marker_len, 0],
            origin + [marker_len, marker_len],
            origin + [0, marker_len],
        ], dtype=np.float64)

        for img_pt, mm_pt in zip(img_corners, mm_corners):
            src_pts.append(img_pt)
            dst_pts.append(mm_pt)

    src = np.array(src_pts, dtype=np.float32)
    dst = np.array(dst_pts, dtype=np.float32)

    H, _ = cv2.findHomography(src, dst, cv2.RANSAC)
    if H is None:
        raise PipelineError("homography", "Could not compute homography")

    # Reprojection error
    src_h = np.hstack([src, np.ones((len(src), 1), dtype=np.float32)])
    proj = (H @ src_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    rms = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    log.info("Homography RMS reprojection error: %.3f px", rms)

    if rms > REPROJ_ERR_THRESHOLD:
        raise PipelineError(
            "homography",
            f"Reprojection error {rms:.2f} px exceeds {REPROJ_ERR_THRESHOLD} px — "
            "frame may not be flat or lens distortion is too high.",
        )

    return H


# ── Stage 4: rectify ────────────────────────────────────────────────────────

def rectify(img_rgb: np.ndarray, H: np.ndarray, frame: FrameSpec) -> np.ndarray:
    canvas_w = int(round(frame.width_mm * PX_PER_MM))
    canvas_h = int(round(frame.height_mm * PX_PER_MM))

    # H maps image pixels -> mm; scale to canvas pixels
    S = np.diag([PX_PER_MM, PX_PER_MM, 1.0])
    H_canvas = S @ H

    warped = cv2.warpPerspective(
        img_rgb, H_canvas, (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
    )
    return warped


# ── Stage 5: threshold ──────────────────────────────────────────────────────

def threshold(warped: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    total = binary.size
    fg = int(np.sum(binary > 0))
    ratio = fg / total
    log.info("Threshold foreground ratio: %.4f", ratio)

    if ratio > FOREGROUND_MAX_RATIO:
        raise PipelineError(
            "threshold",
            f"Foreground is {ratio:.1%} of canvas — drawing not clear or not dark-on-light.",
        )
    if ratio < FOREGROUND_MIN_RATIO:
        raise PipelineError(
            "threshold",
            f"Foreground is {ratio:.4%} of canvas — no drawing detected.",
        )

    return binary


# ── Stage 6: trace with potrace ─────────────────────────────────────────────

def _encode_pbm(binary: np.ndarray) -> bytes:
    """Encode a binary image (0=bg, 255=fg) as PBM (1=black/fg)."""
    h, w = binary.shape
    pbm_bits = (binary > 0).astype(np.uint8)
    header = f"P4\n{w} {h}\n".encode()
    # Pack bits row by row
    rows = []
    for row in pbm_bits:
        # Pad to multiple of 8
        pad = (8 - w % 8) % 8
        padded = np.concatenate([row, np.zeros(pad, dtype=np.uint8)])
        packed = np.packbits(padded)
        rows.append(packed.tobytes())
    return header + b"".join(rows)


def trace(binary: np.ndarray) -> List[str]:
    pbm_data = _encode_pbm(binary)

    try:
        result = subprocess.run(
            ["potrace", "-b", "svg", "-o", "-", "--flat", "-"],
            input=pbm_data,
            capture_output=True,
            timeout=60,
        )
    except FileNotFoundError:
        raise PipelineError("trace", "potrace not found — run: apt install potrace")
    except subprocess.TimeoutExpired:
        raise PipelineError("trace", "potrace timed out")

    if result.returncode != 0:
        raise PipelineError("trace", f"potrace failed: {result.stderr.decode()[:200]}")

    svg_text = result.stdout.decode()
    paths = _extract_paths(svg_text)

    if not paths:
        raise PipelineError("trace", "No closed contours found in drawing.")

    return paths


_PATH_RE = re.compile(r'<path\b[^>]*\bd="([^"]+)"', re.IGNORECASE)


def _extract_paths(svg_text: str) -> List[str]:
    return _PATH_RE.findall(svg_text)


# ── Stage 7: scale px → mm and return path data ─────────────────────────────

def scale_paths_to_mm(paths_px: List[str]) -> List[str]:
    """Convert potrace pixel-coordinate path data to mm coordinates."""
    scale = 1.0 / PX_PER_MM

    def replace_numbers(m: re.Match) -> str:
        return f"{float(m.group()) * scale:.4f}"

    result = []
    for d in paths_px:
        scaled = re.sub(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", replace_numbers, d)
        result.append(scaled)
    return result


# ── Full pipeline ────────────────────────────────────────────────────────────

def run_pipeline(image_data: bytes, frame: FrameSpec) -> List[str]:
    img = decode_image(image_data)
    found_ids, refined = detect_markers(img, frame)
    log.info("Detected markers: %s", sorted(found_ids))
    H = compute_homography(found_ids, refined, frame)
    warped = rectify(img, H, frame)
    binary = threshold(warped)
    paths_px = trace(binary)
    paths_mm = scale_paths_to_mm(paths_px)
    return paths_mm
