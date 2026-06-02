"""Camera → polylines pipeline.

Stages (matching CLAUDE.md §7):
    1. decode_image         — bytes → RGB ndarray with EXIF orientation applied
    2. detect_markers       — ArUco detection + sub-pixel refinement
    3. compute_homography   — 16 marker-corner correspondences → image→mm H
    4. rectify              — warp into a (width × height) mm canvas at PX_PER_MM
    5. threshold            — adaptive binarisation + edge smoothing
   5b. mask_markers         — zero out marker rectangles inside the canvas
   5c. mask_burn_perimeter  — zero out a strip along each canvas edge
    6. trace                — pipe the binary to potrace, collect path data
    7. (in vectorize.py)    — flatten Béziers, simplify, fit, emit

Public surface:
    * PipelineError              – stage-tagged user-facing errors
    * TraceResult                – orchestrator return type
    * trace_to_polylines         – end-to-end pipeline runner
    * emit_paths                 – re-exported from vectorize for convenience
"""
from __future__ import annotations

import io
import logging
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .frame import FrameSpec
from .vectorize import (
    BEZIER_SAMPLES_PER_CURVE,
    GroupedPolys,
    SIMPLIFY_TOLERANCE_MM,
    bezier_path_to_polylines,
    emit_paths,
    simplify_polylines,
)

__all__ = [
    "PipelineError",
    "TraceResult",
    "decode_image",
    "detect_markers",
    "compute_homography",
    "rectify",
    "threshold",
    "mask_markers",
    "mask_burn_perimeter",
    "trace",
    "trace_to_polylines",
    "emit_paths",
]

log = logging.getLogger(__name__)


# ── Tuning constants ────────────────────────────────────────────────────────

# Rectified canvas resolution.  At 10 px/mm a 250×200 mm working area is
# 2500×2000 px, comfortable for the Pi.
PX_PER_MM = 10.0

# Homography reprojection-error gate in mm (H maps pixels→mm, so residuals
# are in mm).  Phone lens distortion typically yields <1 mm; above ~5 mm the
# output accuracy is compromised.
REPROJ_ERR_THRESHOLD_MM = 2.0

# Foreground-ratio sanity bounds after thresholding.
FOREGROUND_MAX_RATIO = 0.60
FOREGROUND_MIN_RATIO = 0.001

# Adaptive threshold tunables.  Block size ≈ 5 mm; C is subtracted from the
# local mean so higher = stricter foreground.
ADAPTIVE_BLOCK_SIZE_PX = 51
ADAPTIVE_C = 15

# Post-binarisation smoothing: Gaussian on the binary, then re-threshold at a
# low cutoff so thin strokes survive the round-trip.
PRETRACE_BLUR_SIGMA_PX = 2.0
PRETRACE_REBINARIZE_CUTOFF = 50

# Safety margin around each marker rectangle when masking.
MARKER_MASK_MARGIN_MM = 1.0

# Minimum contour area (canvas px²) kept when building the outline-only
# binary.  500 px² = 5 mm² at PX_PER_MM=10, matching POTRACE_TURDSIZE so
# the two stages suppress the same size of speckle.
OUTLINE_MIN_AREA_PX2 = 500

# potrace's `-u` (subpixel multiplier); we bake this into the px→mm scale
# we hand to the vectorizer.
POTRACE_SUBPIXEL = 10

# Smoothness controls for potrace (see `man potrace`).
POTRACE_ALPHAMAX = 1.334      # corner threshold, max 1.334
POTRACE_OPTTOLERANCE = 5.0    # Bézier-fit tolerance; higher = smoother
POTRACE_TURDSIZE = 500        # speckle suppression in input-pixels² (= 5 mm² at PX_PER_MM=10)

# Debug-image rendering.
DEBUG_IMAGE_MAX_WIDTH_PX = 1200
DEBUG_JPEG_QUALITY = 75


# ── Errors ──────────────────────────────────────────────────────────────────

class PipelineError(Exception):
    """A stage failed in a way the caller can act on (bad photo, bad frame …)."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message


# ── Stage 1: decode + orient ────────────────────────────────────────────────

def decode_image(data: bytes) -> np.ndarray:
    """Decode an uploaded image and apply its EXIF orientation."""
    try:
        pil = Image.open(io.BytesIO(data))
        pil = ImageOps.exif_transpose(pil)
        return np.array(pil.convert("RGB"))
    except Exception as exc:
        raise PipelineError("decode", f"Cannot decode image: {exc}") from exc


# ── Stage 2: detect markers ─────────────────────────────────────────────────

# Type alias for a grayscale-to-grayscale image preprocessor.
Preprocessor = Callable[[np.ndarray], np.ndarray]

# Tried in order; detect_markers stops at the first that finds all markers.
# Ordered least-invasive → most-invasive so the cleanest result wins.
_DETECTION_PREPROCESSORS: List[Tuple[str, Preprocessor]] = [
    ("raw",          lambda g: g),
    ("CLAHE",        lambda g: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)),
    ("equalizeHist", cv2.equalizeHist),
    ("gamma 0.5",    lambda g: np.uint8(np.clip(
                         np.power(g.astype(np.float32) / 255.0, 0.5) * 255, 0, 255))),
]


def detect_markers(
    img_rgb: np.ndarray, frame: FrameSpec
) -> Tuple[List[int], List[np.ndarray]]:
    """Detect every required ArUco marker with a preprocessing waterfall.

    Tries each entry in ``_DETECTION_PREPROCESSORS`` in order and stops at
    the first that finds all required IDs.  Tracks the best partial result
    (most IDs found) to use in the error message if every step fails.
    Sub-pixel refinement runs on the same preprocessed image that produced
    the successful detection so the gradient is consistent.
    """
    gray_base = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    params = _detector_params(frame.surface)
    detector = cv2.aruco.ArucoDetector(frame.aruco_dict, params)

    best_ids: List[int] = []
    best_corners: List[np.ndarray] = []
    best_gray = gray_base

    for label, preprocess in _DETECTION_PREPROCESSORS:
        gray = preprocess(gray_base)
        raw_corners, ids, _ = detector.detectMarkers(gray)
        found_ids: List[int] = ids.flatten().tolist() if ids is not None else []

        if len(found_ids) > len(best_ids):
            best_ids = found_ids
            best_corners = list(raw_corners) if raw_corners is not None else []
            best_gray = gray

        if all(mid in found_ids for mid in frame.marker_ids):
            log.info("Markers detected using preprocessor: %s", label)
            break
    else:
        missing = sorted(mid for mid in frame.marker_ids if mid not in best_ids)
        raise PipelineError(
            "markers",
            f"Found IDs {sorted(best_ids)}, need {sorted(frame.marker_ids)} — "
            f"missing {missing}. Check lighting/framing/focus.",
        )

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined: List[np.ndarray] = []
    for c in best_corners:
        pts = c.reshape(-1, 1, 2).astype(np.float32)
        cv2.cornerSubPix(best_gray, pts, (5, 5), (-1, -1), criteria)
        refined.append(pts.reshape(-1, 2))
    return best_ids, refined


def _detector_params(surface: str) -> cv2.aruco.DetectorParameters:
    p = cv2.aruco.DetectorParameters()
    if surface == "wood":
        # Looser thresholds for engraved markers, which have less contrast
        # than printed ink.
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 53
        p.adaptiveThreshWinSizeStep = 10
        p.errorCorrectionRate = 0.9
        p.maxErroneousBitsInBorderRate = 0.5
    return p


# ── Stage 3: homography ─────────────────────────────────────────────────────

def compute_homography(
    found_ids: List[int],
    refined_corners: List[np.ndarray],
    frame: FrameSpec,
) -> np.ndarray:
    """Fit image-pixels → mm via 16 marker-corner correspondences."""
    src, dst = _build_correspondences(found_ids, refined_corners, frame)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC)
    if H is None:
        raise PipelineError("homography", "Could not compute homography")

    rms = _reprojection_error(H, src, dst)
    log.info("Homography RMS reprojection error: %.3f mm", rms)
    if rms > REPROJ_ERR_THRESHOLD_MM:
        raise PipelineError(
            "homography",
            f"Reprojection error {rms:.2f} mm exceeds {REPROJ_ERR_THRESHOLD_MM} mm — "
            "frame may not be flat or lens distortion is too high.",
        )
    return H


def _build_correspondences(
    found_ids: List[int],
    refined_corners: List[np.ndarray],
    frame: FrameSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pair each detected marker's four corners (image px) with its known
    mm position (TL, TR, BR, BL) from the frame spec."""
    id_to_corners = dict(zip(found_ids, refined_corners))
    L = frame.marker_length_mm
    src: List[np.ndarray] = []
    dst: List[np.ndarray] = []

    for mid in frame.marker_ids:
        if mid not in id_to_corners:
            continue
        image_corners = id_to_corners[mid]  # ArUco order: TL, TR, BR, BL
        origin = frame.corner_mm_for_id(mid)
        mm_corners = np.array([
            origin,
            origin + [L, 0],
            origin + [L, L],
            origin + [0, L],
        ], dtype=np.float64)
        for img_pt, mm_pt in zip(image_corners, mm_corners):
            src.append(img_pt)
            dst.append(mm_pt)

    return (
        np.asarray(src, dtype=np.float32),
        np.asarray(dst, dtype=np.float32),
    )


def _reprojection_error(
    H: np.ndarray, src: np.ndarray, dst: np.ndarray
) -> float:
    src_h = np.hstack([src, np.ones((len(src), 1), dtype=np.float32)])
    proj = (H @ src_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    return float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))


# ── Stage 4: rectify ────────────────────────────────────────────────────────

def rectify(
    img_rgb: np.ndarray, H: np.ndarray, frame: FrameSpec
) -> np.ndarray:
    """Warp the image into a (width × height) mm canvas at PX_PER_MM."""
    canvas_w = int(round(frame.width_mm * PX_PER_MM))
    canvas_h = int(round(frame.height_mm * PX_PER_MM))
    mm_to_canvas_px = np.diag([PX_PER_MM, PX_PER_MM, 1.0])
    H_canvas = mm_to_canvas_px @ H
    return cv2.warpPerspective(
        img_rgb, H_canvas, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
    )


# ── Stage 5: threshold ──────────────────────────────────────────────────────

def threshold(warped: np.ndarray) -> np.ndarray:
    """Adaptive Gaussian threshold + edge smoothing.  Returns a 0/255 uint8 binary."""
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK_SIZE_PX,
        ADAPTIVE_C,
    )
    if PRETRACE_BLUR_SIGMA_PX > 0:
        # Round off staircase aliasing without dropping thin strokes.
        smoothed = cv2.GaussianBlur(binary, (0, 0), PRETRACE_BLUR_SIGMA_PX)
        _, binary = cv2.threshold(
            smoothed, PRETRACE_REBINARIZE_CUTOFF, 255, cv2.THRESH_BINARY,
        )

    ratio = float(np.count_nonzero(binary)) / binary.size
    log.info("Threshold foreground ratio: %.4f", ratio)
    if ratio > FOREGROUND_MAX_RATIO:
        raise PipelineError(
            "threshold",
            f"Foreground is {ratio:.1%} of canvas — "
            "drawing not clear or not dark-on-light.",
        )
    if ratio < FOREGROUND_MIN_RATIO:
        raise PipelineError(
            "threshold",
            f"Foreground is {ratio:.4%} of canvas — no drawing detected.",
        )
    return binary


# ── Stage 5b/c: masks ───────────────────────────────────────────────────────

def mask_markers(binary: np.ndarray, frame: FrameSpec) -> None:
    """Zero out marker rectangles (plus a small margin) in place.

    Marker rectangles that fall entirely outside the canvas are no-ops
    after clipping; this is the common case for correctly-laid-out frames.
    """
    canvas_h, canvas_w = binary.shape[:2]
    side_px = int(round(frame.marker_length_mm * PX_PER_MM))
    margin_px = int(round(MARKER_MASK_MARGIN_MM * PX_PER_MM))

    for m in frame.markers:
        x0 = int(round(m.corner_mm[0] * PX_PER_MM)) - margin_px
        y0 = int(round(m.corner_mm[1] * PX_PER_MM)) - margin_px
        x1 = x0 + side_px + 2 * margin_px
        y1 = y0 + side_px + 2 * margin_px
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(canvas_w, x1), min(canvas_h, y1)
        if x1 > x0 and y1 > y0:
            binary[y0:y1, x0:x1] = 0


def mask_burn_perimeter(binary: np.ndarray, frame: FrameSpec) -> None:
    """Zero out a strip of ``frame.burn_margin_mm`` along each canvas edge.

    The laser-cut inner-cutout edge is charred, and after rectification the
    burn line lands exactly at the canvas edges — potrace would otherwise
    pick it up as a closed contour around the whole drawing.  Paper frames
    have ``burn_margin_mm = 0`` and this is a no-op.
    """
    margin_px = int(round(frame.burn_margin_mm * PX_PER_MM))
    if margin_px <= 0:
        return
    h, w = binary.shape[:2]
    margin_px = min(margin_px, h // 2, w // 2)
    binary[:margin_px, :] = 0
    binary[h - margin_px:, :] = 0
    binary[:, :margin_px] = 0
    binary[:, w - margin_px:] = 0


def filled_contours_binary(binary: np.ndarray) -> np.ndarray:
    """Return a new binary where each disconnected foreground region is filled solid.

    Uses ``RETR_EXTERNAL`` so only the outermost boundary of each blob is kept —
    holes and interior detail disappear.  Regions smaller than
    ``OUTLINE_MIN_AREA_PX2`` are dropped (same floor as POTRACE_TURDSIZE).
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    result = np.zeros_like(binary)
    for cnt in contours:
        if cv2.contourArea(cnt) >= OUTLINE_MIN_AREA_PX2:
            cv2.drawContours(result, [cnt], -1, 255, cv2.FILLED)
    return result


# ── Stage 6: trace with potrace ─────────────────────────────────────────────

def trace(binary: np.ndarray) -> List[str]:
    """Run potrace on the binary and return every emitted ``d=`` attribute."""
    pbm = _encode_pbm(binary)
    try:
        result = subprocess.run(
            [
                "potrace", "-b", "svg",
                "-u", str(POTRACE_SUBPIXEL),
                "--alphamax", str(POTRACE_ALPHAMAX),
                "--opttolerance", str(POTRACE_OPTTOLERANCE),
                "--turdsize", str(POTRACE_TURDSIZE),
                "--flat",
                "-o", "-",
                "-",
            ],
            input=pbm,
            capture_output=True,
            timeout=60,
        )
    except FileNotFoundError:
        raise PipelineError(
            "trace", "potrace not found — run: apt install potrace"
        )
    except subprocess.TimeoutExpired:
        raise PipelineError("trace", "potrace timed out")

    if result.returncode != 0:
        raise PipelineError(
            "trace", f"potrace failed: {result.stderr.decode()[:200]}"
        )

    paths = _extract_path_data(result.stdout)
    if not paths:
        raise PipelineError("trace", "No closed contours found in drawing.")
    return paths


def _encode_pbm(binary: np.ndarray) -> bytes:
    """Encode a 0/255 binary image as a P4 PBM (1 = foreground)."""
    h, w = binary.shape
    header = f"P4\n{w} {h}\n".encode()
    bits = (binary > 0).astype(np.uint8)
    pad = (8 - w % 8) % 8
    if pad:
        bits = np.pad(bits, ((0, 0), (0, pad)))
    return header + np.packbits(bits, axis=1).tobytes()


_SVG_NS = "{http://www.w3.org/2000/svg}"


def _extract_path_data(svg_bytes: bytes) -> List[str]:
    """Pull every ``<path d="...">`` attribute out of potrace's SVG."""
    root = ET.fromstring(svg_bytes)
    return [el.get("d", "") for el in root.iter(f"{_SVG_NS}path")]


# ── Debug overlays ──────────────────────────────────────────────────────────

# OpenCV uses BGR, so colour tuples are (B, G, R).
_OVERLAY_GREEN = (0, 255, 0)
_OVERLAY_ORANGE = (0, 165, 255)
_OVERLAY_RED = (0, 0, 255)


def _resize_keep_aspect(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    return cv2.resize(
        img,
        (max_width, int(h * max_width / w)),
        interpolation=cv2.INTER_AREA,
    )


def _project_quad(H_inv: np.ndarray, mm_quad: np.ndarray) -> np.ndarray:
    """Map a (4, 3) homogeneous-mm quad through H⁻¹ into integer image points."""
    homogeneous = (H_inv @ mm_quad.T).T
    return (
        (homogeneous[:, :2] / homogeneous[:, 2:3])
        .astype(np.int32)
        .reshape(-1, 1, 2)
    )


def _annotate_photo(
    img_rgb: np.ndarray,
    found_ids: List[int],
    refined: List[np.ndarray],
    H: np.ndarray,
    frame: FrameSpec,
) -> bytes:
    """Photo with detected markers (green), cutout edge (orange — only when
    distinct from the working area), and the actual working area after the
    burn-margin inset (red).  JPEG bytes."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    for mid, corners in zip(found_ids, refined):
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(bgr, [pts], isClosed=True, color=_OVERLAY_GREEN, thickness=6)
        cx, cy = corners.mean(axis=0)
        cv2.putText(
            bgr,
            f"#{int(mid)}",
            (int(cx) - 18, int(cy) + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, _OVERLAY_GREEN, 3,
        )

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = None

    if H_inv is not None:
        w, h = frame.width_mm, frame.height_mm
        burn = frame.burn_margin_mm

        if burn > 0:
            cutout_edge = np.array(
                [[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]],
                dtype=np.float64,
            )
            cv2.polylines(
                bgr, [_project_quad(H_inv, cutout_edge)],
                isClosed=True, color=_OVERLAY_ORANGE, thickness=2,
            )

        working_area = np.array(
            [
                [burn, burn, 1],
                [w - burn, burn, 1],
                [w - burn, h - burn, 1],
                [burn, h - burn, 1],
            ],
            dtype=np.float64,
        )
        cv2.polylines(
            bgr, [_project_quad(H_inv, working_area)],
            isClosed=True, color=_OVERLAY_RED, thickness=4,
        )

    bgr = _resize_keep_aspect(bgr, DEBUG_IMAGE_MAX_WIDTH_PX)
    ok, jpeg = cv2.imencode(
        ".jpg", bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), DEBUG_JPEG_QUALITY],
    )
    return jpeg.tobytes() if ok else b""


def _binary_to_png(binary: np.ndarray) -> bytes:
    """Invert (so drawing reads as black-on-white) and PNG-encode."""
    ok, png = cv2.imencode(".png", 255 - binary)
    return png.tobytes() if ok else b""


# ── Orchestrator ────────────────────────────────────────────────────────────

@dataclass
class TraceResult:
    polylines: GroupedPolys
    outline_polylines: GroupedPolys  # outer silhouette only, holes removed
    annotated_jpeg: bytes
    binary_png: bytes


def trace_to_polylines(image_data: bytes, frame: FrameSpec) -> TraceResult:
    """Run the camera → mm-polyline pipeline end to end.

    The expensive work happens once; ``result.polylines`` can be fed to
    ``emit_paths`` multiple times in different modes without re-tracing.
    ``annotated_jpeg`` and ``binary_png`` are diagnostic artifacts for the
    capture-page UI.
    """
    img = decode_image(image_data)
    found_ids, refined = detect_markers(img, frame)
    log.info("Detected markers: %s", sorted(found_ids))
    H = compute_homography(found_ids, refined, frame)

    warped = rectify(img, H, frame)
    binary = threshold(warped)
    mask_markers(binary, frame)
    mask_burn_perimeter(binary, frame)

    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)

    grouped = _trace_and_group(trace(binary), scale, frame.height_mm)

    outline_bin = filled_contours_binary(binary)
    try:
        outline_grouped = _trace_and_group(trace(outline_bin), scale, frame.height_mm)
    except PipelineError:
        outline_grouped = []

    return TraceResult(
        polylines=grouped,
        outline_polylines=outline_grouped,
        annotated_jpeg=_annotate_photo(img, found_ids, refined, H, frame),
        binary_png=_binary_to_png(binary),
    )


def _trace_and_group(paths_raw: List[str], scale: float, height_mm: float) -> GroupedPolys:
    grouped: GroupedPolys = []
    for d in paths_raw:
        polys = bezier_path_to_polylines(
            d,
            scale=scale,
            height_mm=height_mm,
            samples_per_curve=BEZIER_SAMPLES_PER_CURVE,
        )
        polys = simplify_polylines(polys, SIMPLIFY_TOLERANCE_MM)
        if polys:
            grouped.append(polys)
    return grouped
