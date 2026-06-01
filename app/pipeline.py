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
POTRACE_SUBPIXEL = 10     # potrace's -u (default 10): output coords are 10× pixels
# Smoothness knobs (see `man potrace`):
#   alphamax:    corner threshold; higher = smoother corners. potrace default 1.0, max 1.334.
#   opttolerance: bezier-fit tolerance for curve optimization. potrace default 0.2.
#   turdsize:    suppress speckles smaller than N pixels² in the rectified canvas.
#                potrace default 2; we run at PX_PER_MM=10 so 10 ≈ 0.1 mm² of noise.
POTRACE_ALPHAMAX = 1.334
POTRACE_OPTTOLERANCE = 5.0  # bigger = longer, smoother Béziers; default 0.2
POTRACE_TURDSIZE = 100      # px² in the rectified canvas. At PX_PER_MM=10,
                            # 1 mm² = 100 px², so this suppresses up to ~1 mm² speckles.
# Smooth the *binary* edge after Otsu (not the grayscale beforehand), so thin
# strokes — which Otsu already picked up — aren't averaged below threshold and
# erased.  The blur is followed by a low-cutoff re-binarization: lower cutoff
# preserves thinner features at the cost of slight edge fattening.
#   sigma 2.0 px ≈ 0.2 mm feathering (at PX_PER_MM=10)
#   cutoff 50/255: ~1 px (0.1 mm) strokes still survive the round-trip.
PRETRACE_BLUR_SIGMA_PX = 2.0
PRETRACE_REBINARIZE_CUTOFF = 50
# Mask a small extra margin around each marker's nominal rectangle, to absorb
# print bleed and sub-mm homography wobble at the marker edge.
MARKER_MASK_MARGIN_MM = 1.0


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
    if PRETRACE_BLUR_SIGMA_PX > 0:
        # Round off staircase aliasing on the binary edge without dropping
        # the thin strokes Otsu just detected.  ksize=(0,0) → kernel from sigma.
        smoothed = cv2.GaussianBlur(binary, (0, 0), PRETRACE_BLUR_SIGMA_PX)
        _, binary = cv2.threshold(smoothed, PRETRACE_REBINARIZE_CUTOFF, 255, cv2.THRESH_BINARY)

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


# ── Stage 5b: mask marker rectangles out of the binary ─────────────────────
#
# Per CLAUDE.md §6, `corner_mm` is the *top-left* of each marker; markers
# extend +x/+y by `marker_length_mm`.  Markers whose rectangle falls outside
# the capture area are no-ops after clipping.

def mask_markers(binary: np.ndarray, frame: FrameSpec) -> np.ndarray:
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
            [
                "potrace", "-b", "svg",
                "-u", str(POTRACE_SUBPIXEL),
                "--alphamax", f"{POTRACE_ALPHAMAX}",
                "--opttolerance", f"{POTRACE_OPTTOLERANCE}",
                "--turdsize", str(POTRACE_TURDSIZE),
                "-o", "-", "--flat", "-",
            ],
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


# ── Stage 7: bake potrace's transform + px→mm into the path coordinates ─────
#
# Potrace's SVG backend emits coordinates in *deci-pixels* (POTRACE_SUBPIXEL=10)
# and wraps them in `<g transform="translate(0,H_px) scale(0.1,-0.1)">`, which
# scales them back to pixels and flips Y.  We discard that wrapper and bake the
# transform into the numbers themselves (per §8: "no transforms, mm in the
# coordinates").  The combined scale that takes one potrace unit to one mm is:
#
#     scale = 1 / (POTRACE_SUBPIXEL * PX_PER_MM)
#
# Y handling depends on the command's mode: absolute commands (uppercase M/L/C…)
# need `y_mm = H_mm − y·scale`; relative commands (lowercase m/l/c…) just need
# the sign flipped, since a `translate` cancels out across a delta.

# Token = a single command letter OR a number (signed, optional fraction, exponent).
_PATH_TOKEN_RE = re.compile(
    r"([MmLlCcQqAaSsTtHhVvZz])"
    r"|(-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
)

# Per-command argument layout:
#   'x'/'y' — coordinate (scaled; Y is flipped per mode)
#   'r'     — non-coord scalar that still scales (arc radius)
#   'a'     — angle in degrees (untouched)
#   'f'     — flag (untouched)
_PATH_CMD_ARGS = {
    "M": ("abs", ("x", "y")),  "m": ("rel", ("x", "y")),
    "L": ("abs", ("x", "y")),  "l": ("rel", ("x", "y")),
    "T": ("abs", ("x", "y")),  "t": ("rel", ("x", "y")),
    "C": ("abs", ("x", "y", "x", "y", "x", "y")),
    "c": ("rel", ("x", "y", "x", "y", "x", "y")),
    "Q": ("abs", ("x", "y", "x", "y")),
    "q": ("rel", ("x", "y", "x", "y")),
    "S": ("abs", ("x", "y", "x", "y")),
    "s": ("rel", ("x", "y", "x", "y")),
    "H": ("abs", ("x",)),  "h": ("rel", ("x",)),
    "V": ("abs", ("y",)),  "v": ("rel", ("y",)),
    "A": ("abs", ("r", "r", "a", "f", "f", "x", "y")),
    "a": ("rel", ("r", "r", "a", "f", "f", "x", "y")),
    "Z": ("none", ()),  "z": ("none", ()),
}


def _potrace_path_to_mm(d: str, height_mm: float, scale: float) -> str:
    tokens = list(_PATH_TOKEN_RE.finditer(d))
    out: List[str] = []
    i = 0
    cmd: str | None = None

    while i < len(tokens):
        cmd_tok = tokens[i].group(1)
        if cmd_tok is not None:
            cmd = cmd_tok
            out.append(cmd)
            i += 1
            if cmd in ("Z", "z"):
                cmd = None
            continue

        if cmd is None:
            break  # stray number before any command — give up

        mode, layout = _PATH_CMD_ARGS[cmd]
        for kind in layout:
            if i >= len(tokens) or tokens[i].group(2) is None:
                return " ".join(out)
            v = float(tokens[i].group(2))
            if kind in ("x", "r"):
                nv = v * scale
            elif kind == "y":
                nv = height_mm - v * scale if mode == "abs" else -v * scale
            else:  # 'a' or 'f' — leave as-is
                nv = v
            out.append(f"{nv:.4f}")
            i += 1

        # SVG implicit-command rule: after the first pair of M/m, subsequent
        # implicit pairs are treated as L/l.
        if cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"

    return " ".join(out)


def scale_paths_to_mm(paths: List[str], height_mm: float) -> List[str]:
    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    return [_potrace_path_to_mm(d, height_mm, scale) for d in paths]


# ── Full pipeline ────────────────────────────────────────────────────────────

def run_pipeline(image_data: bytes, frame: FrameSpec) -> List[str]:
    img = decode_image(image_data)
    found_ids, refined = detect_markers(img, frame)
    log.info("Detected markers: %s", sorted(found_ids))
    H = compute_homography(found_ids, refined, frame)
    warped = rectify(img, H, frame)
    binary = threshold(warped)
    binary = mask_markers(binary, frame)
    paths_px = trace(binary)
    paths_mm = scale_paths_to_mm(paths_px, frame.height_mm)
    return paths_mm
