"""Processing pipeline stages 1-7."""
from __future__ import annotations

import io
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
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
# Smooth the binary edge after thresholding (not the grayscale beforehand), so
# thin strokes — which threshold already picked up — aren't averaged below
# threshold and erased.  The blur is followed by a low-cutoff re-binarization:
# lower cutoff preserves thinner features at the cost of slight edge fattening.
#   sigma 2.0 px ≈ 0.2 mm feathering (at PX_PER_MM=10)
#   cutoff 50/255: ~1 px (0.1 mm) strokes still survive the round-trip.
PRETRACE_BLUR_SIGMA_PX = 2.0
PRETRACE_REBINARIZE_CUTOFF = 50
# Adaptive threshold instead of Otsu — global Otsu collapses to all-foreground
# on one side when the photo is unevenly lit (shadow vs. bright).  Adaptive
# computes a local threshold per pixel from a Gaussian-weighted neighborhood.
#   block size 51 px ≈ 5 mm at PX_PER_MM=10 (must be odd).  Bigger = more
#     global (better for uniform background, worse for uneven lighting).
#   C: constant subtracted from the local mean.  Higher = stricter foreground
#     (less noise but thin strokes may drop).
ADAPTIVE_BLOCK_SIZE_PX = 51
ADAPTIVE_C = 10
# Mask a small extra margin around each marker's nominal rectangle, to absorb
# print bleed and sub-mm homography wobble at the marker edge.
MARKER_MASK_MARGIN_MM = 1.0
# Bézier flattening + simplification.  Potrace's cubics are sampled into a
# polyline at SAMPLES_PER_CURVE points per segment, then Douglas-Peucker'd at
# SIMPLIFY_TOLERANCE_MM.  Tolerance is in mm in the final coordinate space.
BEZIER_SAMPLES_PER_CURVE = 8
SIMPLIFY_TOLERANCE_MM = 0.1
# Primitive snapping (opt-in): if a simplified contour fits a circle with
# RMS residual inside this tolerance, emit it as a true circle (two arcs) so
# wobbly hand-drawn rounds become geometrically clean.  RMS, not max — a
# single bad point can't veto an otherwise round contour.
PRIMITIVE_FIT_TOLERANCE_MM = 1.5
PRIMITIVE_FIT_MIN_POINTS = 8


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
    # Adaptive (per-neighborhood) threshold — tolerates uneven lighting that
    # global Otsu cannot.
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK_SIZE_PX,
        ADAPTIVE_C,
    )
    if PRETRACE_BLUR_SIGMA_PX > 0:
        # Round off staircase aliasing on the binary edge without dropping
        # thin strokes.  ksize=(0,0) → kernel size derived from sigma.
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


# ── Stage 5c: mask the burn perimeter ──────────────────────────────────────
#
# For laser-cut rigid frames, the inner-cutout edge is charred from the cut.
# After warpPerspective the burn line lands at the canvas edges and looks like
# a thin dark perimeter to potrace, which traces it as a closed contour around
# the whole drawing.  Zero out a strip of `frame.burn_margin_mm` along each
# edge before tracing.  Paper frames have burn_margin_mm=0 → no-op.

def mask_burn_perimeter(binary: np.ndarray, frame: FrameSpec) -> np.ndarray:
    margin_px = int(round(frame.burn_margin_mm * PX_PER_MM))
    if margin_px <= 0:
        return binary
    h, w = binary.shape[:2]
    margin_px = min(margin_px, h // 2, w // 2)
    binary[:margin_px, :] = 0
    binary[h - margin_px:, :] = 0
    binary[:, :margin_px] = 0
    binary[:, w - margin_px:] = 0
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


# ── Stage 7: flatten potrace's Béziers, bake px→mm + flip, simplify ────────
#
# Potrace's SVG backend emits cubic Béziers in *deci-pixels* (POTRACE_SUBPIXEL)
# with an implicit `translate(0, H_px) scale(0.1, -0.1)` group transform.
# Rather than re-emit Béziers in mm, we sample each cubic into a polyline
# (BEZIER_SAMPLES_PER_CURVE points per segment), bake the transform into the
# coordinates, then run Douglas-Peucker via shapely to drop redundant points.
#
# Output is M/L/Z paths only — laser/CNC tooling eats polylines just fine, and
# the resulting `d=` is dramatically shorter than the Bézier source.
#
# Topology preservation: potrace can pack multiple subpaths inside one `<path>`
# (outer outline + holes for evenodd fill).  We keep all subpaths from one
# input path together in one output path so the evenodd rendering still works.

# Token = a single command letter OR a number (signed, optional fraction, exponent).
_PATH_TOKEN_RE = re.compile(
    r"([MmLlCcQqAaSsTtHhVvZz])"
    r"|(-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
)


def _sample_cubic(out, p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, n, to_mm):
    """Append n samples (t=1/n .. 1) of a cubic Bézier to `out` in mm coords."""
    for k in range(1, n + 1):
        t = k / n
        u = 1.0 - t
        bx = u*u*u*p0x + 3*u*u*t*p1x + 3*u*t*t*p2x + t*t*t*p3x
        by = u*u*u*p0y + 3*u*u*t*p1y + 3*u*t*t*p2y + t*t*t*p3y
        out.append(to_mm(bx, by))


def _potrace_path_to_polylines(
    d: str,
    height_mm: float,
    scale: float,
    samples_per_curve: int,
) -> List[List[Tuple[float, float]]]:
    """Walk potrace path data, flatten each subpath to a polyline in mm coords."""

    def to_mm(px: float, py: float) -> Tuple[float, float]:
        return (px * scale, height_mm - py * scale)

    tokens = list(_PATH_TOKEN_RE.finditer(d))
    polylines: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []
    pen_x = 0.0  # raw potrace coords (so relative commands stay simple)
    pen_y = 0.0
    sub_start_x = 0.0
    sub_start_y = 0.0
    i = 0
    cmd: str | None = None

    def flush():
        nonlocal current
        if len(current) >= 2:
            polylines.append(current)
        current = []

    def num() -> float:
        nonlocal i
        v = float(tokens[i].group(2))
        i += 1
        return v

    while i < len(tokens):
        ctok = tokens[i].group(1)
        if ctok is not None:
            cmd = ctok
            i += 1
            if cmd in ("Z", "z"):
                if current and current[0] != current[-1]:
                    current.append(current[0])
                flush()
                pen_x, pen_y = sub_start_x, sub_start_y
                cmd = None
            continue

        if cmd is None:
            i += 1
            continue

        if cmd == "M":
            x = num(); y = num()
            pen_x, pen_y = x, y
            flush()
            current = [to_mm(pen_x, pen_y)]
            sub_start_x, sub_start_y = pen_x, pen_y
            cmd = "L"  # implicit subsequent
        elif cmd == "m":
            x = num(); y = num()
            pen_x += x; pen_y += y
            flush()
            current = [to_mm(pen_x, pen_y)]
            sub_start_x, sub_start_y = pen_x, pen_y
            cmd = "l"
        elif cmd == "L":
            pen_x = num(); pen_y = num()
            current.append(to_mm(pen_x, pen_y))
        elif cmd == "l":
            pen_x += num(); pen_y += num()
            current.append(to_mm(pen_x, pen_y))
        elif cmd == "C":
            cx1 = num(); cy1 = num()
            cx2 = num(); cy2 = num()
            ex = num(); ey = num()
            _sample_cubic(current, pen_x, pen_y, cx1, cy1, cx2, cy2,
                          ex, ey, samples_per_curve, to_mm)
            pen_x, pen_y = ex, ey
        elif cmd == "c":
            cx1 = pen_x + num(); cy1 = pen_y + num()
            cx2 = pen_x + num(); cy2 = pen_y + num()
            ex = pen_x + num(); ey = pen_y + num()
            _sample_cubic(current, pen_x, pen_y, cx1, cy1, cx2, cy2,
                          ex, ey, samples_per_curve, to_mm)
            pen_x, pen_y = ex, ey
        else:
            # potrace doesn't emit Q/S/A/H/V/T — skip a token defensively.
            i += 1

    flush()
    return polylines


def _simplify_polylines(
    polys: List[List[Tuple[float, float]]],
    tolerance_mm: float,
) -> List[List[Tuple[float, float]]]:
    from shapely.geometry import LinearRing

    out: List[List[Tuple[float, float]]] = []
    for pts in polys:
        if len(pts) < 4:
            if len(pts) >= 2:
                out.append(pts)
            continue
        try:
            simp = LinearRing(pts).simplify(tolerance_mm, preserve_topology=False)
        except (ValueError, Exception):
            out.append(pts)
            continue
        if simp.is_empty:
            continue
        new_pts = list(simp.coords)
        if len(new_pts) >= 4:
            out.append(new_pts)
    return out


def _fit_circle(pts: List[Tuple[float, float]]):
    """Algebraic least-squares circle fit.  Returns
    `(cx, cy, r, rms_residual)` or None if degenerate / too few points.

    Linearises the circle equation `(x-cx)² + (y-cy)² = r²` to
    `x² + y² + u·x + v·y + w = 0` with u = -2cx, v = -2cy, w = cx²+cy²-r²,
    then solves the resulting overdetermined linear system in (u, v, w).

    The quality metric is **RMS** of the radial residuals, not max.  Hand-
    drawn pen wobble produces a few worst-case points well outside the mean
    distance to the fit; a max gate rejects the whole contour over those
    handful of points, even when the shape is plainly a circle.  RMS is the
    forgiving metric you want."""
    if len(pts) < PRIMITIVE_FIT_MIN_POINTS:
        return None
    arr = np.asarray(pts, dtype=float)
    x = arr[:, 0]
    y = arr[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    u, v, w = sol
    cx = -u / 2.0
    cy = -v / 2.0
    r_sq = cx * cx + cy * cy - w
    if r_sq <= 0:
        return None
    r = float(np.sqrt(r_sq))
    # Sanity: the fit radius must be comparable to the contour's bounding box.
    # A long thin contour (e.g. a printed border, a marker line) gives a tiny
    # RMS against a *huge* phantom circle whose arc passes through the sliver.
    # Reject if 2r is much larger than the bbox, or if the bbox is elongated.
    bbox_w = float(x.max() - x.min())
    bbox_h = float(y.max() - y.min())
    if 2.0 * r > 1.5 * max(bbox_w, bbox_h):
        return None
    if max(bbox_w, bbox_h) > 3.0 * max(min(bbox_w, bbox_h), 1e-6):
        return None
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    rms = float(np.sqrt(np.mean(d * d)))
    return (float(cx), float(cy), r, rms)


def _circle_subpath(cx: float, cy: float, r: float) -> str:
    """Closed circle as path data using two large arcs.  Universal across
    LightBurn, Inkscape, LaserGRBL etc."""
    return (
        f"M {cx - r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx + r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx - r:.3f} {cy:.3f} Z"
    )


def _polyline_subpath(pts: List[Tuple[float, float]]) -> str:
    if len(pts) < 2:
        return ""
    x0, y0 = pts[0]
    parts = [f"M {x0:.3f} {y0:.3f}"]
    last_is_first = (pts[-1] == pts[0])
    end = -1 if last_is_first else len(pts)
    for x, y in pts[1:end]:
        parts.append(f"L {x:.3f} {y:.3f}")
    if last_is_first:
        parts.append("Z")
    return " ".join(parts)


Polyline = List[Tuple[float, float]]
ContourGroup = List[Polyline]            # subpaths from one potrace path
GroupedPolys = List[ContourGroup]        # all input paths after flatten+simplify
SvgPathGroup = Tuple[str, List[str]]     # (group_id, [path_data, ...])


# Three emit modes — see EmitMode docs below.
EmitMode = str  # 'simplified' | 'primitives' | 'primitives_split'


def emit_paths(grouped_polys: GroupedPolys, mode: EmitMode) -> List[SvgPathGroup]:
    """Build SVG path-data strings from simplified polylines.

    Returns a list of `(group_id, [path_data, ...])` tuples — one entry per
    SVG `<g>` group to emit.  Modes:

    * `simplified` — every contour stays a polyline.  One <g id="trace">.
    * `primitives` — contours that fit a circle become arc subpaths *inside*
      the same path as their sibling polylines (so evenodd hole topology is
      preserved).  One <g id="trace">.
    * `primitives_split` — primitives are pulled out into <g id="primitives">,
      while polylines stay grouped together in <g id="trace">.  Nested
      topology breaks visually if a primitive *is* a hole inside a polyline,
      but the cut geometry is intact and primitives become independently
      addressable for CAM layer assignment.
    """
    if mode == "simplified":
        return [("trace", [
            " ".join(_polyline_subpath(p) for p in polys if _polyline_subpath(p))
            for polys in grouped_polys if polys
        ])]

    if mode == "primitives":
        trace_paths: List[str] = []
        for polys in grouped_polys:
            subs = []
            for pts in polys:
                fit = _fit_circle(pts)
                if fit is not None and fit[3] < PRIMITIVE_FIT_TOLERANCE_MM:
                    subs.append(_circle_subpath(fit[0], fit[1], fit[2]))
                else:
                    sub = _polyline_subpath(pts)
                    if sub:
                        subs.append(sub)
            if subs:
                trace_paths.append(" ".join(subs))
        return [("trace", trace_paths)]

    if mode == "primitives_split":
        trace_paths = []
        primitive_paths: List[str] = []
        for polys in grouped_polys:
            poly_subs: List[str] = []
            for pts in polys:
                fit = _fit_circle(pts)
                if fit is not None and fit[3] < PRIMITIVE_FIT_TOLERANCE_MM:
                    primitive_paths.append(
                        _circle_subpath(fit[0], fit[1], fit[2])
                    )
                else:
                    sub = _polyline_subpath(pts)
                    if sub:
                        poly_subs.append(sub)
            if poly_subs:
                trace_paths.append(" ".join(poly_subs))
        return [("trace", trace_paths), ("primitives", primitive_paths)]

    raise ValueError(f"Unknown emit mode: {mode!r}")


# ── Debug image overlays ────────────────────────────────────────────────────
#
# Two diagnostic artifacts ride along with the pipeline output so the user
# can sanity-check frame detection in the browser:
#   - annotated_jpeg: the input photo with detected marker corners (green)
#     and the mm working-area quad mapped back into image space (red).
#   - binary_png:    the post-threshold, post-marker-mask binary, inverted
#     for display (drawing in black on a white background) — exactly what
#     potrace sees.

DEBUG_IMAGE_MAX_WIDTH = 1200
DEBUG_JPEG_QUALITY = 75


def _resize_keep_aspect(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / w
    return cv2.resize(
        img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA
    )


def _annotate_photo(
    img_rgb: np.ndarray,
    found_ids: List[int],
    refined: List[np.ndarray],
    H: np.ndarray,
    frame: FrameSpec,
) -> bytes:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    # Green outlines + IDs on each detected marker.
    for mid, corners in zip(found_ids, refined):
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=6)
        cx, cy = corners.mean(axis=0)
        cv2.putText(
            bgr, f"#{int(mid)}",
            (int(cx) - 18, int(cy) + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3,
        )
    # Two overlays mapped back into image space via H⁻¹:
    #   * Orange (thin): the (0,0)→(width, height) rect — where the homography
    #     places the frame cutout edge.  Useful purely as an accuracy check.
    #   * Red (thick): same rect inset by burn_margin_mm — the *actual*
    #     working area where potrace will look for drawing.  When
    #     burn_margin_mm = 0 the two coincide and we skip the orange.
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = None
    if H_inv is not None:
        def _project_quad(mm_quad: np.ndarray) -> np.ndarray:
            img_h = (H_inv @ mm_quad.T).T
            return (img_h[:, :2] / img_h[:, 2:3]).astype(np.int32).reshape(-1, 1, 2)

        w, h = frame.width_mm, frame.height_mm
        burn = frame.burn_margin_mm

        if burn > 0:
            outer = np.array([
                [0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1],
            ], dtype=np.float64)
            cv2.polylines(
                bgr, [_project_quad(outer)],
                isClosed=True, color=(0, 165, 255), thickness=2,
            )

        inner = np.array([
            [burn, burn, 1],
            [w - burn, burn, 1],
            [w - burn, h - burn, 1],
            [burn, h - burn, 1],
        ], dtype=np.float64)
        cv2.polylines(
            bgr, [_project_quad(inner)],
            isClosed=True, color=(0, 0, 255), thickness=4,
        )

    bgr = _resize_keep_aspect(bgr, DEBUG_IMAGE_MAX_WIDTH)
    ok, jpeg = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), DEBUG_JPEG_QUALITY]
    )
    return jpeg.tobytes() if ok else b""


def _binary_to_png(binary: np.ndarray) -> bytes:
    # Invert so drawing shows as black on white (matches the source photo's look).
    display = 255 - binary
    ok, png = cv2.imencode(".png", display)
    return png.tobytes() if ok else b""


# ── Full pipeline ────────────────────────────────────────────────────────────

@dataclass
class TraceResult:
    polylines: GroupedPolys
    annotated_jpeg: bytes
    binary_png: bytes


def trace_to_polylines(image_data: bytes, frame: FrameSpec) -> TraceResult:
    """Run the camera→mm-polyline path.  This is the expensive part; the
    `polylines` field of the returned result can be fed to `emit_paths()`
    repeatedly in different modes without re-tracing.  The `annotated_jpeg`
    and `binary_png` fields are diagnostic — useful for verifying that the
    frame markers and homography landed where the user expects."""
    img = decode_image(image_data)
    found_ids, refined = detect_markers(img, frame)
    log.info("Detected markers: %s", sorted(found_ids))
    H = compute_homography(found_ids, refined, frame)
    warped = rectify(img, H, frame)
    binary = threshold(warped)
    binary = mask_markers(binary, frame)
    binary = mask_burn_perimeter(binary, frame)
    paths_raw = trace(binary)

    scale = 1.0 / (POTRACE_SUBPIXEL * PX_PER_MM)
    grouped: GroupedPolys = []
    for d in paths_raw:
        polys = _potrace_path_to_polylines(
            d, frame.height_mm, scale, BEZIER_SAMPLES_PER_CURVE
        )
        polys = _simplify_polylines(polys, SIMPLIFY_TOLERANCE_MM)
        if polys:
            grouped.append(polys)

    return TraceResult(
        polylines=grouped,
        annotated_jpeg=_annotate_photo(img, found_ids, refined, H, frame),
        binary_png=_binary_to_png(binary),
    )
