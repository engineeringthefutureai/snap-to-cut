"""Binary → SVG-path conversion.

Owns everything that happens after potrace has produced raw `<path d="...">`
data: flattening Béziers to polylines, Douglas-Peucker simplification, optional
circle fitting, and SVG path-data emission for the three output modes.

This module is unit-agnostic: it operates in whatever target coordinate system
the caller asks for via the `scale` and `height_mm` parameters.  The pipeline
module uses it with `scale = 1 / (potrace_subpixel * px_per_mm)` so the output
ends up in millimetres.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Dict, List, Literal, NamedTuple, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ── Public types ────────────────────────────────────────────────────────────

Point = Tuple[float, float]
Polyline = List[Point]
ContourGroup = List[Polyline]              # subpaths from one potrace path
GroupedPolys = List[ContourGroup]          # all input paths
SvgPathGroup = Tuple[str, List[str]]       # (group_id, [path_data, ...])

EmitMode = Literal["simplified", "primitives", "primitives_split", "outline_split"]


class CircleFit(NamedTuple):
    cx: float
    cy: float
    radius: float
    rms_residual: float


# ── Tuning constants ─────────────────────────────────────────────────────────

# Each cubic Bézier is sampled into this many line segments before
# Douglas-Peucker simplification.
BEZIER_SAMPLES_PER_CURVE = 8

# Douglas-Peucker tolerance, in target units (mm at the pipeline's scale).
SIMPLIFY_TOLERANCE_MM = 0.1

# Circle-fit acceptance.  RMS residual gate (not max) so a few wobble points
# don't veto an otherwise-circular contour.  Min vertex count guards against
# regular polygons accidentally fitting their circumscribed circle.
PRIMITIVE_FIT_TOLERANCE_MM = 1.5
PRIMITIVE_FIT_MIN_POINTS = 8


# ── Bézier flattening ───────────────────────────────────────────────────────

def bezier_path_to_polylines(
    d: str,
    *,
    scale: float,
    height_mm: float,
    samples_per_curve: int = BEZIER_SAMPLES_PER_CURVE,
) -> List[Polyline]:
    """Flatten a potrace `d=` attribute into one polyline per subpath.

    Bakes two transforms into the output coordinates in a single step:

    1. potrace's implicit group transform `translate(0, H_px) scale(0.1, -0.1)`,
       which scales deci-pixels back to pixels and flips Y;
    2. our pixels-to-target scaling.

    Net effect: ``x_out = x_raw * scale``,
    ``y_out = height_mm - y_raw * scale``.

    Only the subset of SVG path data that potrace can emit is supported:
    ``M``/``m`` (moveto), ``L``/``l`` (lineto, including implicit linetos
    after a moveto), ``C``/``c`` (cubic Bézier), and ``Z``/``z`` (close).
    Other command letters are skipped defensively.
    """
    return _Flattener(scale, height_mm, samples_per_curve).run(d)


_PATH_TOKEN_RE = re.compile(
    r"([MmLlCcQqAaSsTtHhVvZz])"
    r"|(-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
)


class _Flattener:
    """Walks an SVG path-data string and emits polylines in target coords.

    State (token cursor, pen position, current subpath) lives on the instance
    and is reset by every call to ``run()``.  The instance is intentionally
    not reusable across concurrent calls — instantiate once per parse.
    """

    def __init__(self, scale: float, height_mm: float, samples: int) -> None:
        self._scale = scale
        self._height_mm = height_mm
        self._samples = samples

    def run(self, d: str) -> List[Polyline]:
        self._tokens = list(_PATH_TOKEN_RE.finditer(d))
        self._i = 0
        self._polylines: List[Polyline] = []
        self._current: Polyline = []
        self._pen: Point = (0.0, 0.0)
        self._sub_start: Point = (0.0, 0.0)
        cmd: Optional[str] = None

        while self._i < len(self._tokens):
            tok_cmd = self._tokens[self._i].group(1)
            if tok_cmd is not None:
                cmd = tok_cmd
                self._i += 1
                if cmd in ("Z", "z"):
                    self._close_subpath()
                    cmd = None
                continue
            if cmd is None:
                self._i += 1  # stray number before any command — skip
                continue
            cmd = self._consume(cmd)

        self._flush()
        return self._polylines

    # ── target-coord projection ──

    def _to_target(self, p: Point) -> Point:
        return (p[0] * self._scale, self._height_mm - p[1] * self._scale)

    # ── token reading ──

    def _read_num(self) -> float:
        v = float(self._tokens[self._i].group(2))
        self._i += 1
        return v

    def _read_point(self) -> Point:
        return (self._read_num(), self._read_num())

    # ── subpath bookkeeping ──

    def _flush(self) -> None:
        if len(self._current) >= 2:
            self._polylines.append(self._current)
        self._current = []

    def _close_subpath(self) -> None:
        if self._current and self._current[0] != self._current[-1]:
            self._current.append(self._current[0])
        self._flush()
        self._pen = self._sub_start

    # ── command dispatch ──

    def _consume(self, cmd: str) -> str:
        if cmd in ("M", "m"):
            return self._consume_move(cmd)
        if cmd in ("L", "l"):
            return self._consume_line(cmd)
        if cmd in ("C", "c"):
            return self._consume_cubic(cmd)
        # potrace doesn't emit Q/S/A/H/V/T — skip one token and try again.
        self._i += 1
        return cmd

    def _consume_move(self, cmd: str) -> str:
        x, y = self._read_point()
        self._pen = (
            (self._pen[0] + x, self._pen[1] + y) if cmd == "m" else (x, y)
        )
        self._flush()
        self._current = [self._to_target(self._pen)]
        self._sub_start = self._pen
        # SVG implicit-command rule: pairs after the first M/m are L/l.
        return "L" if cmd == "M" else "l"

    def _consume_line(self, cmd: str) -> str:
        x, y = self._read_point()
        self._pen = (
            (self._pen[0] + x, self._pen[1] + y) if cmd == "l" else (x, y)
        )
        self._current.append(self._to_target(self._pen))
        return cmd

    def _consume_cubic(self, cmd: str) -> str:
        c1 = self._read_point()
        c2 = self._read_point()
        end = self._read_point()
        if cmd == "c":
            c1 = (self._pen[0] + c1[0], self._pen[1] + c1[1])
            c2 = (self._pen[0] + c2[0], self._pen[1] + c2[1])
            end = (self._pen[0] + end[0], self._pen[1] + end[1])
        self._sample_cubic(self._pen, c1, c2, end)
        self._pen = end
        return cmd

    def _sample_cubic(
        self, p0: Point, p1: Point, p2: Point, p3: Point
    ) -> None:
        for k in range(1, self._samples + 1):
            t = k / self._samples
            u = 1.0 - t
            bx = (
                u * u * u * p0[0]
                + 3 * u * u * t * p1[0]
                + 3 * u * t * t * p2[0]
                + t * t * t * p3[0]
            )
            by = (
                u * u * u * p0[1]
                + 3 * u * u * t * p1[1]
                + 3 * u * t * t * p2[1]
                + t * t * t * p3[1]
            )
            self._current.append(self._to_target((bx, by)))


# ── Simplification ───────────────────────────────────────────────────────────

def simplify_polylines(
    polys: List[Polyline],
    tolerance: float = SIMPLIFY_TOLERANCE_MM,
) -> List[Polyline]:
    """Douglas-Peucker each closed polyline via shapely.LinearRing.

    Polylines too short to be a ring (< 4 points) are returned unchanged.
    A failure inside shapely (e.g. a self-intersecting input) falls back to
    the unsimplified polyline rather than dropping the contour.
    """
    from shapely.geometry import LinearRing  # imported lazily — heavy dep

    out: List[Polyline] = []
    for pts in polys:
        if len(pts) < 4:
            if len(pts) >= 2:
                out.append(pts)
            continue
        try:
            simplified = LinearRing(pts).simplify(tolerance, preserve_topology=False)
        except Exception as exc:
            log.warning("simplify failed for %d-point polyline: %s", len(pts), exc)
            out.append(pts)
            continue
        if simplified.is_empty:
            continue
        new_pts = list(simplified.coords)
        if len(new_pts) >= 4:
            out.append(new_pts)
    return out


# ── Circle fit ───────────────────────────────────────────────────────────────

def fit_circle(pts: Polyline) -> Optional[CircleFit]:
    """Algebraic least-squares circle fit, with sanity gates.

    Linearises ``(x - cx)² + (y - cy)² = r²`` to
    ``x² + y² + u·x + v·y + w = 0`` (where ``u = -2cx, v = -2cy,
    w = cx² + cy² - r²``) and solves the resulting overdetermined linear
    system.

    Returns ``None`` when:

    * fewer than ``PRIMITIVE_FIT_MIN_POINTS`` points;
    * the system is degenerate;
    * the fit radius is more than 1.5× larger than the contour's longer
      bbox axis — a sliver fitting an arc of a huge phantom circle;
    * the bbox aspect is worse than 3:1 — too elongated to be a circle.

    The quality metric is the **RMS** of radial residuals.  A handful of
    worst-case points (e.g. pen wobble) shouldn't reject an otherwise
    plainly-circular contour.
    """
    if len(pts) < PRIMITIVE_FIT_MIN_POINTS:
        return None

    arr = np.asarray(pts, dtype=float)
    x, y = arr[:, 0], arr[:, 1]

    A = np.column_stack([x, y, np.ones_like(x)])
    rhs = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None

    u, v, w = sol
    cx = -u / 2.0
    cy = -v / 2.0
    r_sq = cx * cx + cy * cy - w
    if r_sq <= 0:
        return None
    r = float(np.sqrt(r_sq))

    bbox_w = float(x.max() - x.min())
    bbox_h = float(y.max() - y.min())
    if 2.0 * r > 1.5 * max(bbox_w, bbox_h):
        return None
    if max(bbox_w, bbox_h) > 3.0 * max(min(bbox_w, bbox_h), 1e-6):
        return None

    radial_resid = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    rms = float(np.sqrt(np.mean(radial_resid * radial_resid)))
    return CircleFit(cx=float(cx), cy=float(cy), radius=r, rms_residual=rms)


# ── SVG path-data emission ──────────────────────────────────────────────────

def _polyline_subpath(pts: Polyline) -> str:
    """Polyline as M/L/Z path-data.  Empty string if too short to draw."""
    if len(pts) < 2:
        return ""
    x0, y0 = pts[0]
    commands = [f"M {x0:.3f} {y0:.3f}"]
    last_is_first = pts[-1] == pts[0]
    body = pts[1:-1] if last_is_first else pts[1:]
    for x, y in body:
        commands.append(f"L {x:.3f} {y:.3f}")
    if last_is_first:
        commands.append("Z")
    return " ".join(commands)


def _circle_subpath(fit: CircleFit) -> str:
    """Closed circle as two large arcs.  Universal across LightBurn,
    Inkscape, LaserGRBL etc."""
    cx, cy, r = fit.cx, fit.cy, fit.radius
    return (
        f"M {cx - r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx + r:.3f} {cy:.3f} "
        f"A {r:.3f} {r:.3f} 0 1 0 {cx - r:.3f} {cy:.3f} Z"
    )


def _try_circle(pts: Polyline) -> Optional[CircleFit]:
    """fit_circle, gated by the RMS tolerance — returns None on bad fit."""
    fit = fit_circle(pts)
    if fit is None or fit.rms_residual >= PRIMITIVE_FIT_TOLERANCE_MM:
        return None
    return fit


def _classify(polys: ContourGroup) -> Tuple[List[str], List[str]]:
    """Split one contour group into (polyline subpaths, circle subpaths).

    A contour that passes the circle-fit gate becomes a circle subpath; the
    rest become polyline subpaths.  Empty results (zero-length polylines)
    are dropped.
    """
    polylines: List[str] = []
    circles: List[str] = []
    for pts in polys:
        if (fit := _try_circle(pts)) is not None:
            circles.append(_circle_subpath(fit))
        elif (sub := _polyline_subpath(pts)):
            polylines.append(sub)
    return polylines, circles


# ── Emit strategies ─────────────────────────────────────────────────────────
#
# One function per `EmitMode`.  Each takes the simplified polylines and
# returns the list of `<g>` groups to emit.  The dispatch is a dict lookup
# in `emit_paths` below — adding a mode is "write the strategy + register it".

_Emitter = Callable[[GroupedPolys], List[SvgPathGroup]]


def _emit_simplified(grouped: GroupedPolys) -> List[SvgPathGroup]:
    """Every contour stays a polyline; no primitive fit."""
    trace_paths: List[str] = []
    for polys in grouped:
        subs = [s for s in (_polyline_subpath(p) for p in polys) if s]
        if subs:
            trace_paths.append(" ".join(subs))
    return [("trace", trace_paths)]


def _emit_primitives(grouped: GroupedPolys) -> List[SvgPathGroup]:
    """Circles and polylines from the same contour group share one path
    string, so ``fill-rule="evenodd"`` still treats nested contours as holes."""
    trace_paths: List[str] = []
    for polys in grouped:
        polylines, circles = _classify(polys)
        combined = polylines + circles
        if combined:
            trace_paths.append(" ".join(combined))
    return [("trace", trace_paths)]


def _emit_primitives_split(grouped: GroupedPolys) -> List[SvgPathGroup]:
    """Primitives are pulled into their own ``<g id="primitives">`` group so
    CAM tooling can address them independently.  Nested topology (a primitive
    that was a hole inside a polyline) breaks visually but cuts identically."""
    trace_paths: List[str] = []
    all_primitives: List[str] = []
    for polys in grouped:
        polylines, circles = _classify(polys)
        all_primitives.extend(circles)
        if polylines:
            trace_paths.append(" ".join(polylines))
    return [("trace", trace_paths), ("primitives", all_primitives)]


MAX_OUTLINE_SPLIT_SHAPES = 10


def _emit_outline_split(grouped: GroupedPolys) -> List[SvgPathGroup]:
    """Each disconnected shape as its own group, sorted by bounding-box area.

    The N largest shapes get ``<g id="shape-1">`` … ``<g id="shape-N">``;
    everything smaller is packed into ``<g id="shape-rest">``.
    """
    all_polys = [poly for group in grouped for poly in group]

    def _bbox_area(poly: Polyline) -> float:
        if len(poly) < 2:
            return 0.0
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    all_polys.sort(key=_bbox_area, reverse=True)

    result: List[SvgPathGroup] = []
    for i, poly in enumerate(all_polys[:MAX_OUTLINE_SPLIT_SHAPES], start=1):
        sub = _polyline_subpath(poly)
        if sub:
            result.append((f"shape-{i}", [sub]))
    tail = [s for p in all_polys[MAX_OUTLINE_SPLIT_SHAPES:] if (s := _polyline_subpath(p))]
    if tail:
        result.append(("shape-rest", tail))
    return result


_EMITTERS: Dict[EmitMode, _Emitter] = {
    "simplified": _emit_simplified,
    "primitives": _emit_primitives,
    "primitives_split": _emit_primitives_split,
    "outline_split": _emit_outline_split,
}


def emit_paths(grouped: GroupedPolys, mode: EmitMode) -> List[SvgPathGroup]:
    """Convert simplified polylines into SVG ``<g>`` groups of path-data.

    Returns a list of ``(group_id, [path_data, ...])`` tuples — one per
    ``<g>`` to emit.  Subpaths from one input contour group stay packed in
    one output path string so that ``fill-rule="evenodd"`` continues to
    render outer + holes correctly.  See the per-mode strategy functions
    above for details.
    """
    try:
        emitter = _EMITTERS[mode]
    except KeyError:
        raise ValueError(f"Unknown emit mode: {mode!r}") from None
    return emitter(grouped)
