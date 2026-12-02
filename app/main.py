"""FastAPI application — routes per CLAUDE.md §12."""
from __future__ import annotations

import base64
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .frame import FRAMES_DIR, load_frame
from .pipeline import PipelineError, trace_to_polylines
from .svg import build_svg
from .vectorize import emit_paths

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent.parent / "static"

EMIT_MODES = ("simplified", "primitives", "primitives_split")

app = FastAPI(title="Snap to Cut")
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


def _data_url(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return (_STATIC_DIR / "index.html").read_text()


@app.get("/healthz")
async def healthz() -> Response:
    return Response(content="ok", media_type="text/plain")


@app.get("/frame.svg")
async def frame_svg(frame: str = "default") -> Response:
    if not frame.replace("-", "").replace("_", "").isalnum():
        return JSONResponse(status_code=400, content={"error": "Invalid frame name"})
    svg_path = FRAMES_DIR / f"{frame}.svg"
    if not svg_path.exists():
        return JSONResponse(status_code=404, content={"error": f"Frame SVG not found: {frame}"})
    return Response(
        content=svg_path.read_text(),
        media_type="image/svg+xml",
        headers={
            "Content-Disposition": f'attachment; filename="snap-to-cut-frame-{frame}.svg"',
        },
    )


@app.post("/trace")
async def trace_endpoint(
    photo: UploadFile = File(...),
    frame: str = Form("default"),
) -> JSONResponse:
    try:
        frame_spec = load_frame(frame)
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=422,
            content={"stage": "frame", "error": str(exc)},
        )

    image_data = await photo.read()

    try:
        result = trace_to_polylines(image_data, frame_spec)
    except PipelineError as exc:
        return JSONResponse(
            status_code=422,
            content={"stage": exc.stage, "error": exc.message},
        )
    except Exception:
        log.exception("Unexpected pipeline error")
        return JSONResponse(
            status_code=500,
            content={"stage": "internal", "error": "Internal server error"},
        )

    svgs = {
        mode: build_svg(
            emit_paths(result.polylines, mode),
            frame_spec.width_mm,
            frame_spec.height_mm,
        )
        for mode in EMIT_MODES
    }
    svgs["outline"] = build_svg(
        emit_paths(result.outline_polylines, "simplified"),
        frame_spec.width_mm,
        frame_spec.height_mm,
        stroke=True,
    )
    svgs["outline_split"] = build_svg(
        emit_paths(result.outline_polylines, "outline_split"),
        frame_spec.width_mm,
        frame_spec.height_mm,
        stroke=True,
    )

    return JSONResponse(content={
        **svgs,
        "debug_annotated": _data_url("image/jpeg", result.annotated_jpeg),
        "debug_binary": _data_url("image/png", result.binary_png),
    })
