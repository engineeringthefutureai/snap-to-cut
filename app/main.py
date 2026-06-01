"""FastAPI application — routes per §12."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .frame import load_frame
from .pipeline import PipelineError, run_pipeline
from .svg import build_svg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

_STATIC_DIR = Path(__file__).parent.parent / "static"

app = FastAPI(title="Snap to Cut")
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (_STATIC_DIR / "index.html").read_text()


@app.get("/healthz")
async def healthz():
    return Response(content="ok", media_type="text/plain")


@app.post("/trace")
async def trace_endpoint(
    photo: UploadFile = File(...),
    frame: str = Form("default"),
    fit_primitives: bool = Form(False),
):
    try:
        frame_spec = load_frame(frame)
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=422,
            content={"stage": "frame", "error": str(exc)},
        )

    image_data = await photo.read()

    try:
        paths_mm = run_pipeline(
            image_data, frame_spec, fit_primitives=fit_primitives
        )
    except PipelineError as exc:
        return JSONResponse(
            status_code=422,
            content={"stage": exc.stage, "error": exc.message},
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Unexpected pipeline error")
        return JSONResponse(
            status_code=500,
            content={"stage": "internal", "error": "Internal server error"},
        )

    svg = build_svg(paths_mm, frame_spec.width_mm, frame_spec.height_mm)

    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Content-Disposition": 'attachment; filename="trace.svg"'},
    )
