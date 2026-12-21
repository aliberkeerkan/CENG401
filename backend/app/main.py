"""Image Lab backend (FastAPI).

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# backend/.env holds secrets such as GEMINI_API_KEY (ignored by git); values
# already set in the environment win, so tests and deployments can override them
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import ValidationError

from .imaging import accel
from .imaging import io as imgio
from .imaging.ops import OPERATIONS, OperationError, run_pipeline
from .imaging.ops.sift_preview import scale_space_sheet
from .assistant.api import router as assistant_router
from .schemas import ExportRequest, FrameOperations, ProcessRequest, SiftScaleSpaceRequest, UploadResponse
from .storage import store

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_FRAME_BYTES = 8 * 1024 * 1024  # one camera frame (JPEG), sent many times a second
FRAME_JPEG_QUALITY = 80

app = FastAPI(title="Image Lab API", version="0.1.0")

# The React dev server runs on another port, so the browser needs CORS.
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
# Phones and PCs on the same network open the UI at http://<lan-ip>:5173.
# Private LAN addresses are allowed by pattern, so a new DHCP address
# does not require editing CORS_ORIGINS.
LAN_ORIGIN_RE = (
    r"https?://("
    r"localhost|127\.0\.0\.1|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")(:\d+)?"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins if o.strip()],
    allow_origin_regex=LAN_ORIGIN_RE,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(assistant_router)  # POST /assistant/chat, the "Ask AI" panel


@app.get("/health")
def health():
    # accel: which hardware the camera path uses (cuda or cpu) and why
    return {"status": "ok", "operations": sorted(OPERATIONS), "accel": dict(accel.state)}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB.")
    try:
        rgb, alpha, scaled, fmt = imgio.decode(data)
    except imgio.ImageDecodeError as e:
        raise HTTPException(415, str(e)) from e
    image_id = store.add(rgb, alpha)
    h, w = rgb.shape[:2]
    return UploadResponse(image_id=image_id, width=w, height=h, scaled=scaled, source_format=fmt)


def _run(item, operations):
    try:
        return run_pipeline(item.rgb, item.alpha, operations)
    except OperationError as e:
        raise HTTPException(422, str(e)) from e


def _get(image_id: str):
    item = store.get(image_id)
    if item is None:
        raise HTTPException(404, "Image not found. It may have expired; upload it again.")
    return item


@app.get("/images/{image_id}/original", response_class=Response)
def original(image_id: str):
    """The uploaded image as PNG (TIFF and other formats become viewable)."""
    item = _get(image_id)
    return Response(imgio.encode_png(item.rgb, item.alpha), media_type="image/png")


@app.post("/process", response_class=Response)
def process(req: ProcessRequest):
    """Apply the operation list to the original image and return a PNG.

    The client always sends the full list, so undo/redo only changes the
    list and the server stays stateless apart from the stored original.
    """
    item = _get(req.image_id)
    rgb, alpha = _run(item, req.operations)
    return Response(imgio.encode_png(rgb, alpha), media_type="image/png")


@app.post("/sift/scale-space", response_class=Response)
def sift_scale_space(req: SiftScaleSpaceRequest):
    """IPOL-inspired, first-octave Gaussian/DoG teaching preview.

    This optional view never modifies the stored image or the SIFT detector.
    The operation list is the preprocessing underneath the detector; the
    returned labelled PNG is not part of the user's processing pipeline.
    """
    item = _get(req.image_id)
    rgb, _ = _run(item, req.operations)
    sheet = scale_space_sheet(rgb, req.sigma, req.layers)
    return Response(imgio.encode_png(sheet), media_type="image/png")


@app.post("/process-frame", response_class=Response)
async def process_frame(file: UploadFile = File(...), operations: str = Form("[]"),
                        fast: bool = Form(False)):
    """Process one camera frame: the live camera view calls this many times a second.

    Nothing is stored. The frame (JPEG or PNG) comes with the full operation
    list as a JSON string, the same list /process takes, and the result is
    returned as JPEG, which encodes in a few milliseconds where PNG takes tens.
    """
    data = await file.read()
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(413, "The frame is larger than 8 MB.")
    try:
        ops = FrameOperations.model_validate({"operations": json.loads(operations)}).operations
    except json.JSONDecodeError as e:
        raise HTTPException(422, "Invalid operation list: not valid JSON.") from e
    except ValidationError as e:
        first = e.errors()[0]
        message = str(first["msg"]).removeprefix("Value error, ")
        raise HTTPException(422, f"Invalid operation list: {message}") from e
    try:
        rgb, alpha, _, _ = imgio.decode(data)
    except imgio.ImageDecodeError as e:
        raise HTTPException(415, str(e)) from e
    try:
        # the pipeline is CPU work: keep the event loop free for other requests
        # fast=True (the Camera tab): the window filters use their OpenCV versions
        out, out_alpha = await run_in_threadpool(run_pipeline, rgb, alpha, ops, fast)
    except OperationError as e:
        raise HTTPException(422, str(e)) from e
    return Response(imgio.encode(out, out_alpha, "jpeg", FRAME_JPEG_QUALITY), media_type="image/jpeg")


@app.post("/export", response_class=Response)
def export(req: ExportRequest):
    """Apply the operation list and return the result as a downloadable file
    in the chosen format, at the stored resolution."""
    item = _get(req.image_id)
    rgb, alpha = _run(item, req.operations)
    data = imgio.encode(rgb, alpha, req.format, req.quality)
    _, media_type = imgio.EXPORT_FORMATS[req.format]
    ext = "jpg" if req.format == "jpeg" else req.format
    return Response(
        data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{req.image_id}_processed.{ext}"'},
    )
