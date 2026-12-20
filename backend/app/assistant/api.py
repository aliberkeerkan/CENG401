"""POST /assistant/chat: the "Ask AI" panel of the Edit, Compare and Camera views.

Multipart form:
  payload  JSON string, see ChatPayload
  file     optional image, used when payload.attach == "file"

Like /process, nothing is stored: the browser sends the whole conversation
each time. The image the user attached is measured (diagnostics.py), shrunk
to at most 768 px and sent to Gemini with the measurements; if no model can
answer, the rule-based fallback answers from the measurements alone.

payload.view says where the question comes from; it sets the tools Ask AI
may suggest (catalog.tools) and what the model is told about the picture.
The Camera sends its frame as a file; Compare sends attach "compare" with
the panels (base image and cards) as operation lists, computed here from
the stored image, each measured and shown to the model with its label.
"""

import json
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError

from ..imaging import io as imgio
from ..imaging.ops import OperationError, run_pipeline
from ..schemas import Operation
from ..storage import store
from . import fallback, gemini
from .catalog import validate_suggestion
from .diagnostics import measure

MAX_FILE_BYTES = 20 * 1024 * 1024
MODEL_IMAGE_SIDE = 768  # the model sees the image at most this large (fewer tokens, faster)
COMPARE_IMAGE_SIDE = 448  # each Compare panel, when several go together

router = APIRouter(prefix="/assistant", tags=["assistant"])


class PastSuggestion(BaseModel):
    """A tool an earlier answer suggested, sent back so the model remembers it."""
    type: str = Field(max_length=64)
    params: dict = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)
    suggestions: list[PastSuggestion] = Field(default_factory=list, max_length=4)


class ComparePanel(BaseModel):
    """One picture of the Compare view: the base image (no operations) or a card."""
    label: str = Field(max_length=300)
    operations: list[Operation] = Field(default_factory=list, max_length=10)


class ChatPayload(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)
    # the view the question comes from: it sets the tools Ask AI may suggest
    view: Literal["edit", "camera", "compare"] = "edit"
    # which image goes with the newest question; "compare": the base image
    # and the cards of the Compare view, computed here from image_id
    attach: Literal["result", "original", "file", "compare", "none"] = "none"
    image_id: str | None = None
    # the steps before: the applied steps (edit), or those of the base image (compare)
    operations: list[Operation] = Field(default_factory=list, max_length=50)
    # what the attached image is ("Live frame, processed"), told to the model
    image_label: str = Field(default="", max_length=300)
    panels: list[ComparePanel] = Field(default_factory=list, max_length=6)


class Suggestion(BaseModel):
    type: str
    params: dict
    reason: str


class ChatResponse(BaseModel):
    mode: Literal["gemini", "fallback"]
    model: str | None = None
    reply: str
    suggestions: list[Suggestion]
    measurements: dict | None = None
    notice: str | None = None  # why the fallback answered, shown under the reply


def _model_jpeg(rgb: np.ndarray, side: int = MODEL_IMAGE_SIDE) -> bytes:
    h, w = rgb.shape[:2]
    scale = side / max(h, w)
    img = rgb
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = cv2.resize(rgb.astype(np.float32), size, interpolation=cv2.INTER_AREA).astype(np.float64)
    return imgio.encode(img, None, "jpeg", 85)


async def _stored(payload: ChatPayload):
    if not payload.image_id:
        raise HTTPException(422, "image_id is required to attach the current image.")
    item = store.get(payload.image_id)
    if item is None:
        raise HTTPException(404, "Image not found. It may have expired; upload it again.")
    return item


async def _run(item, operations) -> np.ndarray:
    try:
        out, _ = await run_in_threadpool(run_pipeline, item.rgb, item.alpha, operations)
    except OperationError as e:
        raise HTTPException(422, str(e)) from e
    return out


async def _images(payload: ChatPayload, file: UploadFile | None) -> list[tuple[str, np.ndarray]]:
    """The attached images as [(label, rgb)]: none, one, or the Compare panels."""
    if payload.attach == "none":
        return []
    if payload.attach == "file":
        if file is None:
            raise HTTPException(422, "attach is 'file' but no file was sent.")
        data = await file.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, "The file is larger than 20 MB.")
        try:
            rgb, _, _, _ = imgio.decode(data)
        except imgio.ImageDecodeError as e:
            raise HTTPException(415, str(e)) from e
        return [(payload.image_label, rgb.astype(np.float64))]
    item = await _stored(payload)
    if payload.attach == "original":
        return [(payload.image_label, item.rgb.astype(np.float64))]
    if payload.attach == "result":
        return [(payload.image_label, await _run(item, payload.operations))]
    # compare: every panel from the stored image, the base steps, then its own
    if not payload.panels:
        raise HTTPException(422, "attach is 'compare' but no panels were sent.")
    return [(p.label, await _run(item, [*payload.operations, *p.operations])) for p in payload.panels]


def _measure_all(images: list[tuple[str, np.ndarray]]) -> dict | None:
    """One image: its measurements; several: {"panels": [{label, ...}]} in order."""
    if not images:
        return None
    if len(images) == 1:
        return measure(images[0][1])
    return {"panels": [{"label": label, **measure(rgb)} for label, rgb in images]}


def _fallback_reply(m: dict | None, reason: str, question: str = "", view: str = "edit") -> ChatResponse:
    if m is not None and "panels" in m:
        findings, suggestions = fallback.compare(m["panels"], question)
        reply = "Automatic comparison of the measurements (not AI):\n\n" + "\n".join(f"- {f}" for f in findings)
        return ChatResponse(mode="fallback", reply=reply, suggestions=[Suggestion(**s) for s in suggestions],
                            measurements=m, notice=reason)
    findings, suggestions = fallback.suggest(m, question, view)
    if m is None and not suggestions:
        return ChatResponse(
            mode="fallback", reply="The AI model is not available right now, and without an image the "
            "automatic measurements cannot suggest a tool. Attach an image to get measurement-based suggestions.",
            suggestions=[], notice=reason)
    if m is None:
        reply = "The AI model is not available right now. Here is the tool you asked for (not AI):"
    else:
        reply = "Automatic measurement result (not AI):\n\n" + "\n".join(f"- {f}" for f in findings)
    return ChatResponse(mode="fallback", reply=reply, suggestions=[Suggestion(**s) for s in suggestions],
                        measurements=m, notice=reason)


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: str = Form(...), file: UploadFile | None = File(None)):
    try:
        req = ChatPayload.model_validate(json.loads(payload))
    except json.JSONDecodeError as e:
        raise HTTPException(422, "payload is not valid JSON.") from e
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise HTTPException(422, f"Invalid payload ({where}): {first['msg']}") from e
    if req.messages[-1].role != "user":
        raise HTTPException(422, "The last message must be the user's question.")

    images = await _images(req, file)
    m = await run_in_threadpool(_measure_all, images)

    question = req.messages[-1].text
    if not gemini.configured():
        return _fallback_reply(m, "No Gemini API key is set on the server, so the answer comes from the "
                               "automatic measurements.", question, req.view)
    # several panels: each smaller, so all of them cost about one large image
    side = MODEL_IMAGE_SIDE if len(images) <= 1 else COMPARE_IMAGE_SIDE
    jpegs = [(label, _model_jpeg(rgb, side)) for label, rgb in images]
    try:
        answer = await run_in_threadpool(gemini.ask, [msg.model_dump() for msg in req.messages], jpegs, m, req.view)
    except gemini.AssistantUnavailable as e:
        return _fallback_reply(m, f"{e} The answer comes from the automatic measurements.", question, req.view)

    suggestions = []
    for s in answer["suggestions"]:
        op = validate_suggestion(s["type"], s["params"], req.view)
        if op is not None:  # unknown tools and out-of-range values never reach the browser
            suggestions.append(Suggestion(**op, reason=s["reason"]))
    return ChatResponse(mode="gemini", model=answer["model"], reply=answer["reply"],
                        suggestions=suggestions, measurements=m)
