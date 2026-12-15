"""POST /assistant/chat: the "Ask AI" panel of the Edit view.

Multipart form:
  payload  JSON string, see ChatPayload
  file     optional image, used when payload.attach == "file"

Like /process, nothing is stored: the browser sends the whole conversation
each time. The image the user attached is measured (diagnostics.py), shrunk
to at most 768 px and sent to Gemini with the measurements; if no model can
answer, the rule-based fallback answers from the measurements alone.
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

router = APIRouter(prefix="/assistant", tags=["assistant"])


class PastSuggestion(BaseModel):
    """A tool an earlier answer suggested, sent back so the model remembers it."""
    type: str = Field(max_length=64)
    params: dict = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)
    suggestions: list[PastSuggestion] = Field(default_factory=list, max_length=4)


class ChatPayload(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)
    # which image goes with the newest question
    attach: Literal["result", "original", "file", "none"] = "none"
    image_id: str | None = None
    operations: list[Operation] = Field(default_factory=list, max_length=50)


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


def _model_jpeg(rgb: np.ndarray) -> bytes:
    h, w = rgb.shape[:2]
    scale = MODEL_IMAGE_SIDE / max(h, w)
    img = rgb
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = cv2.resize(rgb.astype(np.float32), size, interpolation=cv2.INTER_AREA).astype(np.float64)
    return imgio.encode(img, None, "jpeg", 85)


async def _image(payload: ChatPayload, file: UploadFile | None) -> np.ndarray | None:
    if payload.attach == "none":
        return None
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
        return rgb.astype(np.float64)
    if not payload.image_id:
        raise HTTPException(422, "image_id is required to attach the current image.")
    item = store.get(payload.image_id)
    if item is None:
        raise HTTPException(404, "Image not found. It may have expired; upload it again.")
    if payload.attach == "original":
        return item.rgb.astype(np.float64)
    try:
        out, _ = await run_in_threadpool(run_pipeline, item.rgb, item.alpha, payload.operations)
    except OperationError as e:
        raise HTTPException(422, str(e)) from e
    return out


def _fallback_reply(m: dict | None, reason: str, question: str = "") -> ChatResponse:
    findings, suggestions = fallback.suggest(m, question)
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

    rgb = await _image(req, file)
    m = await run_in_threadpool(measure, rgb) if rgb is not None else None

    question = req.messages[-1].text
    if not gemini.configured():
        return _fallback_reply(m, question=question, reason="No Gemini API key is set on the server, so the answer comes from the automatic measurements.")
    jpeg = _model_jpeg(rgb) if rgb is not None else None
    try:
        answer = await run_in_threadpool(gemini.ask, [msg.model_dump() for msg in req.messages], jpeg, m)
    except gemini.AssistantUnavailable as e:
        return _fallback_reply(m, f"{e} The answer comes from the automatic measurements.", question)

    suggestions = []
    for s in answer["suggestions"]:
        op = validate_suggestion(s["type"], s["params"])
        if op is not None:  # unknown tools and out-of-range values never reach the browser
            suggestions.append(Suggestion(**op, reason=s["reason"]))
    return ChatResponse(mode="gemini", model=answer["model"], reply=answer["reply"],
                        suggestions=suggestions, measurements=m)
