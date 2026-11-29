"""Gemini client: the model chain, the prompt and the JSON answer format.

Settings come from the environment (backend/.env, loaded in main.py):

  GEMINI_API_KEY    the key from Google AI Studio (free tier); without it the
                    assistant answers with the rule-based fallback only
  GEMINI_MODELS     comma-separated chain, tried in order; default
                    "gemini-3.6-flash,gemini-3.5-flash-lite". A model that is
                    over its rate limit (429), overloaded (503) or too slow
                    (504 / timeout) hands the question to the next one.
  GEMINI_TIMEOUT_S  seconds to wait for one model, default 60

The model answers in JSON: a reply text plus up to three suggested tools,
each as {type, params_json, reason}. params_json is a JSON string because
the parameters differ per tool; catalog.validate_suggestion checks them.
"""

import json
import os

from pydantic import BaseModel, Field

from .catalog import catalog_text

DEFAULT_MODELS = "gemini-3.6-flash,gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_S = 60


class AssistantUnavailable(Exception):
    """No model could answer; the message says why (shown to the user)."""


class _Suggestion(BaseModel):
    type: str = Field(description="One tool name from the tool list, exactly as written there")
    params_json: str = Field(description='The tool parameters as a JSON object string, e.g. {"size": 3}')
    reason: str = Field(description="One or two sentences: why this tool fits the measurements and the picture")


class _Answer(BaseModel):
    reply: str = Field(description="The answer to the user, in the user's language, plain text or light Markdown")
    suggestions: list[_Suggestion] = Field(default_factory=list, description="0 to 3 tools, most useful first")


SYSTEM_PROMPT = """You are the assistant of Image Lab, a web platform where undergraduate students learn classical digital image processing (Gonzalez & Woods). Students ask which tool to use to improve an image, or why a tool behaves as it does.

How to answer:
- Answer in the language of the user's last message (Turkish or English), briefly and clearly, like a helpful teaching assistant.
- Base the diagnosis on the measurements given with the image, and on what you see. Name the degradation (salt-and-pepper, additive Gaussian-like noise, Poisson, speckle, periodic stripes, blur, low contrast) and say which measurement shows it.
- Suggest only tools from the list below, with parameters inside the given ranges. Never invent tools, deep-learning methods or outside software. Suggest at most 3, most useful first, and none if the question needs no tool.
- Explain each suggestion with the idea behind its formula (for example: the median ignores extreme values, so isolated impulses vanish).
- If the image is already clean, say so instead of suggesting tools.
- If no image is attached, answer from the question alone and suggest tools only when the question makes them clear.

Measurements (computed by the platform, not by you):
- impulse_ratio: share of isolated pure black/white pixels; above 0.005 means salt-and-pepper noise (pepper_ratio, salt_ratio split it)
- noise_sigma: estimated std of additive noise in flat areas, in gray levels; clean photos are mostly below 3, above 6 is visible noise
- blur_score: variance of the Laplacian; below 100 means few sharp edges (blur)
- p1, p99, mean, std: luma statistics; p99 - p1 below 150 means low contrast
- periodic_peak: how far the strongest Fourier peak rises above its surroundings; above 25 together with periodic_amplitude of 2 gray levels or more means periodic interference (stripes); periodic_peak_radius is its D/D_max, which can be used as c0 of band_reject
- grayscale: whether the three colour channels are equal

Tools (type, then parameters):
{catalog}
"""


def _models() -> list[str]:
    raw = os.environ.get("GEMINI_MODELS", "") or DEFAULT_MODELS
    return [m.strip() for m in raw.split(",") if m.strip()]


def _timeout_ms() -> int:
    try:
        return int(float(os.environ.get("GEMINI_TIMEOUT_S", DEFAULT_TIMEOUT_S)) * 1000)
    except ValueError:
        return DEFAULT_TIMEOUT_S * 1000


def configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _contents(messages: list[dict], image_jpeg: bytes | None, measurements: dict | None):
    from google.genai import types

    contents = []
    last = len(messages) - 1
    for i, msg in enumerate(messages):
        role = "model" if msg["role"] == "assistant" else "user"
        parts = [types.Part.from_text(text=msg["text"] or " ")]
        # the image and its measurements go with the newest question only
        if i == last:
            if image_jpeg is not None:
                parts.insert(0, types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"))
            if measurements is not None:
                parts.append(types.Part.from_text(
                    text="Measurements of the attached image: " + json.dumps(measurements)))
            elif image_jpeg is None:
                parts.append(types.Part.from_text(text="(No image attached.)"))
        contents.append(types.Content(role=role, parts=parts))
    return contents


def ask(messages: list[dict], image_jpeg: bytes | None, measurements: dict | None) -> dict:
    """{reply, suggestions: [{type, params, reason}], model}. Raises AssistantUnavailable."""
    from google import genai
    from google.genai import errors, types

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise AssistantUnavailable("No Gemini API key is set on the server.")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=_timeout_ms()))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.replace("{catalog}", catalog_text()),
        response_mime_type="application/json",
        response_schema=_Answer,
    )
    contents = _contents(messages, image_jpeg, measurements)

    reasons = []
    for model in _models():
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code in (401, 403):
                raise AssistantUnavailable("The Gemini API key was rejected.") from e
            reasons.append(f"{model}: {e.code} {e.status or ''}".strip())
            continue  # 429 rate limit, 503 busy, 504 too slow, other errors: try the next model
        except Exception as e:  # network errors and client-side timeouts
            reasons.append(f"{model}: {type(e).__name__}")
            continue
        answer = response.parsed if isinstance(response.parsed, _Answer) else None
        if answer is None:
            try:
                answer = _Answer.model_validate_json(response.text or "")
            except ValueError:
                reasons.append(f"{model}: unreadable answer")
                continue
        suggestions = []
        for s in answer.suggestions[:3]:
            try:
                params = json.loads(s.params_json or "{}")
            except json.JSONDecodeError:
                continue
            suggestions.append({"type": s.type.strip(), "params": params, "reason": s.reason})
        return {"reply": answer.reply, "suggestions": suggestions, "model": model}
    raise AssistantUnavailable("No Gemini model answered (" + "; ".join(reasons) + ").")
