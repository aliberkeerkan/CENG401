"""Gemini client: the model chain, the prompt and the JSON answer format.

Settings come from the environment (backend/.env, loaded in main.py):

  GEMINI_API_KEY    the key from Google AI Studio (free tier); without it the
                    assistant answers with the rule-based fallback only
  GEMINI_MODELS     comma-separated chain, tried in order; default
                    "gemini-3.6-flash,gemini-3.5-flash-lite". A model that is
                    over its rate limit (429), overloaded (503) or too slow
                    (504 / timeout) hands the question to the next one.
                    When every model was only overloaded (503/500), the
                    chain is tried once more after 2 s.
  GEMINI_TIMEOUT_S  seconds to wait for one model, default 60

The model answers in JSON: a reply text plus up to three suggested tools,
each as {type, params_json, reason}. params_json is a JSON string because
the parameters differ per tool; catalog.validate_suggestion checks them.
"""

import json
import os
import time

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
- Look at the picture first, then use the measurements given with it as evidence. Name the degradation (salt-and-pepper, additive Gaussian-like noise, Poisson, speckle, periodic stripes, blur, low contrast, dark or bright exposure) and say what shows it.
- The thresholds below are hints, not rules. A threshold crossed does not oblige a tool, and the first tool that comes to mind is not always the best: a night photo with a narrow range may be meant to be dark; a dark, low-contrast image is often served better by histogram equalization or histogram matching than by linear contrast stretching. Weigh the options against what the user wants and choose; when two tools fit, suggest both and say how they differ.
- Read the earlier messages: if the user rejected a suggestion or asked for something else, follow that instead of repeating it. The tools you suggested earlier are listed in brackets under your earlier answers.
- Suggest only tools from the list below, with parameters inside the given ranges. Never invent tools, deep-learning methods or outside software. Suggest at most 3, most useful first, and none if the question needs no tool.
- Explain each suggestion with the idea behind its formula (for example: the median ignores extreme values, so isolated impulses vanish).
- If the user asks for a specific tool (for example histogram matching or equalization), suggest that tool first, with the parameters that suit this image, and explain the choice from the measurements. You may add a better alternative after it, but never replace the requested tool with another one.
- If the image is already clean, say so instead of suggesting tools, unless the user asked for a tool.
- If no image is attached, answer from the question alone and suggest tools only when the question makes them clear.

Measurements (computed by the platform, not by you; the numbers are typical values, not hard limits):
- impulse_ratio: share of isolated pure black/white pixels; above about 0.005 suggests salt-and-pepper noise (pepper_ratio, salt_ratio split it)
- noise_sigma: estimated std of additive noise in flat areas, in gray levels; clean photos are mostly below 3, above about 6 is usually visible noise
- blur_score: variance of the Laplacian; below about 100 suggests few sharp edges (blur), but flat or dark scenes also score low
- p1, p99, mean, std: luma statistics; p99 - p1 below about 150 suggests low contrast; a low mean is a dark image
- periodic_peak: how far the strongest Fourier peak rises above its surroundings; above about 25 together with periodic_amplitude of 2 gray levels or more suggests periodic interference (stripes); periodic_peak_radius is its D/D_max, which can be used as c0 of band_reject
- grayscale: whether the three colour channels are equal

Colour images:
- Tools with apply_to work on each RGB channel separately by default, which changes the colours of a colour image (equalizing or matching R, G and B on their own can turn a photo pink or gray). When the user wants better brightness or contrast and not different colours, and the image is not grayscale, set "apply_to": "y" in params_json (only the luma changes, the colours stay); "v" does the same with HSV value. Keep "rgb" for grayscale images or when changing the colours is the aim, and say which one you chose.

Histograms (G&W 3.3):
- histogram_equalization has no parameters: it spreads the gray levels so the histogram becomes as flat as possible; strong on dark or low-contrast images, but it can exaggerate noise.
- histogram_matching with target "gaussian" reshapes the histogram into a Gaussian: mean sets the overall brightness of the result (about 110-140 for a normal exposure), std sets its contrast (about 45-60 spreads the levels over most of 0-255, 20-35 is softer). Choose them from the image: for a dark image (low mean) raise the mean towards mid-gray; for a narrow p1-p99 range use a larger std. Give the numbers and say why.
- histogram_matching with target "image" copies the brightness distribution of a reference image named with "reference" (never an id). "original" brings back the original's distribution after other steps.

{view}
Tools (type, then parameters):
{catalog}
"""

# What the user is looking at, per view of the platform (added to the prompt)
VIEW_PROMPTS = {
    "edit": """Where the user is: the Edit view. The attached image is the current result (after the steps applied so far), the original, or a file. "Open tool" opens a suggestion in the tools panel; the user previews it and applies it as the next step.
""",
    "camera": """Where the user is: the Camera view. The attached image is one frame of the user's live camera at the moment of the question: either the processed picture (after the tools in the chain) or the raw camera picture, as the message says. Webcam frames are small (at most 640 px), often noisy in low light, slightly blurred and compressed; judge them as a live picture, not as a photograph. Suggest only the tools listed below: they are the ones that run live, with windows of at most 7 x 7. Its "Try on camera" button opens a suggestion on the live picture, where the user sees its effect at once and may add it to the chain. Prefer tools that keep a live frame rate; say when a tool is slow (detectors, band filters, Kalman).
""",
    "compare": """Where the user is: the Compare view. A base image and up to five numbered cards, each one tool applied to the base image on its own (not on top of each other). When several images are attached they are the base image and the cards, each labelled, with measurements for each in the same order: compare them, say which card does best for the user's goal and why, with the numbers (noise_sigma, blur_score, p1-p99, mean) and what you see, and the trade-off of each (for example less noise but softer edges). Its "Add as a card" button puts a suggestion into the next free card, so the user can compare it with the others.
""",
}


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


def _contents(messages: list[dict], images: list[tuple[str, bytes]], measurements: dict | None):
    """The conversation for the model; images ([(label, jpeg)]) and their
    measurements go with the newest question only."""
    from google.genai import types

    contents = []
    last = len(messages) - 1
    for i, msg in enumerate(messages):
        role = "model" if msg["role"] == "assistant" else "user"
        text = msg["text"] or " "
        # the tools an earlier answer suggested, so "no, use matching instead"
        # is understood against what was actually proposed
        if msg.get("suggestions"):
            text += "\n\n[Tools suggested in this answer: " + "; ".join(
                f"{sg['type']} {json.dumps(sg.get('params') or {})}" for sg in msg["suggestions"]) + "]"
        parts = [types.Part.from_text(text=text)]
        # the image and its measurements go with the newest question only
        if i == last:
            pictures = []
            for label, jpeg in images:
                if label:
                    pictures.append(types.Part.from_text(text=f"Image: {label}"))
                pictures.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
            parts = pictures + parts
            if measurements is not None:
                what = "each attached image, in order" if "panels" in measurements else "the attached image"
                parts.append(types.Part.from_text(text=f"Measurements of {what}: " + json.dumps(measurements)))
            elif not images:
                parts.append(types.Part.from_text(text="(No image attached.)"))
        contents.append(types.Content(role=role, parts=parts))
    return contents


def system_prompt(view: str = "edit") -> str:
    return SYSTEM_PROMPT.replace("{view}", VIEW_PROMPTS[view]).replace("{catalog}", catalog_text(view))


def ask(messages: list[dict], images: list[tuple[str, bytes]], measurements: dict | None,
        view: str = "edit") -> dict:
    """{reply, suggestions: [{type, params, reason}], model}. Raises AssistantUnavailable.

    images: [(label, jpeg)], the label empty for a single image."""
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise AssistantUnavailable("No Gemini API key is set on the server.")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=_timeout_ms()))
    config = types.GenerateContentConfig(
        system_instruction=system_prompt(view),
        response_mime_type="application/json",
        response_schema=_Answer,
    )
    contents = _contents(messages, images, measurements)

    # A busy model (503) is often free again a moment later: when every
    # model in the chain was only busy, the chain is tried once more.
    reasons: list[str] = []
    for attempt in range(1 + RETRIES):
        if attempt:
            if not all(r.endswith(_BUSY) for r in reasons):
                break
            time.sleep(RETRY_DELAY_S)
            reasons = []
        for model in _models():
            answer = _try(client, model, contents, config, reasons)
            if answer is not None:
                return answer
    tried = " after a second try" if attempt else ""
    raise AssistantUnavailable(f"No Gemini model answered{tried} (" + "; ".join(reasons) + ").")


_BUSY = ("UNAVAILABLE", "INTERNAL")  # 503 and 500; timeouts are not retried (they already took long)
RETRIES = 1
RETRY_DELAY_S = 2.0


def _try(client, model: str, contents, config, reasons: list[str]) -> dict | None:
    """The answer of one model, or None after noting in reasons why it failed."""
    from google.genai import errors

    try:
        response = client.models.generate_content(model=model, contents=contents, config=config)
    except errors.APIError as e:
        if e.code in (401, 403):
            raise AssistantUnavailable("The Gemini API key was rejected.") from e
        reasons.append(f"{model}: {e.code} {e.status or ''}".strip())
        return None  # 429 rate limit, 503 busy, 504 too slow, other errors: try the next model
    except Exception as e:  # network errors and client-side timeouts
        reasons.append(f"{model}: {type(e).__name__}")
        return None
    answer = response.parsed if isinstance(response.parsed, _Answer) else None
    if answer is None:
        try:
            answer = _Answer.model_validate_json(response.text or "")
        except ValueError:
            reasons.append(f"{model}: unreadable answer")
            return None
    suggestions = []
    for s in answer.suggestions[:3]:
        try:
            params = json.loads(s.params_json or "{}")
        except json.JSONDecodeError:
            continue
        suggestions.append({"type": s.type.strip(), "params": params, "reason": s.reason})
    return {"reply": answer.reply, "suggestions": suggestions, "model": model}
