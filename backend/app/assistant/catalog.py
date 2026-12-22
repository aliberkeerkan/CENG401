"""The tool list the assistant may suggest, built from the request schemas.

The model sees every operation with its parameters and their allowed ranges,
taken from the Pydantic models in schemas.py, so a new operation shows up in
the prompt without editing this file. Its suggestions are checked with the
same schemas before they reach the browser: an unknown tool or an out-of-range
value is dropped, never shown.

Ask AI is in three views, and each offers its own tools:
  edit     every tool except crop and resize
  compare  the same, applied to the base image in a numbered card
  camera   only the tools of the Camera tab (frontend/src/Camera.jsx,
           CAMERA_GROUPS), with windows of at most 7 x 7
"""

import json
import typing
from functools import lru_cache

from pydantic import TypeAdapter, ValidationError

from ..schemas import CHANNEL_OPS, Operation

# Tools the assistant never suggests: crop and resize need coordinates or
# sizes chosen by the user, not by an image diagnosis.
EXCLUDED = {"crop", "resize"}

# Histogram matching to an image needs that image's upload id, which the
# model cannot know. It names the reference instead, and the browser uploads
# that image (or uses the original) when the user opens the suggestion. The
# names are the ids of the built-in samples (frontend/src/builtinSamples.js).
REFERENCES = {
    "original": "the original of the image being edited (brings back its own brightness distribution)",
    "gauss": "Gauss demo, fine detail",
    "median": "Median demo, noise and edges",
    "iso100": "ISO 100, a low-noise photo",
    "lenna": "Lenna, a balanced classic portrait with mid tones",
    "ocean": "Ocean texture, smooth regions",
    "wildcat": "Wildcat detail, a well exposed animal photo",
    "diagram": "Diagram, flat graphics",
    "line-railway": "Railway tracks, outdoor photo",
    "lane-yellow-left": "Highway road with a yellow and a white lane line, outdoor photo",
    "lane-white-right": "Highway road with white lane lines, outdoor photo",
    "edge-butterfly": "Butterfly, colourful close-up",
    "corner-cube": "Rubik's cube, strong colours",
}

VIEWS = ("edit", "camera", "compare")

# The tools of the Camera tab (CAMERA_GROUPS in frontend/src/Camera.jsx) and
# its window limit (WINDOW_LIMIT there): larger windows drop below a live rate.
CAMERA_TOOLS = frozenset({
    "grayscale", "color_space", "brightness", "contrast", "histogram_equalization", "histogram_matching",
    "gaussian_blur", "sharpen",
    "salt_pepper_noise", "quantization_noise", "uniform_noise", "rayleigh_noise",
    "exponential_noise", "gamma_noise", "poisson_noise",
    "arithmetic_mean", "geometric_mean", "harmonic_mean", "median", "minimum", "maximum", "midpoint",
    "band_reject", "band_pass", "wiener", "kalman",
    "denoise_salt_pepper", "denoise_uniform", "denoise_quantization", "denoise_poisson",
    "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma",
    "line_detection", "edge_detection", "corner_detection", "keypoint_detection", "lane_detection",
})
CAMERA_WINDOW_LIMIT = 7


def references(view: str) -> dict:
    """The reference names of histogram matching in a view. "original" is the
    image being edited: in the Camera there is none, and in Compare the
    cards already start from the base image, so matching it to itself would
    change nothing."""
    return REFERENCES if view == "edit" else {k: v for k, v in REFERENCES.items() if k != "original"}


_OPERATION_ADAPTER = TypeAdapter(Operation)


def _operation_models() -> dict[str, type]:
    """operation type -> its params model, read from the Operation union."""
    union = typing.get_args(Operation)[0]
    models = {}
    for op_model in typing.get_args(union):
        op_type = typing.get_args(op_model.model_fields["type"].annotation)[0]
        params = op_model.model_fields["params"].annotation
        # "EmptyParams | None" and similar: keep the model, drop the None
        args = [a for a in typing.get_args(params) if a is not type(None)]
        models[op_type] = args[0] if args else params
    return models


PARAM_MODELS = {k: v for k, v in _operation_models().items() if k not in EXCLUDED}


def tools(view: str = "edit") -> dict:
    """operation type -> params model, of the tools Ask AI may suggest in a view."""
    if view == "camera":
        return {k: v for k, v in PARAM_MODELS.items() if k in CAMERA_TOOLS}
    return PARAM_MODELS


def _describe_field(name: str, schema: dict, required: bool) -> str:
    kind = schema.get("type")
    if "enum" in schema:
        kind = " | ".join(json.dumps(v) for v in schema["enum"])
    elif "const" in schema:
        kind = json.dumps(schema["const"])
    parts = [f"{name}: {kind or 'value'}"]
    low = schema.get("minimum", schema.get("exclusiveMinimum"))
    high = schema.get("maximum", schema.get("exclusiveMaximum"))
    if low is not None or high is not None:
        parts.append(f"range [{low}, {high}]")
    if "default" in schema:
        parts.append(f"default {json.dumps(schema['default'])}")
    elif required:
        parts.append("required")
    text = ", ".join(parts)
    if schema.get("description"):
        text += f" ({schema['description']})"
    return text


@lru_cache(maxsize=len(VIEWS))
def catalog_text(view: str = "edit") -> str:
    """One block per tool of the view, for the system prompt."""
    refs = references(view)
    blocks = []
    for op_type, model in tools(view).items():
        schema = model.model_json_schema()
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        doc = (model.__doc__ or "").strip().splitlines()[0] if model.__doc__ else ""
        lines = [f"- {op_type}" + (f": {doc}" if doc else "")]
        for name, prop in props.items():
            if name == "seed":
                continue  # the platform picks the noise pattern
            if name == "reference_id":  # named instead, see REFERENCES
                names = " | ".join(json.dumps(k) for k in refs)
                lines.append(f"    reference: {names} (required when target is \"image\"; "
                             + "; ".join(f"{k} = {v}" for k, v in refs.items()) + ")")
                continue
            if "anyOf" in prop:  # Optional fields
                prop = {**next((p for p in prop["anyOf"] if p.get("type") != "null"), {}),
                        **{k: v for k, v in prop.items() if k != "anyOf"}}
            if "$ref" in prop:
                ref = prop["$ref"].split("/")[-1]
                prop = {**schema.get("$defs", {}).get(ref, {}), **{k: v for k, v in prop.items() if k != "$ref"}}
            if view == "camera" and name == "size":
                prop = {**prop, "maximum": min(prop.get("maximum", CAMERA_WINDOW_LIMIT), CAMERA_WINDOW_LIMIT)}
            lines.append("    " + _describe_field(name, prop, name in required))
        if op_type in CHANNEL_OPS:
            lines.append('    apply_to: "rgb" | "y" | "v", default "rgb" (rgb: each colour channel on its own, '
                         'which also shifts the colours of a colour image; y: only the YCbCr luma, v: only the '
                         'HSV value; y and v change the brightness and keep the colours)')
        elif not props:
            lines.append("    (no parameters)")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def validate_suggestion(op_type: str, params: dict, view: str = "edit") -> dict | None:
    """The operation as {type, params} if it is valid in the view, otherwise None.

    Histogram matching to an image comes back with "reference" (a name from
    REFERENCES) instead of reference_id; the browser resolves it. apply_to
    is written among the params, where the browser keeps it, and only when
    it is not "rgb".
    """
    if op_type not in tools(view) or not isinstance(params, dict):
        return None
    if view == "camera" and isinstance(params.get("size"), (int, float)) and params["size"] > CAMERA_WINDOW_LIMIT:
        return None
    apply_to = params.get("apply_to", "rgb")
    apply_to = apply_to.strip().lower() if isinstance(apply_to, str) else apply_to
    params = {k: v for k, v in params.items() if k != "apply_to"}
    reference = None
    if op_type == "histogram_matching":
        reference = params.get("reference")
        params = {k: v for k, v in params.items() if k not in ("reference", "reference_id")}
        if params.get("target") == "image":
            if not isinstance(reference, str) or reference.strip().lower() not in references(view):
                return None
            reference = reference.strip().lower()
            params["reference_id"] = "named"  # stands in for the id while checking the rest
    try:
        op = _OPERATION_ADAPTER.validate_python({"type": op_type, "apply_to": apply_to, "params": params})
    except ValidationError:
        return None
    out = op.params.model_dump(exclude={"seed"})
    if op_type == "histogram_matching":
        out.pop("reference_id", None)
        if out["target"] == "image":
            out["reference"] = reference
            out.pop("mean", None)  # the Gaussian's values mean nothing here
            out.pop("std", None)
    if op.apply_to != "rgb":
        out["apply_to"] = op.apply_to
    return {"type": op_type, "params": out}
