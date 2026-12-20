"""The "Ask AI" assistant: measurements, the tool catalog, the fallback and
POST /assistant/chat. No test calls Gemini: the key is cleared and the model
call is replaced, so the suite runs offline and spends no quota."""

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.assistant import gemini
from app.assistant.catalog import REFERENCES, catalog_text, validate_suggestion
from app.assistant.diagnostics import measure
from app.assistant.fallback import requested_tools, suggest
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_gemini_key(monkeypatch):
    """backend/.env may hold a real key; tests must never use it."""
    monkeypatch.setenv("GEMINI_API_KEY", "")


def scene(h=192, w=256):
    """A smooth test picture: gradients and a few soft blobs, no noise."""
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    base = 60 + 120 * (xx / w) + 30 * np.sin(yy / 23.0)
    blob = 50 * np.exp(-(((xx - w * 0.6) ** 2 + (yy - h * 0.4) ** 2) / (2 * 25.0 ** 2)))
    gray = np.clip(base + blob, 0, 255)
    return np.repeat(gray[..., None], 3, axis=-1)


def with_salt_pepper(rgb, p=0.04, seed=1):
    rng = np.random.default_rng(seed)
    u = rng.random(rgb.shape[:2])
    out = rgb.copy()
    out[u < p / 2] = 0
    out[(u >= p / 2) & (u < p)] = 255
    return out


def with_gaussian(rgb, sigma=10.0, seed=2):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, rgb.shape[:2])[..., None]
    return np.clip(rgb + noise, 0, 255)


def png(rgb):
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def chat(payload, file=None):
    files = {"file": ("x.png", file, "image/png")} if file is not None else None
    return client.post("/assistant/chat", data={"payload": json.dumps(payload)}, files=files)


# ---------- measurements ----------

def test_clean_scene_measures_clean():
    m = measure(scene())
    assert m["impulse_ratio"] < 0.001
    assert m["noise_sigma"] < 3
    # a noise-free image may show a prominent spike, but it is invisibly small
    assert m["periodic_peak"] < 25 or m["periodic_amplitude"] < 2


def test_salt_pepper_is_measured_as_impulses():
    m = measure(with_salt_pepper(scene(), p=0.04))
    assert 0.02 < m["impulse_ratio"] < 0.06
    assert m["pepper_ratio"] > 0 and m["salt_ratio"] > 0


def test_white_background_is_not_salt():
    """Large flat white areas are image content, not impulse noise."""
    rgb = scene()
    rgb[:, :100] = 255
    assert measure(rgb)["impulse_ratio"] < 0.001


def test_noise_sigma_tracks_added_gaussian_noise():
    m = measure(with_gaussian(scene(), sigma=10))
    assert 7 < m["noise_sigma"] < 13


def test_stripes_give_a_periodic_peak():
    rgb = scene()
    yy = np.arange(rgb.shape[0])[:, None, None]
    m = measure(np.clip(rgb + 25 * np.sin(2 * np.pi * 0.2 * yy), 0, 255))
    assert m["periodic_peak"] > 25 and 20 < m["periodic_amplitude"] < 30
    assert 0.1 < m["periodic_peak_radius"] < 0.9


def test_blur_lowers_blur_score():
    import cv2
    sharp = scene()
    sharp[60:120, 80:160] = 230  # a hard-edged square
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    assert measure(blurred)["blur_score"] < measure(sharp)["blur_score"] / 5


# ---------- catalog ----------

def test_catalog_lists_tools_with_ranges_but_not_crop():
    text = catalog_text()
    assert "- median" in text and "size: integer, range [3, 15]" in text
    assert "- crop" not in text and "- resize" not in text
    assert "seed" not in text


def test_validate_suggestion_accepts_valid_and_drops_invalid():
    assert validate_suggestion("median", {"size": 5}) == {"type": "median", "params": {"size": 5}}
    assert validate_suggestion("median", {"size": 4}) is None  # even window
    assert validate_suggestion("median", {"size": 99}) is None  # out of range
    assert validate_suggestion("magic_ai_filter", {}) is None  # unknown tool
    assert validate_suggestion("crop", {"x": 0, "y": 0, "width": 2, "height": 2}) is None  # excluded
    noise = validate_suggestion("salt_pepper_noise", {"p_pepper": 0.1, "p_salt": 0.1})
    assert noise is not None and "seed" not in noise["params"]


def test_catalog_offers_histogram_matching_with_named_references():
    text = catalog_text()
    assert "- histogram_matching" in text and "- histogram_equalization" in text
    assert "reference_id" not in text  # the model names the reference, it never sees ids
    assert '"original"' in text and '"lenna"' in text


def test_matching_suggestion_names_its_reference():
    gauss = validate_suggestion("histogram_matching", {"target": "gaussian", "mean": 120, "std": 50})
    assert gauss == {"type": "histogram_matching", "params": {"target": "gaussian", "mean": 120, "std": 50}}
    ref = validate_suggestion("histogram_matching", {"target": "image", "reference": "Lenna"})
    assert ref == {"type": "histogram_matching", "params": {"target": "image", "reference": "lenna"}}
    # an invented name or a raw id is dropped
    assert validate_suggestion("histogram_matching", {"target": "image", "reference": "img_1234abcd"}) is None
    assert validate_suggestion("histogram_matching", {"target": "image", "reference_id": "img_1234abcd"}) is None
    assert validate_suggestion("histogram_matching", {"target": "gaussian", "std": 500}) is None


def test_suggestions_may_choose_the_channel():
    assert "apply_to" in catalog_text().split("- histogram_matching")[1].split("\n- ")[0]
    eq = validate_suggestion("histogram_equalization", {"apply_to": "Y"})
    assert eq == {"type": "histogram_equalization", "params": {"apply_to": "y"}}
    # rgb is the default and stays out of the params; invalid targets are dropped
    assert validate_suggestion("contrast", {"r_min": 1, "r_max": 100, "apply_to": "rgb"})["params"] == {"r_min": 1, "r_max": 100}
    assert validate_suggestion("median", {"apply_to": "hsl"}) is None
    assert validate_suggestion("grayscale", {"apply_to": "y"}) is None  # grayscale always works on RGB


def test_fallback_matches_colour_images_on_luma():
    colour = scene() * 0.35
    colour[..., 0] *= 1.3  # reddish: no longer gray
    _, suggestions = suggest(measure(colour), "histogram matching")
    assert suggestions[0]["params"]["apply_to"] == "y"
    _, suggestions = suggest(measure(scene() * 0.35), "histogram matching")
    assert "apply_to" not in suggestions[0]["params"]  # a gray image needs no channel choice


def test_reference_names_are_the_built_in_samples():
    """REFERENCES must list the ids of frontend/src/builtinSamples.js (plus "original")."""
    js = Path(__file__).resolve().parents[2] / "frontend" / "src" / "builtinSamples.js"
    if not js.exists():
        pytest.skip("frontend not next to the backend")
    ids = set(re.findall(r'id:\s*"([^"]+)"', js.read_text(encoding="utf-8")))
    assert set(REFERENCES) - {"original"} == ids


# ---------- rule-based fallback ----------

def test_requested_tools_are_found_in_english_and_turkish():
    assert requested_tools("hayır histogram matching kullanmak istiyorum") == ["histogram_matching"]
    assert requested_tools("Histogram EŞİTLEME yap, sonra medyan") == ["histogram_equalization", "median"]
    assert requested_tools("histogram eşleştirme nasıl yapılır") == ["histogram_matching"]
    assert requested_tools("Which filter should I use to enhance this image?") == []
    assert requested_tools("Bu görseldeki gürültüyü nasıl temizlerim?") == []


def test_fallback_puts_the_requested_tool_first():
    dark = scene() * 0.35  # dark and narrow, so contrast would be the measured suggestion
    findings, suggestions = suggest(measure(dark), "hayır histogram matching kullanmak istiyorum")
    assert suggestions[0]["type"] == "histogram_matching"
    p = suggestions[0]["params"]
    assert p["target"] == "gaussian" and p["mean"] == 128 and 40 <= p["std"] <= 60
    assert any(s["type"] == "contrast" for s in suggestions)  # the measured finding still follows
    assert any("low contrast" in f for f in findings)


def test_fallback_answers_a_named_tool_without_an_image():
    findings, suggestions = suggest(None, "histogram equalization uygula")
    assert [s["type"] for s in suggestions] == ["histogram_equalization"] and findings == []



def test_fallback_suggests_median_for_salt_pepper():
    findings, suggestions = suggest(measure(with_salt_pepper(scene())))
    assert suggestions[0]["type"] == "median"
    assert any("salt-and-pepper" in f for f in findings)


def test_fallback_suggests_wiener_for_gaussian_noise():
    _, suggestions = suggest(measure(with_gaussian(scene(), sigma=12)))
    assert suggestions[0]["type"] == "denoise_gaussian"
    assert 8 < suggestions[0]["params"]["noise_std"] < 16


def test_fallback_suggestions_are_valid_operations():
    for rgb in (scene(), with_salt_pepper(scene()), with_gaussian(scene())):
        for s in suggest(measure(rgb))[1]:
            assert validate_suggestion(s["type"], s["params"]) is not None


# ---------- POST /assistant/chat ----------

def test_chat_without_key_answers_from_measurements():
    r = chat({"messages": [{"role": "user", "text": "Which filter?"}], "attach": "file"},
             file=png(with_salt_pepper(scene())))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "fallback" and body["notice"]
    assert body["suggestions"][0]["type"] == "median"
    assert body["measurements"]["impulse_ratio"] > 0.01


def test_chat_attaches_the_current_result(monkeypatch):
    """attach=result: the measurements are of the image after the applied steps."""
    up = client.post("/upload", files={"file": ("a.png", png(scene()), "image/png")}).json()
    ops = [{"type": "salt_pepper_noise", "params": {"p_pepper": 0.03, "p_salt": 0.03}}]
    r = chat({"messages": [{"role": "user", "text": "?"}], "attach": "result",
              "image_id": up["image_id"], "operations": ops})
    assert r.status_code == 200 and r.json()["measurements"]["impulse_ratio"] > 0.02
    r = chat({"messages": [{"role": "user", "text": "?"}], "attach": "original", "image_id": up["image_id"]})
    assert r.json()["measurements"]["impulse_ratio"] < 0.001


def test_chat_uses_gemini_and_drops_invalid_suggestions(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}

    def fake_ask(messages, images, measurements, view="edit"):
        seen.update(messages=messages, image=images[0][1], m=measurements, view=view)
        return {"reply": "Salt-and-pepper noise; use a median.", "model": "fake-model", "suggestions": [
            {"type": "median", "params": {"size": 3}, "reason": "removes impulses"},
            {"type": "median", "params": {"size": 4}, "reason": "even window, invalid"},
            {"type": "deep_denoiser", "params": {}, "reason": "not a platform tool"},
        ]}

    monkeypatch.setattr(gemini, "ask", fake_ask)
    history = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello"},
               {"role": "user", "text": "Which filter?"}]
    r = chat({"messages": history, "attach": "file"}, file=png(with_salt_pepper(scene())))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "gemini" and body["model"] == "fake-model"
    assert [s["type"] for s in body["suggestions"]] == ["median"]
    assert len(seen["messages"]) == 3 and seen["image"][:2] == b"\xff\xd8"  # a JPEG was sent
    assert seen["m"]["impulse_ratio"] > 0.01


def test_chat_falls_back_when_no_model_answers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def busy(*_):
        raise gemini.AssistantUnavailable("No Gemini model answered (fake: 503).")

    monkeypatch.setattr(gemini, "ask", busy)
    r = chat({"messages": [{"role": "user", "text": "?"}], "attach": "file"}, file=png(with_gaussian(scene())))
    body = r.json()
    assert body["mode"] == "fallback" and "503" in body["notice"]
    assert body["suggestions"][0]["type"] == "denoise_gaussian"


def test_chat_fallback_follows_the_question(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def busy(*_):
        raise gemini.AssistantUnavailable("No Gemini model answered (fake: 503).")

    monkeypatch.setattr(gemini, "ask", busy)
    r = chat({"messages": [{"role": "user", "text": "histogram matching kullanmak istiyorum"}], "attach": "file"},
             file=png(scene() * 0.35))
    assert r.json()["suggestions"][0]["type"] == "histogram_matching"


def test_busy_models_are_tried_once_more(monkeypatch):
    """Every model 503: the chain runs a second time; another error: no retry."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODELS", "m1,m2")
    monkeypatch.setattr(gemini, "RETRY_DELAY_S", 0)
    calls = []

    def fake_try(client, model, contents, config, reasons):
        calls.append(model)
        if len(calls) <= 2:
            reasons.append(f"{model}: 503 UNAVAILABLE")
            return None
        return {"reply": "ok", "suggestions": [], "model": model}

    monkeypatch.setattr(gemini, "_try", fake_try)
    assert gemini.ask([{"role": "user", "text": "?"}], [], None)["model"] == "m1"
    assert calls == ["m1", "m2", "m1"]

    calls.clear()

    def rate_limited(client, model, contents, config, reasons):
        calls.append(model)
        reasons.append(f"{model}: 429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(gemini, "_try", rate_limited)
    with pytest.raises(gemini.AssistantUnavailable):
        gemini.ask([{"role": "user", "text": "?"}], [], None)
    assert calls == ["m1", "m2"]


def test_chat_without_image_and_without_key():
    r = chat({"messages": [{"role": "user", "text": "What does a spatial filter do?"}]})
    body = r.json()
    assert r.status_code == 200 and body["mode"] == "fallback"
    assert body["suggestions"] == [] and body["measurements"] is None


def test_chat_rejects_bad_payloads():
    assert chat({"messages": [{"role": "assistant", "text": "x"}]}).status_code == 422
    assert chat({"messages": [{"role": "user", "text": "x"}], "attach": "result"}).status_code == 422
    assert chat({"messages": [{"role": "user", "text": "x"}], "attach": "file"}).status_code == 422
    assert chat({"messages": []}).status_code == 422
    r = client.post("/assistant/chat", data={"payload": "not json"})
    assert r.status_code == 422


def test_earlier_suggestions_reach_the_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}

    def fake_ask(messages, images, measurements, view="edit"):
        seen["messages"] = messages
        return {"reply": "ok", "model": "fake", "suggestions": []}

    monkeypatch.setattr(gemini, "ask", fake_ask)
    history = [{"role": "user", "text": "which tool?"},
               {"role": "assistant", "text": "Use contrast.", "suggestions": [{"type": "contrast", "params": {"r_min": 1, "r_max": 101}}]},
               {"role": "user", "text": "no, histogram matching"}]
    assert chat({"messages": history}).status_code == 200
    assert seen["messages"][1]["suggestions"] == [{"type": "contrast", "params": {"r_min": 1, "r_max": 101}}]


def test_earlier_suggestions_are_written_into_the_prompt():
    pytest.importorskip("google.genai")
    contents = gemini._contents(
        [{"role": "user", "text": "?"},
         {"role": "assistant", "text": "Use contrast.", "suggestions": [{"type": "contrast", "params": {"r_min": 1}}]},
         {"role": "user", "text": "no"}], [], None)
    assert 'contrast {"r_min": 1}' in contents[1].parts[0].text


def test_prompt_treats_thresholds_as_hints():
    assert "hints, not rules" in gemini.SYSTEM_PROMPT


# ---------- views: camera and compare ----------

def test_camera_tools_are_the_camera_tab():
    """catalog.CAMERA_TOOLS must list the tools of CAMERA_GROUPS in Camera.jsx."""
    from app.assistant.catalog import CAMERA_TOOLS
    js = Path(__file__).resolve().parents[2] / "frontend" / "src" / "Camera.jsx"
    if not js.exists():
        pytest.skip("frontend not next to the backend")
    text = js.read_text(encoding="utf-8")
    block = text[text.index("export const CAMERA_GROUPS"):text.index("];", text.index("export const CAMERA_GROUPS"))]
    listed = set()
    for tools_list in re.findall(r"tools:\s*\[([^\]]*)\]", block):
        listed |= set(re.findall(r'"([a-z_]+)"', tools_list))
    assert listed == set(CAMERA_TOOLS)


def test_camera_catalog_and_limits():
    text = catalog_text("camera")
    assert "- median" in text and "size: integer, range [3, 7]" in text
    assert "- adaptive_median" not in text and '"original"' not in text
    assert validate_suggestion("median", {"size": 9}, "camera") is None
    assert validate_suggestion("median", {"size": 7}, "camera") == {"type": "median", "params": {"size": 7}}
    assert validate_suggestion("adaptive_median", {"s_max": 7}, "camera") is None
    assert validate_suggestion("adaptive_median", {"s_max": 7}, "edit") is not None
    # Compare starts every card from the base image: "original" would match it to itself
    assert validate_suggestion("histogram_matching", {"target": "image", "reference": "original"}, "compare") is None
    assert validate_suggestion("histogram_matching", {"target": "image", "reference": "lenna"}, "compare") is not None


def test_each_view_has_its_prompt():
    camera, compare = gemini.system_prompt("camera"), gemini.system_prompt("compare")
    assert "Camera view" in camera and "- adaptive_median" not in camera
    assert "Compare view" in compare and "- adaptive_median" in compare
    assert "{view}" not in gemini.system_prompt("edit")


def test_camera_question_sends_the_frame_with_its_label(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}

    def fake_ask(messages, images, measurements, view="edit"):
        seen.update(images=images, view=view)
        return {"reply": "ok", "model": "fake", "suggestions": [
            {"type": "median", "params": {"size": 5}, "reason": "live"},
            {"type": "adaptive_median", "params": {"s_max": 7}, "reason": "not in the camera"},
            {"type": "median", "params": {"size": 9}, "reason": "window too large for live"},
        ]}

    monkeypatch.setattr(gemini, "ask", fake_ask)
    r = chat({"messages": [{"role": "user", "text": "?"}], "view": "camera", "attach": "file",
              "image_label": "Live frame (processed)"}, file=png(with_salt_pepper(scene())))
    assert r.status_code == 200, r.text
    assert seen["view"] == "camera" and seen["images"][0][0] == "Live frame (processed)"
    assert [s["params"] for s in r.json()["suggestions"]] == [{"size": 5}]


def compare_payload(image_id, text="Which card is best?"):
    return {"messages": [{"role": "user", "text": text}], "view": "compare", "attach": "compare",
            "image_id": image_id, "panels": [
                {"label": "Base image", "operations": []},
                {"label": "1 · Median 5×5", "operations": [{"type": "median", "params": {"size": 5}}]},
                {"label": "2 · Gaussian blur", "operations": [{"type": "gaussian_blur", "params": {"sigma": 0.5}}]},
            ]}


def test_compare_measures_every_card_without_ai():
    up = client.post("/upload", files={"file": ("a.png", png(with_salt_pepper(scene())), "image/png")}).json()
    body = chat(compare_payload(up["image_id"], "hangisi daha iyi, median uygula")).json()
    panels = body["measurements"]["panels"]
    assert [p["label"] for p in panels] == ["Base image", "1 · Median 5×5", "2 · Gaussian blur"]
    assert panels[1]["impulse_ratio"] < panels[0]["impulse_ratio"]  # the median removed the impulses
    assert body["mode"] == "fallback" and "1 · Median 5×5" in body["reply"] and "Least noise" in body["reply"]
    assert body["suggestions"][0]["type"] == "median"  # the tool the question named


def test_compare_sends_every_panel_to_the_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}

    def fake_ask(messages, images, measurements, view="edit"):
        seen.update(images=images, m=measurements, view=view)
        return {"reply": "Card 1 is best.", "model": "fake", "suggestions": []}

    monkeypatch.setattr(gemini, "ask", fake_ask)
    up = client.post("/upload", files={"file": ("a.png", png(scene()), "image/png")}).json()
    assert chat(compare_payload(up["image_id"])).status_code == 200
    assert [label for label, _ in seen["images"]] == ["Base image", "1 · Median 5×5", "2 · Gaussian blur"]
    assert len(seen["m"]["panels"]) == 3 and seen["view"] == "compare"


def test_compare_needs_panels():
    up = client.post("/upload", files={"file": ("a.png", png(scene()), "image/png")}).json()
    payload = compare_payload(up["image_id"])
    payload["panels"] = []
    assert chat(payload).status_code == 422


def test_every_tool_named_in_a_question_gets_valid_values():
    from app.assistant.catalog import tools
    from app.assistant.fallback import _requested
    for view in ("edit", "camera", "compare"):
        for op_type in tools(view):
            params, _ = _requested(op_type, None)
            assert validate_suggestion(op_type, params, view) is not None, (view, op_type, params)


def test_compare_does_not_call_a_noisier_card_sharpest():
    from app.assistant.fallback import compare
    m = {"impulse_ratio": 0, "p1": 30, "p99": 110, "mean": 60}
    panels = [{"label": "Base", "noise_sigma": 5, "blur_score": 500, **m},
              {"label": "1 · median", "noise_sigma": 1.5, "blur_score": 80, **m},
              {"label": "2 · sharpen", "noise_sigma": 4.5, "blur_score": 900, **m},
              {"label": "3 · equalize", "noise_sigma": 16, "blur_score": 12000, **m}]
    findings, _ = compare(panels)
    summary = next(f for f in findings if f.startswith("Least noise"))
    assert "Least noise: 1 · median" in summary and "Sharpest of those that did not add noise: 2 · sharpen" in summary
    assert "More noise than the base: 3 · equalize" in summary
