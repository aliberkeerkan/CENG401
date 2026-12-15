"""Histogram equalization and matching (G&W 3.3): the formulas, the views
on Y and V, the reference image and the API."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.imaging.ops import run_pipeline
from app.imaging.ops.color import rgb_to_hsv, rgb_to_ycbcr
from app.imaging.ops.geometry import OperationError
from app.imaging.ops.histogram import (
    equalization_lut, gaussian_pdf, histogram_equalization, histogram_matching, matching_lut,
)
from app.main import app
from app.schemas import ProcessRequest
from app.storage import store

client = TestClient(app)


def ops(lst):
    return ProcessRequest(image_id="x", operations=lst).operations


def dark_gray(h=60, w=80, seed=0):
    """Low contrast: levels crowded between 40 and 100."""
    rng = np.random.default_rng(seed)
    g = np.floor(rng.normal(70, 12, (h, w)).clip(40, 100) + 0.5)
    return np.repeat(g[..., None], 3, axis=-1)


def colourful(h=60, w=80, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = np.stack([60 + 80 * xx / w, 50 + 60 * yy / h, 90 + 30 * np.sin(xx / 6.0)], axis=-1)
    return np.clip(np.floor(base + rng.integers(-8, 9, (h, w, 3)) + 0.5), 0, 255)


def cdf(gray):
    h = np.bincount(gray.astype(int).ravel(), minlength=256)
    return np.cumsum(h) / gray.size


# ---------- equalization ----------

def test_equalization_lut_is_the_textbook_formula():
    levels = np.array([[0, 0, 1, 1], [1, 2, 2, 3]])
    # p_r = 2/8, 3/8, 2/8, 1/8 -> s_k = 255 * cumsum = 63.75, 159.375, 223.125, 255
    assert equalization_lut(levels)[:4].tolist() == [64, 159, 223, 255]


def test_equalization_spreads_a_crowded_histogram():
    img = dark_gray()
    out = histogram_equalization(img)
    assert out.min() >= 0 and out.max() == 255
    assert out[..., 0].std() > 3 * img[..., 0].std()
    # the cumulative histogram of the result is close to a straight line
    line = (np.arange(256) + 1) / 256
    used = np.unique(out[..., 0]).astype(int)
    assert np.abs(cdf(out[..., 0])[used] - line[used]).max() < 0.06


def test_equalization_is_monotonic_and_keeps_order():
    img = dark_gray()
    out = histogram_equalization(img)
    order = np.argsort(img[..., 0].ravel(), kind="stable")
    assert np.all(np.diff(out[..., 0].ravel()[order]) >= 0)


def test_equalization_on_rgb_shifts_hue_but_on_v_keeps_it():
    """Per-channel equalization stretches R, G and B differently."""
    img = colourful()
    on_rgb, _ = run_pipeline(img, None, ops([{"type": "histogram_equalization"}]))
    on_v, _ = run_pipeline(img, None, ops([{"type": "histogram_equalization", "apply_to": "v"}]))
    h0, sat = rgb_to_hsv(img)[..., 0], rgb_to_hsv(img)[..., 1] > 0.15
    def hue_shift(x):
        return np.median(np.abs((rgb_to_hsv(x)[..., 0] - h0 + 180) % 360 - 180)[sat])
    assert hue_shift(on_v) < 3 < hue_shift(on_rgb)


def test_equalization_on_y_keeps_chroma():
    img = colourful()
    out, _ = run_pipeline(img, None, ops([{"type": "histogram_equalization", "apply_to": "y"}]))
    inside = np.all((out > 0) & (out < 255), axis=-1)
    d = np.abs(rgb_to_ycbcr(out)[..., 1:] - rgb_to_ycbcr(img)[..., 1:])[inside]
    assert d.max() <= 1.0


# ---------- matching ----------

def test_matching_to_a_gaussian_moves_mean_and_spread():
    img = dark_gray()
    out = histogram_matching(img, "gaussian", mean=170, std=25)
    g = out[..., 0]
    assert abs(g.mean() - 170) < 6 and abs(g.std() - 25) < 6


def test_matching_follows_the_three_steps():
    levels = np.array([[0, 0, 1, 1], [1, 2, 2, 3]])
    pdf = np.zeros(256); pdf[200] = 1  # all mass at 200: G jumps from 0 to 255 at z = 200
    lut = matching_lut(levels, pdf)
    # s = 64, 159, 223, 255: 64 is closer to G = 0 (z = 0..199) -> 0; the rest -> 200
    assert lut[:4].tolist() == [0, 200, 200, 200]


def test_matching_to_the_uniform_histogram_is_equalization_up_to_one_level():
    """In the discrete case G(z_q) = 255 (q + 1) / 256 rounds to q or q + 1,
    so G^{-1} can land one level off: matching to a flat histogram is
    equalization within one gray level, not exactly."""
    img = dark_gray()
    levels = img[..., 0].astype(np.intp)
    diff = np.abs(matching_lut(levels, np.ones(256))[levels] - equalization_lut(levels)[levels])
    assert diff.max() <= 1


def test_gaussian_pdf_peaks_at_the_mean():
    assert int(np.argmax(gaussian_pdf(90, 10))) == 90


def test_matching_to_a_reference_image():
    target = colourful(seed=5)
    ref_id = store.add(target.astype(np.uint8), None)
    gray = dark_gray()
    out = histogram_matching(gray, "image", reference_id=ref_id)
    from app.imaging.ops.basic import luma
    ref_y = np.floor(luma(target) + 0.5)
    # a gray input follows the reference's luma: similar mean and spread
    assert abs(out[..., 0].mean() - ref_y.mean()) < 8 and abs(out[..., 0].std() - ref_y.std()) < 8
    assert np.all(out[..., 0] == out[..., 1])
    # a colour input follows each channel of the reference
    col = histogram_matching(colourful(seed=9), "image", reference_id=ref_id)
    for c in range(3):
        assert abs(col[..., c].mean() - target[..., c].mean()) < 8


def test_matching_without_the_reference_on_the_server():
    with pytest.raises(OperationError):
        histogram_matching(dark_gray(), "image", reference_id="img_gone")


def test_matching_needs_a_reference_id():
    with pytest.raises(ValidationError):
        ops([{"type": "histogram_matching", "params": {"target": "image"}}])


# ---------- API and camera ----------

def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_process_with_both_histogram_steps():
    up = client.post("/upload", files={"file": ("a.png", _png(dark_gray()), "image/png")}).json()
    ref = client.post("/upload", files={"file": ("r.png", _png(colourful()), "image/png")}).json()
    steps = [{"type": "histogram_equalization", "apply_to": "y"},
             {"type": "histogram_matching", "params": {"target": "image", "reference_id": ref["image_id"]}}]
    r = client.post("/process", json={"image_id": up["image_id"], "operations": steps})
    assert r.status_code == 200
    gone = client.post("/process", json={"image_id": up["image_id"], "operations": [
        {"type": "histogram_matching", "params": {"target": "image", "reference_id": "img_missing"}}]})
    assert gone.status_code == 422 and "reference image" in gone.json()["detail"]


def test_camera_frame_with_equalization():
    frame = io.BytesIO()
    Image.fromarray(colourful().astype(np.uint8)).save(frame, format="JPEG")
    import json
    r = client.post("/process-frame", files={"file": ("f.jpg", frame.getvalue(), "image/jpeg")},
                    data={"operations": json.dumps([{"type": "histogram_equalization", "apply_to": "v"},
                                                     {"type": "histogram_matching", "params": {"mean": 100, "std": 30}}]),
                          "fast": "true"})
    assert r.status_code == 200


def test_ask_ai_may_suggest_equalization_but_not_matching():
    from app.assistant.catalog import PARAM_MODELS, validate_suggestion
    assert "histogram_equalization" in PARAM_MODELS and "histogram_matching" not in PARAM_MODELS
    assert validate_suggestion("histogram_equalization", {}) == {"type": "histogram_equalization", "params": {}}
