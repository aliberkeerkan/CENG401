"""Colour spaces (HSV, YCbCr), the Color spaces tool and "Apply to Y / V"."""

import colorsys
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.imaging.ops import run_pipeline
from app.imaging.ops.color import (
    apply_on_channel, color_space, hsv_to_rgb, log_spectrum, rgb_to_hsv, rgb_to_ycbcr, ycbcr_to_rgb,
)
from app.main import app
from app.schemas import FrameOperations, ProcessRequest

client = TestClient(app)


def ops(lst):
    return ProcessRequest(image_id="x", operations=lst).operations


def colourful(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = np.stack([200 * xx / w + 30, 180 * yy / h + 40, 120 + 60 * np.sin(xx / 7.0)], axis=-1)
    return np.clip(np.floor(base + rng.integers(-10, 11, (h, w, 3)) + 0.5), 0, 255)


# ---------- conversions ----------

def test_ycbcr_matches_bt601_and_round_trips():
    rgb = colourful()
    ycc = rgb_to_ycbcr(rgb)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    assert np.allclose(ycc[..., 0], 0.299 * r + 0.587 * g + 0.114 * b)
    assert np.allclose(ycc[..., 1], 128 - 0.168736 * r - 0.331264 * g + 0.5 * b)
    assert np.allclose(ycc[..., 2], 128 + 0.5 * r - 0.418688 * g - 0.081312 * b)
    assert np.abs(ycbcr_to_rgb(ycc) - rgb).max() < 1e-3


def test_gray_has_neutral_chroma():
    gray = np.full((4, 4, 3), 90.0)
    ycc = rgb_to_ycbcr(gray)
    assert np.allclose(ycc[..., 0], 90) and np.allclose(ycc[..., 1:], 128, atol=1e-6)


def test_hsv_matches_colorsys_and_round_trips():
    rgb = colourful()
    hsv = rgb_to_hsv(rgb)
    for (i, j) in [(0, 0), (10, 20), (47, 63), (30, 5)]:
        h, s, v = colorsys.rgb_to_hsv(*(rgb[i, j] / 255))
        assert hsv[i, j, 0] == pytest.approx(h * 360, abs=1e-6)
        assert hsv[i, j, 1] == pytest.approx(s, abs=1e-9)
        assert hsv[i, j, 2] == pytest.approx(v * 255, abs=1e-9)
    assert np.abs(hsv_to_rgb(hsv) - rgb).max() < 1e-6


def test_hsv_of_pure_colours():
    px = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0], [128, 128, 128]]], dtype=float)
    hsv = rgb_to_hsv(px)[0]
    assert np.allclose(hsv[:3, 0], [0, 120, 240])
    assert np.allclose(hsv[:3, 1], 1) and np.allclose(hsv[:3, 2], 255)
    assert hsv[3].tolist() == [0, 0, 0] and hsv[4, 1] == 0


# ---------- the Color spaces tool ----------

def test_channel_views_are_gray_and_match_the_formulas():
    rgb = colourful()
    y = color_space(rgb, "ycbcr", "y", "channel")
    assert np.all(y[..., 0] == y[..., 1]) and np.all(y[..., 1] == y[..., 2])
    assert np.array_equal(y[..., 0], np.floor(rgb_to_ycbcr(rgb)[..., 0] + 0.5))
    v = color_space(rgb, "hsv", "v", "channel")
    assert np.array_equal(v[..., 0], rgb.max(axis=-1))
    s = color_space(rgb, "hsv", "s", "channel")
    assert s.min() >= 0 and s.max() <= 255


def test_false_colour_hue_is_fully_saturated():
    rgb = colourful()
    out = color_space(rgb, "hsv", "h", "false_color")
    hsv = rgb_to_hsv(out)
    assert np.all(hsv[..., 2] >= 254)  # V = 255 up to rounding
    assert np.median(hsv[..., 1]) > 0.98


def test_false_colour_cb_keeps_only_cb():
    out = color_space(colourful(), "ycbcr", "cb", "false_color")
    ycc = rgb_to_ycbcr(out)
    assert np.abs(ycc[..., 0] - 128).max() < 3 and np.abs(ycc[..., 2] - 128).max() < 3


def test_spectrum_shows_a_stripe_peak_off_centre():
    h = w = 64
    xx = np.arange(w)[None, :, None]
    stripes = np.repeat(np.repeat(128 + 60 * np.sin(2 * np.pi * 8 * xx / w), h, axis=0), 3, axis=-1)
    out = color_space(stripes, "ycbcr", "y", "spectrum")[..., 0]
    assert out.max() == 255
    # besides the centre (the mean), the brightest points are 8 bins left and right of it
    centre = (h // 2, w // 2)
    masked = out.copy()
    masked[centre] = 0
    peaks = set(zip(*np.where(masked == masked.max())))
    assert peaks <= {(32, 24), (32, 40)} and peaks


def test_log_spectrum_is_scaled_to_255():
    s = log_spectrum(np.random.default_rng(1).uniform(0, 255, (32, 32)))
    assert s.max() == pytest.approx(255) and s.min() >= 0


def test_chroma_spectrum_holds_less_detail_than_luma():
    """The reason JPEG can halve Cb and Cr: their energy sits at low frequencies."""
    rng = np.random.default_rng(2)
    detail = rng.uniform(-40, 40, (64, 64))[..., None]  # gray texture: luma only
    rgb = np.clip(colourful(64, 64) + detail, 0, 255)
    def high_share(ch):
        g = rgb_to_ycbcr(rgb)[..., ch]
        f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
        yy, xx = np.mgrid[:64, :64]
        far = np.hypot(yy - 32, xx - 32) > 8
        return f[far].sum() / f.sum()
    assert high_share(0) > 3 * high_share(1)


# ---------- Apply to Y / V ----------

def test_apply_to_y_keeps_chroma():
    rgb = colourful()
    out = apply_on_channel(rgb, "y", lambda img: np.clip(img + 30, 0, 255))
    before, after = rgb_to_ycbcr(rgb), rgb_to_ycbcr(out)
    inside = np.all((rgb + 30) <= 255, axis=-1)  # pixels that did not clip
    assert np.abs(after[..., 1:][inside] - before[..., 1:][inside]).max() <= 1.0
    assert np.allclose(after[..., 0][inside], before[..., 0][inside] + 30, atol=1.0)


def test_apply_to_v_keeps_hue_and_saturation():
    rgb = colourful()
    out = apply_on_channel(rgb, "v", lambda img: img * 0.6)
    before, after = rgb_to_hsv(rgb), rgb_to_hsv(out)
    sat = before[..., 1] > 0.2
    dh = np.abs((after[..., 0] - before[..., 0] + 180) % 360 - 180)
    assert np.percentile(dh[sat], 95) < 3
    assert np.abs(after[..., 1] - before[..., 1])[sat].max() < 0.05


def test_contrast_on_v_keeps_saturation_but_rgb_contrast_changes_it():
    """The teaching point: the same stretch on R, G and B keeps the hue (an
    affine map of all three channels does) but changes the saturation, since
    subtracting r_min shrinks min(R, G, B) more than the colour difference.
    On V only, both hue and saturation stay."""
    rgb = colourful()
    lo, hi = 60, 200
    on_rgb, _ = run_pipeline(rgb, None, ops([{"type": "contrast", "params": {"r_min": lo, "r_max": hi}}]))
    on_v, _ = run_pipeline(rgb, None, ops([{"type": "contrast", "params": {"r_min": lo, "r_max": hi}, "apply_to": "v"}]))
    hsv0 = rgb_to_hsv(rgb)
    keep = (hsv0[..., 1] > 0.1) & np.all((rgb > lo) & (rgb < hi), axis=-1)  # no clipping on RGB
    def sat_change(img):
        return np.median(np.abs(rgb_to_hsv(img)[..., 1] - hsv0[..., 1])[keep])
    def hue_shift(img):
        return np.median(np.abs((rgb_to_hsv(img)[..., 0] - hsv0[..., 0] + 180) % 360 - 180)[keep])
    assert sat_change(on_v) < 0.02 < 0.1 < sat_change(on_rgb)
    assert hue_shift(on_rgb) < 2 and hue_shift(on_v) < 2


def test_black_pixel_on_v_becomes_gray():
    out = apply_on_channel(np.zeros((2, 2, 3)), "v", lambda img: img + 50)
    assert np.all(out == 50)


def test_every_channel_tool_runs_on_y_and_v():
    from app.schemas import CHANNEL_OPS
    defaults = {
        "brightness": {"beta": 10}, "contrast": {"r_min": 20, "r_max": 200}, "gaussian_blur": {"sigma": 1},
        "sharpen": {"amount": 1}, "alpha_trimmed_mean": {"size": 3, "d": 2}, "adaptive_median": {"s_max": 5},
        "salt_pepper_noise": {"p_pepper": 0.05, "p_salt": 0.05}, "quantization_noise": {"bits": 3},
        "rayleigh_noise": {"a": 0, "b": 200}, "uniform_noise": {"a": -10, "b": 10},
        "exponential_noise": {"a": 0.1}, "gamma_noise": {"nu": 10}, "poisson_noise": {"kappa": 50},
        "band_reject": {"c0": 0.3, "width": 0.1}, "band_pass": {"c0": 0.3, "width": 0.2},
        "wiener": {"noise_std": 10}, "kalman": {"q": 4, "r": 80},
        "lowpass": {"d0": 0.2}, "highpass": {"d0": 0.2},
        "high_boost": {"d0": 0.1}, "high_freq_emphasis": {"d0": 0.1},
        "notch": {"freq_x": 5, "freq_y": 0}, "periodic_noise": {"amplitude": 20, "freq_x": 5, "freq_y": 0},
        "denoise_quantization": {"sigma": 1}, "denoise_poisson": {"sigma": 1},
        "denoise_gaussian": {"noise_std": 10, "size": 3}, "denoise_rayleigh": {"noise_std": 10, "size": 3},
        "denoise_exponential": {"noise_std": 10, "size": 3},
    }
    rgb = colourful(24, 32)
    for t in sorted(CHANNEL_OPS):
        params = defaults.get(t, {"size": 3})
        for target in ("y", "v"):
            for fast in (False, True):
                out, _ = run_pipeline(rgb, None, ops([{"type": t, "params": params, "apply_to": target}]), fast)
                assert out.shape == rgb.shape and out.min() >= 0 and out.max() <= 255, (t, target)


# ---------- validation and the API ----------

def test_apply_to_is_refused_on_geometry_and_detectors():
    for op in ({"type": "crop", "params": {"x": 0, "y": 0, "width": 2, "height": 2}, "apply_to": "y"},
               {"type": "grayscale", "apply_to": "v"},
               {"type": "edge_detection", "params": {}, "apply_to": "y"},
               {"type": "color_space", "params": {}, "apply_to": "y"}):
        with pytest.raises(ValidationError):
            ops([op])
    assert ops([{"type": "median", "params": {"size": 3}}])[0].apply_to == "rgb"


def test_color_space_rejects_a_channel_of_the_other_space():
    with pytest.raises(ValidationError):
        ops([{"type": "color_space", "params": {"space": "hsv", "channel": "y"}}])


def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_process_endpoint_with_apply_to_and_color_space():
    up = client.post("/upload", files={"file": ("c.png", _png(colourful()), "image/png")}).json()
    steps = [{"type": "median", "params": {"size": 3}, "apply_to": "y"},
             {"type": "color_space", "params": {"space": "hsv", "channel": "h", "view": "false_color"}}]
    r = client.post("/process", json={"image_id": up["image_id"], "operations": steps})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    bad = client.post("/process", json={"image_id": up["image_id"],
                                        "operations": [{"type": "resize", "params": {"width": 4, "height": 4}, "apply_to": "v"}]})
    assert bad.status_code == 422


def test_camera_frame_with_apply_to():
    frame = io.BytesIO()
    Image.fromarray(colourful().astype(np.uint8)).save(frame, format="JPEG")
    steps = [{"type": "gaussian_blur", "params": {"sigma": 1.5}, "apply_to": "v"},
             {"type": "color_space", "params": {"space": "ycbcr", "channel": "cr", "view": "spectrum"}}]
    FrameOperations.model_validate({"operations": steps})
    r = client.post("/process-frame", files={"file": ("f.jpg", frame.getvalue(), "image/jpeg")},
                    data={"operations": json.dumps(steps), "fast": "true"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
