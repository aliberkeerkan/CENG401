"""Low-pass, high-pass, notch, spectrum (G&W 4.6 to 4.10) and periodic noise (5.2, 5.4)."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.imaging.ops import frequency, noise
from app.imaging.ops import run_pipeline
from app.main import app
from app.schemas import ProcessRequest

client = TestClient(app)
KINDS = ("ideal", "gaussian", "butterworth")


def smooth(h=96, w=128):
    """A smooth, mid-range colour gradient (no clipping when noise is added)."""
    yy, xx = np.mgrid[:h, :w]
    r = 90 + 60 * xx / w
    g = 110 + 40 * np.sin(2 * np.pi * yy / h)
    b = 130 + 30 * yy / h
    return np.stack([r, g, b], axis=-1).round()


def ops(lst):
    return ProcessRequest(image_id="x", operations=lst).operations


def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _decode(content):
    return np.asarray(Image.open(io.BytesIO(content)).convert("RGB"), dtype=np.float64)


# ---------- low-pass and high-pass ----------

def test_lowpass_keeps_constant_image_constant():
    x = np.full((64, 64, 3), 120.0)
    for kind in KINDS:
        out = frequency.lowpass(x, d0=0.2, kind=kind, n=2)
        # mirror padding: no dark frame, the whole image stays constant
        assert np.abs(out - 120).max() <= 1, kind


def test_lowpass_removes_high_frequency_checkerboard():
    y, x = np.mgrid[:64, :64]
    checker = np.where((x + y) % 2 == 0, 200.0, 60.0)
    img = np.repeat(checker[..., None], 3, axis=2)
    out = frequency.lowpass(img, d0=0.1, kind="butterworth", n=2)
    interior = out[16:-16, 16:-16, 0]
    assert interior.std() < 3
    assert abs(interior.mean() - 130) < 3


def test_highpass_of_constant_image_is_mid_gray():
    # H_HP(0) = 0 so the DC is removed and the result sits at 128 everywhere
    # (mirror padding: the border responds no differently from the inside)
    x = np.full((64, 64, 3), 100.0)
    for kind in KINDS:
        out = frequency.highpass(x, d0=0.2, kind=kind, n=2)
        assert np.abs(out - 128).max() <= 1, kind


def test_lowpass_and_highpass_run_for_every_kind():
    rgb = smooth(48, 64)
    for fn in (frequency.lowpass, frequency.highpass):
        for kind in KINDS:
            out = fn(rgb, d0=0.3, kind=kind, n=3)
            assert out.shape == rgb.shape and out.min() >= 0 and out.max() <= 255


def test_views_have_same_shape_and_range():
    rgb = smooth(40, 56)
    for fn in (frequency.lowpass, frequency.highpass):
        for show in ("image", "spectrum", "transfer"):
            out = fn(rgb, d0=0.25, kind="gaussian", show=show)
            assert out.shape == rgb.shape, show
            assert out.min() >= 0 and out.max() <= 255, show
    for mode in ("reject", "pass"):
        for show in ("image", "spectrum", "transfer"):
            out = frequency.notch(rgb, freq_x=8, freq_y=3, radius=3, mode=mode, show=show)
            assert out.shape == rgb.shape, (mode, show)
            assert out.min() >= 0 and out.max() <= 255, (mode, show)


def test_lowpass_transfer_is_white_at_centre_and_dark_at_corners():
    t = frequency.lowpass(smooth(64, 64), d0=0.2, kind="butterworth", n=2, show="transfer")
    assert t[32, 32, 0] == 255
    assert t[0, 0, 0] < 5 and t[-1, -1, 0] < 5 and t[0, -1, 0] < 5 and t[-1, 0, 0] < 5
    assert np.all(t[..., 0] == t[..., 1]) and np.all(t[..., 1] == t[..., 2])


def test_highpass_transfer_is_the_complement():
    rgb = smooth(64, 64)
    low = frequency.lowpass(rgb, d0=0.2, kind="gaussian", show="transfer")
    high = frequency.highpass(rgb, d0=0.2, kind="gaussian", show="transfer")
    assert np.abs(low[..., 0] + high[..., 0] - 255).max() <= 1


# ---------- notch and periodic noise ----------

@pytest.mark.parametrize("fx, fy", [(20, 0), (12, -7)])
def test_notch_removes_periodic_noise(fx, fy):
    clean = smooth(96, 128)
    noisy = noise.periodic(clean, amplitude=40, freq_x=fx, freq_y=fy)
    assert np.abs(noisy - clean).mean() > 15  # the interference is really there
    out = frequency.notch(noisy, freq_x=fx, freq_y=fy, radius=4, kind="butterworth", n=2)
    assert np.abs(out - clean).mean() < 2


def test_notch_pass_shows_the_interference():
    clean = smooth(96, 128)
    noisy = noise.periodic(clean, amplitude=40, freq_x=20, freq_y=0)
    out = frequency.notch(noisy, freq_x=20, freq_y=0, radius=4, mode="pass")
    assert out.std() > 10  # the interference alone, offset around mid-gray
    assert abs(out.mean() - 128) < 3


def test_notch_transfer_is_dark_at_the_notch_pair():
    h, w = 64, 80
    t = frequency.notch(smooth(h, w), freq_x=10, freq_y=5, radius=3, show="transfer")
    assert t[h // 2 + 5, w // 2 + 10, 0] == 0
    assert t[h // 2 - 5, w // 2 - 10, 0] == 0  # the mirror
    assert t[h // 2, w // 2, 0] >= 245  # DC lies 11 samples from the notch: H(0) ~ 0.99


# ---------- spectrum ----------

def test_spectrum_magnitude_peaks_at_centre_for_positive_image():
    rgb = np.random.default_rng(4).integers(40, 220, (40, 48, 3)).astype(np.float64)
    out = frequency.spectrum(rgb, view="magnitude")
    gray = out[..., 0]
    assert gray.argmax() == np.ravel_multi_index((20, 24), gray.shape)
    assert np.all(out[..., 0] == out[..., 1]) and np.all(out[..., 1] == out[..., 2])


def test_spectrum_phase_view_runs():
    out = frequency.spectrum(smooth(32, 40), view="phase")
    assert out.shape == (32, 40, 3) and out.min() >= 0 and out.max() <= 255


# ---------- the API ----------

def _upload(rgb):
    return client.post("/upload", files={"file": ("t.png", _png(rgb), "image/png")}).json()["image_id"]


@pytest.mark.parametrize("op", [
    {"type": "lowpass", "params": {"d0": 0.2}},
    {"type": "highpass", "params": {"d0": 0.2, "kind": "gaussian"}},
    {"type": "lowpass", "params": {"d0": 0.2, "show": "spectrum"}},
    {"type": "highpass", "params": {"d0": 0.2, "show": "transfer"}},
    {"type": "notch", "params": {"freq_x": 20, "freq_y": 0, "radius": 4}},
    {"type": "notch", "params": {"freq_x": 12, "freq_y": -7, "mode": "pass", "show": "spectrum"}},
    {"type": "notch", "params": {"freq_x": 5, "freq_y": 3, "kind": "ideal", "show": "transfer"}},
    {"type": "spectrum", "params": {"view": "magnitude"}},
    {"type": "spectrum", "params": {"view": "phase"}},
    {"type": "periodic_noise", "params": {"amplitude": 30, "freq_x": 20, "freq_y": 0}},
    {"type": "periodic_noise", "params": {"amplitude": 25, "freq_x": 0, "freq_y": 9, "phase": 1.0}},
])
def test_process_endpoint_runs_each_new_op(op):
    image_id = _upload(smooth(64, 80))
    r = client.post("/process", json={"image_id": image_id, "operations": [op]})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert _decode(r.content).shape == (64, 80, 3)


def test_periodic_noise_then_notch_through_the_api_recovers_the_image():
    clean = smooth(64, 80)
    image_id = _upload(clean)
    steps = [
        {"type": "periodic_noise", "params": {"amplitude": 40, "freq_x": 20, "freq_y": 0}},
        {"type": "notch", "params": {"freq_x": 20, "freq_y": 0, "radius": 4}},
    ]
    r = client.post("/process", json={"image_id": image_id, "operations": steps})
    assert r.status_code == 200
    assert np.abs(_decode(r.content) - clean).mean() < 2


@pytest.mark.parametrize("op", [
    {"type": "notch", "params": {"freq_x": 0, "freq_y": 0}},
    {"type": "periodic_noise", "params": {"amplitude": 30, "freq_x": 0, "freq_y": 0}},
    {"type": "lowpass", "params": {"d0": 0}},
    {"type": "highpass", "params": {"d0": 0.2, "show": "spectrum"}, "apply_to": "y"},
])
def test_invalid_frequency_ops_are_refused_with_422(op):
    image_id = _upload(smooth(32, 32))
    r = client.post("/process", json={"image_id": image_id, "operations": [op]})
    assert r.status_code == 422, op


def test_schema_refuses_bad_frequency_params():
    with pytest.raises(ValidationError):
        ops([{"type": "notch", "params": {"freq_x": 0, "freq_y": 0}}])
    with pytest.raises(ValidationError):
        ops([{"type": "periodic_noise", "params": {"freq_x": 0, "freq_y": 0}}])
    with pytest.raises(ValidationError):
        ops([{"type": "lowpass", "params": {"d0": 0}}])
    with pytest.raises(ValidationError):
        ops([{"type": "lowpass", "params": {"d0": 0.2, "show": "transfer"}, "apply_to": "v"}])
    assert ops([{"type": "lowpass", "params": {"d0": 0.2}, "apply_to": "y"}])[0].apply_to == "y"


def test_channel_pipeline_for_new_ops_on_luma():
    rgb = smooth(32, 40)
    for step in ({"type": "lowpass", "params": {"d0": 0.3}, "apply_to": "y"},
                 {"type": "periodic_noise", "params": {"amplitude": 20, "freq_x": 5, "freq_y": 0}, "apply_to": "v"}):
        out, _ = run_pipeline(rgb, None, ops([step]), fast=False)
        assert out.shape == rgb.shape and out.min() >= 0 and out.max() <= 255


# ---------- high-boost and high-frequency emphasis (G&W 4.9) ----------

def smooth_with_edge(h=96, w=128):
    """A smooth gradient with a vertical step, so the high-pass has something to add back."""
    img = smooth(h, w)
    img[:, w // 2:] += 40
    return img


def test_high_boost_keeps_constant_image_constant_for_any_k():
    x = np.full((64, 64, 3), 120.0)
    for k in (0, 0.5, 1, 1.5, 4):
        out = frequency.high_boost(x, d0=0.1, k=k, kind="gaussian")
        assert np.abs(out - 120).max() <= 1, k


def test_high_freq_emphasis_scales_a_constant_by_k1():
    x = np.full((64, 64, 3), 120.0)
    out = frequency.high_freq_emphasis(x, d0=0.1, k1=0.5, k2=0.75, kind="gaussian")
    assert np.abs(out - 60).max() <= 1


def test_high_boost_with_k_zero_is_the_input():
    rgb = smooth_with_edge(64, 80)
    out = frequency.high_boost(rgb, d0=0.1, k=0, kind="butterworth")
    assert np.abs(out - rgb).max() <= 1


def test_high_boost_raises_contrast_and_grows_with_k():
    rgb = smooth_with_edge(96, 128)
    std_in = rgb.std()
    std_half = frequency.high_boost(rgb, d0=0.1, k=0.5).std()
    std_big = frequency.high_boost(rgb, d0=0.1, k=1.5).std()
    assert std_big > std_in
    assert std_big > std_half


def test_high_freq_emphasis_with_k1_one_equals_high_boost():
    rgb = smooth_with_edge(64, 80)
    for k in (0.5, 1.5, 3):
        hfe = frequency.high_freq_emphasis(rgb, d0=0.1, k1=1, k2=k, kind="butterworth")
        hb = frequency.high_boost(rgb, d0=0.1, k=k, kind="butterworth")
        assert np.abs(hfe - hb).max() <= 1, k


@pytest.mark.parametrize("show", ["image", "spectrum", "transfer"])
def test_high_boost_and_hfe_views_have_shape_and_range(show):
    rgb = smooth_with_edge(48, 56)
    for out in (
        frequency.high_boost(rgb, d0=0.1, k=2, kind="ideal", show=show),
        frequency.high_freq_emphasis(rgb, d0=0.1, kind="butterworth", show=show),
    ):
        assert out.shape == rgb.shape, show
        assert out.min() >= 0 and out.max() <= 255, show
        if show != "image":
            assert np.all(out[..., 0] == out[..., 1]) and np.all(out[..., 1] == out[..., 2]), show


def test_high_boost_transfer_centre_is_darker_than_corners():
    t = frequency.high_boost(smooth(64, 64), d0=0.2, k=2, kind="gaussian", show="transfer")
    # H(centre) = 1 (the high-pass is 0 at DC) while the corners reach 1 + k = 3
    assert t[32, 32, 0] < t[0, 0, 0] and t[32, 32, 0] < t[-1, -1, 0]
    assert t[0, 0, 0] == 255


def test_high_boost_api_runs_and_rejects_bad_params():
    image_id = _upload(smooth_with_edge(64, 80))
    op = {"type": "high_boost", "params": {"d0": 0.1, "k": 2.0, "kind": "butterworth"}}
    r = client.post("/process", json={"image_id": image_id, "operations": [op]})
    assert r.status_code == 200, r.text
    assert _decode(r.content).shape == (64, 80, 3)
    bad_k = {"type": "high_boost", "params": {"d0": 0.1, "k": -1}}
    assert client.post("/process", json={"image_id": image_id, "operations": [bad_k]}).status_code == 422
    bad_view = {"type": "high_boost", "params": {"d0": 0.1, "show": "spectrum"}, "apply_to": "y"}
    assert client.post("/process", json={"image_id": image_id, "operations": [bad_view]}).status_code == 422


def test_high_freq_emphasis_api_runs_and_rejects_bad_params():
    image_id = _upload(smooth_with_edge(64, 80))
    op = {"type": "high_freq_emphasis", "params": {"d0": 0.1, "k1": 0.5, "k2": 0.75, "show": "transfer"}}
    r = client.post("/process", json={"image_id": image_id, "operations": [op]})
    assert r.status_code == 200, r.text
    assert _decode(r.content).shape == (64, 80, 3)
    bad_k1 = {"type": "high_freq_emphasis", "params": {"d0": 0.1, "k1": 2.5}}
    assert client.post("/process", json={"image_id": image_id, "operations": [bad_k1]}).status_code == 422
    bad_view = {"type": "high_freq_emphasis", "params": {"d0": 0.1, "show": "spectrum"}, "apply_to": "y"}
    assert client.post("/process", json={"image_id": image_id, "operations": [bad_view]}).status_code == 422
