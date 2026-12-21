"""Tests for the optional IPOL-inspired Gaussian/DoG teaching preview."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.imaging.ops.sift_preview import gaussian_scale_stack, scale_space_sheet
from app.main import app

client = TestClient(app)


def _rgb():
    yy, xx = np.mgrid[:90, :120].astype(np.float64)
    gray = 80 + 100 * np.exp(-((xx - 45) ** 2 + (yy - 42) ** 2) / (2 * 9**2))
    gray += 55 * np.exp(-((xx - 88) ** 2 + (yy - 55) ** 2) / (2 * 5**2))
    return np.repeat(np.clip(gray, 0, 255)[..., None], 3, axis=2)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_scale_stack_uses_geometric_sigmas_and_adjacent_differences():
    gray = np.random.default_rng(4).random((40, 50), dtype=np.float32)
    sigmas, gaussians, dogs = gaussian_scale_stack(gray, sigma=1.6, layers=3)
    assert len(gaussians) == 4 and len(dogs) == 3
    assert sigmas == pytest.approx([1.6 * 2 ** (i / 3) for i in range(4)])
    for i, dog in enumerate(dogs):
        np.testing.assert_array_equal(dog, gaussians[i + 1] - gaussians[i])


def test_flat_image_has_zero_dog_and_sheet_is_a_labelled_rgb_image():
    rgb = np.full((50, 70, 3), 120.0)
    _, gaussians, dogs = gaussian_scale_stack(rgb[..., 0], sigma=1.6, layers=2)
    assert all(np.all(g == pytest.approx(120.0)) for g in gaussians)
    assert all(np.max(np.abs(d)) < 3e-5 for d in dogs)  # float32 Gaussian rounding
    sheet = scale_space_sheet(rgb, sigma=1.6, layers=2)
    assert sheet.dtype == np.uint8 and sheet.ndim == 3 and sheet.shape[2] == 3
    assert sheet.shape[1] == 3 * 200 + 2 * 12


def test_scale_space_endpoint_returns_png_and_honours_preprocessing():
    image_id = client.post(
        "/upload", files={"file": ("blobs.png", _png(_rgb()), "image/png")},
    ).json()["image_id"]
    body = {"image_id": image_id, "operations": [], "sigma": 1.4, "layers": 3}
    plain = client.post("/sift/scale-space", json=body)
    assert plain.status_code == 200, plain.text
    assert plain.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(plain.content)) as image:
        assert image.format == "PNG" and image.width == 4 * 200 + 2 * 12

    body["operations"] = [{"type": "brightness", "params": {"beta": 35}}]
    brighter = client.post("/sift/scale-space", json=body)
    assert brighter.status_code == 200, brighter.text
    assert brighter.content != plain.content


def test_scale_space_endpoint_validates_limits_and_operations():
    image_id = client.post(
        "/upload", files={"file": ("blobs.png", _png(_rgb()), "image/png")},
    ).json()["image_id"]
    for extra in ({"sigma": 0.49}, {"sigma": 5.01}, {"layers": 0}, {"layers": 9}):
        response = client.post("/sift/scale-space", json={"image_id": image_id, **extra})
        assert response.status_code == 422
    response = client.post("/sift/scale-space", json={
        "image_id": image_id,
        "operations": [{"type": "keypoint_detection", "params": {"method": "unknown"}}],
    })
    assert response.status_code == 422


def test_scale_space_endpoint_reports_a_missing_image():
    response = client.post("/sift/scale-space", json={"image_id": "missing"})
    assert response.status_code == 404
