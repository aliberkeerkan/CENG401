"""Keypoint detection: KAZE, AKAZE (OpenCV) and the project's own SURF."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.imaging.ops import features
from app.imaging.ops.geometry import OperationError
from app.main import app

client = TestClient(app)


def _blob(size=200, cx=100.3, cy=99.6, sigma=5.0, amp=150.0, base=50.0):
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    return base + amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))


BLOB_CENTRES = ((60, 60), (200, 70), (110, 170), (230, 190))


def _blobs_rgb():
    """A few bright and dark blobs of different sizes on mid-gray, as RGB."""
    yy, xx = np.mgrid[:260, :300].astype(np.float64)
    g = np.full(yy.shape, 120.0)
    # far enough from the border for SURF's largest filter at each blob's scale
    for (cx, cy), s, a in zip(BLOB_CENTRES, (4, 7, 9, 5), (120, -100, 110, -90)):
        g += a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    return np.repeat(np.clip(g, 0, 255)[..., None], 3, axis=2)


# ---------- SURF building blocks ----------

def test_surf_filter_sizes_follow_bay_et_al():
    assert [features.surf_filter_size(0, i) for i in range(4)] == [9, 15, 21, 27]
    assert [features.surf_filter_size(1, i) for i in range(4)] == [15, 27, 39, 51]
    assert [features.surf_filter_size(2, i) for i in range(4)] == [27, 51, 75, 99]


def test_integral_image_box_sums_match_direct_sums():
    g = np.random.default_rng(3).integers(0, 256, (9, 11)).astype(np.float64)
    s = features.integral_image(g)
    for y0, x0, y1, x1 in ((0, 0, 9, 11), (2, 3, 5, 7), (4, 4, 5, 5), (-3, -2, 4, 20)):
        expected = g[max(y0, 0):y1, max(x0, 0):x1].sum()
        assert features.box_sum(s, y0, x0, y1, x1) == pytest.approx(expected)


def _brute_det(g, cy, cx, size):
    """det(H_approx) at one pixel with explicit loops over the scaled boxes."""
    top, left = cy - size // 2, cx - size // 2
    r = size / 9.0

    def apply(pattern):
        total = 0.0
        for x0, y0, x1, y1, w in pattern:
            bx0, by0, bx1, by1 = (int(round(r * v)) for v in (x0, y0, x1, y1))
            acc = 0.0
            for y in range(top + by0, top + by1):
                for x in range(left + bx0, left + bx1):
                    acc += g[y, x]
            total += w * acc / ((bx1 - bx0) * (by1 - by0))
        return total

    dxx, dyy, dxy = apply(features._DXX), apply(features._DYY), apply(features._DXY)
    return dxx * dyy - (0.9 * dxy) ** 2


def test_surf_hessian_matches_direct_box_filters():
    g = np.random.default_rng(5).integers(0, 256, (40, 44)).astype(np.float64)
    s = features.integral_image(g)
    for size, step in ((9, 1), (15, 1), (15, 2), (27, 2)):
        det, valid = features.surf_hessian(s, size, step, g.shape)
        ys, xs = np.nonzero(valid)
        assert ys.size > 0
        for r, c in list(zip(ys, xs))[:: max(1, ys.size // 15)]:
            assert det[r, c] == pytest.approx(_brute_det(g, r * step, c * step, size), rel=1e-9, abs=1e-6)
        assert np.all(det[~valid] == 0)
        # where the window leaves the image there is no response
        half = size // 2
        assert not valid[0, 0] and valid[-(-half // step), -(-half // step)]


# ---------- SURF keypoints ----------

def test_surf_finds_a_blob_at_subpixel_position_and_scale_grows_with_it():
    sizes = []
    for sigma in (3, 5, 8):
        kps = features.surf_keypoints(_blob(size=300, cx=150.3, cy=149.6, sigma=sigma), 50, upright=True)
        best = max(kps, key=lambda k: k.response)
        assert abs(best.x - 150.3) < 0.5 and abs(best.y - 149.6) < 0.5
        assert best.angle == -1
        sizes.append(best.size)
    assert sizes[0] < sizes[1] < sizes[2]


@pytest.mark.parametrize("theta", [0, 45, 90, 160, 250, 300])
def test_surf_orientation_follows_the_local_gradient(theta):
    yy, xx = np.mgrid[:200, :200].astype(np.float64)
    t = np.deg2rad(theta)
    img = _blob(amp=60, base=100, cx=100, cy=100) + 1.5 * ((xx - 100) * np.cos(t) + (yy - 100) * np.sin(t))
    best = max(features.surf_keypoints(img, 20), key=lambda k: k.response)
    diff = (best.angle - theta + 180) % 360 - 180
    assert abs(diff) < 10


def test_surf_dark_blob_is_found_too_and_flat_image_has_none():
    assert features.surf_keypoints(_blob(amp=-120, base=200), 50)
    assert features.surf_keypoints(np.full((120, 120), 90.0), 0) == []
    # too small for even the first octave: nothing, no error
    assert features.surf_keypoints(np.zeros((12, 12)), 0) == []


# ---------- all three methods ----------

@pytest.mark.parametrize("method", ["kaze", "akaze", "surf"])
def test_every_method_finds_the_blobs_and_is_deterministic(method):
    rgb = _blobs_rgb()
    kps = features.detect_keypoints(rgb, method, threshold=0.0005, hessian_threshold=50)
    assert len(kps) >= 4
    for cx, cy in BLOB_CENTRES:
        assert min(np.hypot(k.x - cx, k.y - cy) for k in kps) < 3, (method, cx, cy)
    again = features.detect_keypoints(rgb, method, threshold=0.0005, hessian_threshold=50)
    assert kps == again
    assert all(0 <= k.angle < 360 for k in kps)
    upright = features.detect_keypoints(rgb, method, threshold=0.0005, hessian_threshold=50, upright=True)
    assert upright and all(k.angle == -1 for k in upright)


@pytest.mark.parametrize("method", ["kaze", "akaze", "surf"])
def test_max_keypoints_keeps_the_strongest(method):
    rgb = _blobs_rgb()
    every = features.detect_keypoints(rgb, method, threshold=0.0001, hessian_threshold=1, max_keypoints=5000)
    two = features.detect_keypoints(rgb, method, threshold=0.0001, hessian_threshold=1, max_keypoints=2)
    assert len(every) > 2 and len(two) == 2
    assert sorted(k.response for k in two) == sorted(k.response for k in every)[-2:]


@pytest.mark.parametrize("method", ["kaze", "akaze", "surf"])
def test_keypoint_detection_draws_on_the_dimmed_image(method):
    rgb = _blobs_rgb()
    for style in ("rich", "points"):
        out = features.keypoint_detection(rgb, method=method, style=style,
                                          threshold=0.0005, hessian_threshold=50)
        assert out.shape == rgb.shape and out.dtype == np.float64
        dimmed = np.floor(rgb * features.DIM + 0.5)
        assert (out != dimmed).any()          # something was drawn
        assert (out == dimmed).mean() > 0.5   # and the rest is the dimmed image
    flat = np.full((60, 80, 3), 100.0)
    assert np.all(features.keypoint_detection(flat, method=method) == 60)


def test_response_view_is_surf_only_and_shows_det():
    rgb = _blobs_rgb()
    out = features.keypoint_detection(rgb, method="surf", show="response", hessian_threshold=50)
    assert out.shape == rgb.shape and out.max() == 255
    for method in ("kaze", "akaze"):
        with pytest.raises(OperationError):
            features.keypoint_detection(rgb, method=method, show="response")
    with pytest.raises(OperationError):
        features.keypoint_detection(rgb, method="sift")


# ---------- through the API ----------

def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _decode(resp):
    return np.asarray(Image.open(io.BytesIO(resp.content)))


def test_keypoint_detection_through_api():
    arr = _blobs_rgb().astype(np.uint8)
    image_id = client.post("/upload", files={"file": ("b.png", _png(arr), "image/png")}).json()["image_id"]
    for params in (
        {},
        {"method": "kaze", "threshold": 0.0005, "diffusivity": "charbonnier"},
        {"method": "akaze", "upright": True, "style": "points"},
        {"method": "surf", "show": "response", "hessian_threshold": 50, "surf_layers": 3},
    ):
        body = {"image_id": image_id, "operations": [{"type": "keypoint_detection", "params": params}]}
        r = client.post("/process", json=body)
        assert r.status_code == 200, (params, r.text)
        assert _decode(r).shape == arr.shape
        exported = client.post("/export", json={**body, "format": "png"})
        assert np.array_equal(_decode(r), _decode(exported))

    bad = [
        {"method": "sift"},
        {"method": "kaze", "show": "response"},
        {"threshold": 0},
        {"threshold": 0.2},
        {"octaves": 0},
        {"octaves": 7},
        {"octave_layers": 9},
        {"surf_layers": 0},
        {"hessian_threshold": -1},
        {"max_keypoints": 0},
        {"diffusivity": "linear"},
        {"style": "arrows"},
    ]
    for params in bad:
        op = {"type": "keypoint_detection", "params": params}
        r = client.post("/process", json={"image_id": image_id, "operations": [op]})
        assert r.status_code == 422, params


def test_keypoint_detection_on_camera_frames():
    import json
    arr = _blobs_rgb().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    for method in ("kaze", "akaze", "surf"):
        ops = json.dumps([{"type": "keypoint_detection", "params": {"method": method}}])
        r = client.post("/process-frame", files={"file": ("f.jpg", buf.getvalue(), "image/jpeg")},
                        data={"operations": ops, "fast": "true"})
        assert r.status_code == 200, (method, r.text)
        assert _decode(r).shape == arr.shape
