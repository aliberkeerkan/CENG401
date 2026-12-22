"""Lane detection (Bayindir 2025, Sec. 2.6.1): the five steps and the API."""

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.imaging.ops.detection import (
    fit_lane, lane_color_mask, lane_detection, lane_roi_polygon, split_lanes,
)
from app.main import app

client = TestClient(app)
H, W = 360, 640


def road() -> np.ndarray:
    """Asphalt with a yellow left line and a white right line meeting at a vanishing point."""
    img = np.full((H, W, 3), (70, 70, 75), np.uint8)
    img[:200] = (150, 190, 235)
    cv2.line(img, (120, H - 1), (320, 210), (235, 200, 30), 8)
    cv2.line(img, (540, H - 1), (320, 210), (245, 245, 245), 8)
    return img


def red_pixels(out: np.ndarray) -> np.ndarray:
    return (out[..., 0] > 200) & (out[..., 1] < 90) & (out[..., 2] < 90)


# ---------- step 1: HSV threshold ----------

def test_color_mask_picks_yellow_and_white_only():
    px = np.array([[[235, 200, 30], [245, 245, 245], [70, 70, 75], [150, 190, 235], [20, 160, 40]]], dtype=np.float64)
    assert lane_color_mask(px).tolist() == [[True, True, False, False, False]]
    assert lane_color_mask(px, white=False).tolist() == [[True, False, False, False, False]]
    assert lane_color_mask(px, yellow=False).tolist() == [[False, True, False, False, False]]


def test_threshold_view_keeps_gray_level_of_lane_pixels():
    img = road().astype(np.float64)
    out = lane_detection(img, show="threshold")
    assert out.shape == img.shape
    assert out[300, 10, 0] == 0  # asphalt
    assert out[100, 10, 0] == 0  # sky
    assert out.max() > 150  # the white line keeps its luma
    assert np.all(out[..., 0] == out[..., 1])  # a gray image


# ---------- step 3: ROI ----------

def test_roi_polygon_is_a_centred_trapezoid():
    poly = lane_roi_polygon(101, 201, top=0.5, top_width=0.2, bottom_width=1.0, center=0.5)
    assert poly[0][1] == poly[3][1] == 100  # bottom row
    assert poly[1][1] == poly[2][1] == 50  # top = 0.5 H
    assert poly[0][0] == pytest.approx(0, abs=1) and poly[3][0] == pytest.approx(200, abs=1)  # full width, up to half a pixel
    assert (poly[1][0] + poly[2][0]) / 2 == pytest.approx(100)
    assert poly[2][0] - poly[1][0] == pytest.approx(0.2 * 201)


def test_roi_view_drops_edges_outside_the_trapezoid():
    img = road().astype(np.float64)
    edges = lane_detection(img, show="edges")
    roi = lane_detection(img, show="roi", roi_top=0.75)  # cuts the lines off above row 270
    white = lambda a: (a[..., 0] == a[..., 1]) & (a[..., 0] > 200)  # noqa: E731  (green outline excluded)
    assert white(roi).sum() < white(edges).sum()
    assert white(roi)[:250].sum() == 0


# ---------- step 5: slope filter and regression ----------

def test_split_lanes_by_slope_sign_and_filter():
    segs = np.array([
        [0, 100, 50, 50],     # m = -1  left
        [100, 50, 150, 100],  # m = +1  right
        [0, 0, 100, 5],       # m = 0.05  too flat
        [10, 0, 10, 80],      # vertical: too steep
        [0, 0, 10, 100],      # m = 10  too steep for max_slope 3
    ], dtype=np.float64)
    left, right = split_lanes(segs, 0.4, 3.0)
    assert left.tolist() == [[0, 100, 50, 50]]
    assert right.tolist() == [[100, 50, 150, 100]]


def test_fit_lane_is_least_squares_through_end_points():
    # three segments on x = 0.5 y + 10
    segs = np.array([[10, 0, 60, 100], [35, 50, 85, 150], [60, 100, 110, 200]], dtype=np.float64)
    a, b = fit_lane(segs)
    assert a == pytest.approx(0.5) and b == pytest.approx(10)
    assert fit_lane(np.array([[0, 5, 10, 5]])) is None  # one row only: no line


def test_lanes_are_drawn_on_the_original_between_roi_top_and_bottom():
    img = road().astype(np.float64)
    out = lane_detection(img, roi_top=0.6)
    red = red_pixels(out)
    assert red[H - 1].sum() > 0 and red[int(0.6 * H) + 5].sum() > 0
    assert red[:int(0.6 * (H - 1)) - 6].sum() == 0  # nothing above the ROI (the stroke is a few px thick)
    # one line left of the middle, one right of it, on the painted lines
    cols = np.where(red[H - 1])[0]
    assert cols.min() < W / 2 < cols.max()
    assert abs(cols.min() - 120) < 12 and abs(cols.max() - 540) < 12
    # the rest is the untouched colour image, except the anti-aliased rim of the strokes
    assert (out != img).any(axis=-1).mean() < 0.02


def test_no_lane_markings_gives_the_image_back():
    img = np.full((60, 80, 3), 70.0)
    assert np.array_equal(lane_detection(img), img)
    for show in ("threshold", "edges", "roi", "hough"):
        assert lane_detection(img, show=show).shape == img.shape


def test_every_view_returns_rgb_float_in_range():
    img = road().astype(np.float64)
    for show in ("image", "threshold", "edges", "roi", "hough"):
        out = lane_detection(img, show=show)
        assert out.shape == img.shape and out.dtype == np.float64
        assert out.min() >= 0 and out.max() <= 255


# ---------- API ----------

def png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_lane_detection_through_api_and_camera_frame():
    r = client.post("/upload", files={"file": ("road.png", png(road()), "image/png")})
    image_id = r.json()["image_id"]
    for show in ("image", "threshold", "edges", "roi", "hough"):
        op = {"type": "lane_detection", "params": {"show": show}}
        r = client.post("/process", json={"image_id": image_id, "operations": [op]})
        assert r.status_code == 200, show
        assert np.asarray(Image.open(io.BytesIO(r.content))).shape == (H, W, 3)
    r = client.post("/process", json={"image_id": image_id, "operations": [{"type": "lane_detection", "params": {}}]})
    assert r.status_code == 200
    # the Camera tab sends the same list with a frame
    r = client.post("/process-frame", files={"file": ("f.png", png(road()), "image/png")},
                    data={"operations": '[{"type": "lane_detection", "params": {}}]', "fast": "true"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_lane_detection_parameters_are_validated():
    image_id = client.post("/upload", files={"file": ("road.png", png(road()), "image/png")}).json()["image_id"]
    bad = [
        {"yellow": False, "white": False},
        {"yellow_h_min": 80, "yellow_h_max": 40},
        {"canny_low": 200, "canny_high": 100},
        {"min_slope": 3, "max_slope": 1},
        {"show": "lines"},
        {"roi_top": 1.0},
        {"roi_bottom_width": 0},
        {"votes": 0},
        {"yellow_s_min": 1.5},
    ]
    for params in bad:
        op = {"type": "lane_detection", "params": params}
        r = client.post("/process", json={"image_id": image_id, "operations": [op]})
        assert r.status_code == 422, params
    # a channel-only target makes no sense for a detector
    op = {"type": "lane_detection", "apply_to": "y", "params": {}}
    assert client.post("/process", json={"image_id": image_id, "operations": [op]}).status_code == 422


# ---------- real road photos (Udacity "Finding Lane Lines", MIT) ----------

SAMPLES = Path(__file__).resolve().parents[2] / "frontend" / "public" / "samples"


@pytest.mark.parametrize("name", ["lane-yellow-left.jpg", "lane-white-right.jpg"])
def test_default_settings_find_both_lanes_on_the_road_samples(name):
    from app.imaging import io as imgio
    rgb = imgio.decode((SAMPLES / name).read_bytes())[0].astype(np.float64)
    h, w = rgb.shape[:2]
    red = red_pixels(lane_detection(rgb))
    cols = np.where(red[h - 1])[0]
    assert len(cols) and cols.min() < 0.4 * w and cols.max() > 0.6 * w  # a line on each side at the bottom
    assert red[: int(0.55 * h)].sum() == 0  # nothing above the horizon


def test_health_lists_lane_detection():
    ops = client.get("/health").json()["operations"]
    assert "lane_detection" in ops
