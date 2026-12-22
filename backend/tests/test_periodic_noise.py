"""Tests for noise.periodic (Gonzalez & Woods Sec. 5.2, sinusoidal noise).

Tests call the function directly, not through the API.
"""

import math

import numpy as np

from app.imaging.ops.noise import periodic

H, W = 64, 128  # rows, columns


def _gray(value: float = 128.0) -> np.ndarray:
    return np.full((H, W, 3), value, dtype=np.float64)


def _top_two_peaks(signal: np.ndarray) -> list[tuple[int, int]]:
    """Positions of the two largest |FFT| values after centring the spectrum."""
    mag = np.abs(np.fft.fftshift(np.fft.fft2(signal)))
    idx = np.argsort(mag.ravel())[::-1][:2]
    return sorted(tuple(int(c) for c in np.unravel_index(i, mag.shape)) for i in idx)


def test_shape_preserved():
    out = periodic(_gray(), 30, 20, 0)
    assert out.shape == (H, W, 3)


def test_zero_amplitude_returns_image_unchanged():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(H, W, 3)).astype(np.float64)
    out = periodic(img, 0, 20, 10, phase=0.7)
    assert np.array_equal(out, img)


def test_amplitude_30_on_gray_128_range():
    out = periodic(_gray(), 30, 20, 0)
    assert abs(out.min() - 98) <= 1
    assert abs(out.max() - 158) <= 1


def test_noise_identical_in_all_channels():
    out = periodic(_gray(), 30, 20, 10, phase=0.3)
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


def test_horizontal_frequency_rows_identical():
    # freq_y = 0: the pattern depends only on the column, so every row matches.
    out = periodic(_gray(), 30, 20, 0)
    assert np.array_equal(out, np.broadcast_to(out[0], out.shape))


def test_horizontal_frequency_peaks_at_plus_minus_20_columns():
    out = periodic(_gray(), 30, 20, 0)
    diff = out[..., 0] - 128
    cy, cx = H // 2, W // 2
    assert _top_two_peaks(diff) == sorted([(cy, cx - 20), (cy, cx + 20)])


def test_vertical_frequency_peaks_at_plus_minus_10_rows():
    out = periodic(_gray(), 30, 0, 10)
    diff = out[..., 0] - 128
    cy, cx = H // 2, W // 2
    assert _top_two_peaks(diff) == sorted([(cy - 10, cx), (cy + 10, cx)])


def test_phase_half_pi_equals_cosine():
    out = periodic(_gray(), 30, 20, 0, phase=math.pi / 2)
    x = np.arange(W)
    expected_row = np.clip(np.floor(128 + 30 * np.cos(2 * np.pi * 20 * x / W) + 0.5), 0, 255)
    expected = np.broadcast_to(expected_row[None, :, None], (H, W, 3))
    assert np.array_equal(out, expected)
