"""Deterministic image measurements for the AI assistant.

The assistant never guesses from the picture alone: these numbers are
computed first and sent to the model with the image, and the rule-based
fallback (fallback.py) uses them directly when the model is unavailable.

  impulse_ratio      share of isolated pixels that are pure black or pure white
                     in all three channels (salt-and-pepper leaves exactly these)
  noise_sigma        Immerkaer's fast noise estimate (1996), per colour channel
                     and averaged: a mask that cancels smooth content leaves
                     mostly noise, sigma = sqrt(pi/2) mean|I * N| / 6, measured
                     only in the flatter half of the image
  blur_score         variance of the Laplacian; low values mean few sharp edges
  p1, p99, mean, std luma statistics (contrast and brightness)
  periodic_peak      how far the strongest spike of the Fourier magnitude rises
                     above its neighbourhood (periodic interference), with its
                     radius as a fraction of D_max (the unit band_reject uses
                     for c0) and its amplitude in gray levels

Checked on the built-in samples with added noise of known strength: uniform
std 11.5 and Rayleigh std 13 measured 11-13, Gaussian std 10 measured 10-11.
Inputs are float64 RGB arrays of shape (H, W, 3) in [0, 255].
"""

import math

import cv2
import numpy as np

# Immerkaer's mask: the difference of two Laplacians, zero response on planes
# and on linear ramps, so smooth image content mostly cancels out
_NOISE_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)

ANALYSIS_SIDE = 512  # images are measured at most this large, for speed


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _shrink(rgb: np.ndarray) -> np.ndarray:
    """Nearest-neighbour downscale, which keeps noise and impulse pixels as they are."""
    h, w = rgb.shape[:2]
    scale = ANALYSIS_SIDE / max(h, w)
    if scale >= 1:
        return rgb
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST)


def _impulses(gray: np.ndarray) -> np.ndarray:
    """Pixels more than 50 levels away from their 3 x 3 median."""
    med = cv2.medianBlur(np.clip(gray + 0.5, 0, 255).astype(np.uint8), 3).astype(np.float64)
    return np.abs(gray - med) > 50


def impulse_ratio(rgb: np.ndarray, gray: np.ndarray) -> tuple[float, float]:
    """Shares of isolated pure black and pure white pixels (pepper, salt).

    A pixel counts only when it is 0 or 255 in all channels and stands out
    from its 3 x 3 median, so a white sky or a black background (large flat
    areas at 0 or 255) is not taken for noise.
    """
    isolated = _impulses(gray)
    black = np.all(rgb <= 0.5, axis=-1) & isolated
    white = np.all(rgb >= 254.5, axis=-1) & isolated
    n = black.size
    return float(black.sum()) / n, float(white.sum()) / n


def noise_sigma(rgb: np.ndarray, gray: np.ndarray) -> float:
    """Immerkaer's estimate per channel, averaged, away from edges and texture.

    Edges and fine texture also respond to the mask and would be read as
    noise, so only the half of the pixels with the weakest gradient (taken on
    a smoothed copy, so the noise itself barely affects the choice) is used.
    Impulse pixels are left out; impulse_ratio measures them. Each channel is
    measured on its own because noise added per channel partly cancels in the
    luma, and the denoisers take the per-channel std.
    """
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    smooth = cv2.GaussianBlur(gray, (0, 0), 2)
    grad = np.hypot(cv2.Sobel(smooth, cv2.CV_64F, 1, 0), cv2.Sobel(smooth, cv2.CV_64F, 0, 1))
    inner = np.zeros_like(gray, dtype=bool)
    inner[1:-1, 1:-1] = True
    candidates = inner & ~_impulses(gray)
    if not candidates.any():
        return 0.0
    flat = candidates & (grad <= np.percentile(grad[candidates], 50))
    sigmas = []
    for c in range(3):
        response = np.abs(cv2.filter2D(rgb[..., c], cv2.CV_64F, _NOISE_MASK, borderType=cv2.BORDER_REFLECT_101))
        sigmas.append(math.sqrt(math.pi / 2) * response[flat].mean() / 6.0)
    return float(np.mean(sigmas))


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F, borderType=cv2.BORDER_REFLECT_101).var())


def periodic_peak(gray: np.ndarray) -> tuple[float, float, float]:
    """(peak prominence, peak radius / D_max, peak amplitude in gray levels).

    A periodic pattern puts a sharp spike in the Fourier magnitude, far above
    its neighbours, while natural images fall off smoothly. The prominence is
    how far the strongest spike rises above the local background of the log
    spectrum, as a ratio: about 1-10 for natural images, far above for
    stripes. The amplitude (2 |F| / sum of the window) is the height of the
    sinusoid the spike stands for, so a strong but invisible spike (below a
    gray level or two) can be told apart. The low frequencies (inner 8 % of
    D_max) are ignored; a Hann window keeps image borders from leaving
    streaks along the axes, so horizontal and vertical stripes still count.
    """
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win)))
    log_s = np.log1p(spectrum).astype(np.float32)
    background = cv2.blur(cv2.medianBlur(log_s, 5), (15, 15))
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    vv, uu = np.meshgrid(v, u)
    d = np.sqrt(uu * uu + vv * vv)
    d_max = float(d.max()) or 1.0
    mask = d > 0.08 * d_max
    if not mask.any():
        return 1.0, 0.0, 0.0
    residual = np.where(mask, log_s - background, -np.inf)
    i = int(np.argmax(residual))
    amplitude = 2.0 * float(spectrum.flat[i]) / float(win.sum() or 1.0)
    return float(math.exp(residual.flat[i])), float(d.flat[i]) / d_max, amplitude


def measure(rgb: np.ndarray) -> dict:
    """All measurements of one image, rounded for display and for the prompt."""
    small = _shrink(rgb)
    gray = _luma(small)
    pepper, salt = impulse_ratio(small, gray)
    peak, peak_radius, peak_amp = periodic_peak(gray)
    is_gray = bool(np.allclose(small[..., 0], small[..., 1], atol=1)
                   and np.allclose(small[..., 1], small[..., 2], atol=1))
    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "grayscale": is_gray,
        "pepper_ratio": round(pepper, 4),
        "salt_ratio": round(salt, 4),
        "impulse_ratio": round(pepper + salt, 4),
        "noise_sigma": round(noise_sigma(small, gray), 2),
        "blur_score": round(blur_score(gray), 1),
        "mean": round(float(gray.mean()), 1),
        "std": round(float(gray.std()), 1),
        "p1": round(float(np.percentile(gray, 1)), 1),
        "p99": round(float(np.percentile(gray, 99)), 1),
        "periodic_peak": round(peak, 1),
        "periodic_peak_radius": round(peak_radius, 3),
        "periodic_amplitude": round(peak_amp, 2),
    }
