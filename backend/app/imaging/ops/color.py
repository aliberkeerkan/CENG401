"""Colour spaces: HSV and YCbCr (Gonzalez & Woods, Chapter 6).

Three uses:

  color_space        the "Color spaces" tool: one channel of HSV or YCbCr as a
                     gray image, in false colour, or as its Fourier magnitude
                     spectrum log(1 + |F(u, v)|)
  apply_on_channel   "Apply to Y / V": an intensity tool works on the luma Y
                     or the value V only, and the colour is kept
  rgb_to_hsv, ...    the conversions themselves

HSV (hexcone model):
  V = max(R, G, B),  C = V - min(R, G, B),  S = C / V  (0 when V = 0)
  H = 60 (((G - B) / C) mod 6)   if V = R
      60 ((B - R) / C + 2)       if V = G
      60 ((R - G) / C + 4)       if V = B,   H = 0 when C = 0
  H in degrees [0, 360), S in [0, 1], V in gray levels [0, 255].

YCbCr, ITU-R BT.601 full range (as in JPEG / JFIF):
  Y  =       0.299 R    + 0.587 G    + 0.114 B
  Cb = 128 - 0.168736 R - 0.331264 G + 0.5 B
  Cr = 128 + 0.5 R      - 0.418688 G - 0.081312 B
  R = Y + 1.402 (Cr - 128)
  G = Y - 0.344136 (Cb - 128) - 0.714136 (Cr - 128)
  B = Y + 1.772 (Cb - 128)
Y is the same luma as the Grayscale tool, Eq. (6).

Inputs and outputs are float64 RGB arrays of shape (H, W, 3) in [0, 255].
"""

from typing import Callable

import numpy as np
from scipy import fft as sfft

from .basic import clip, round_half_up

# BT.601 full range, rows give Y, Cb, Cr from R, G, B (plus the offsets below)
_TO_YCBCR = np.array([
    [0.299, 0.587, 0.114],
    [-0.168736, -0.331264, 0.5],
    [0.5, -0.418688, -0.081312],
])
_FROM_YCBCR = np.array([
    [1.0, 0.0, 1.402],
    [1.0, -0.344136, -0.714136],
    [1.0, 1.772, 0.0],
])
_CHROMA_OFFSET = np.array([0.0, 128.0, 128.0])

CHANNELS = {"hsv": ("h", "s", "v"), "ycbcr": ("y", "cb", "cr")}


# ---------- conversions ----------

def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    return rgb @ _TO_YCBCR.T + _CHROMA_OFFSET


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    return (ycc - _CHROMA_OFFSET) @ _FROM_YCBCR.T


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """(H, S, V) stacked: H in degrees, S in [0, 1], V in [0, 255]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(axis=-1)
    c = v - rgb.min(axis=-1)
    safe_c = np.where(c > 0, c, 1.0)
    h = np.where(v == r, ((g - b) / safe_c) % 6,
                 np.where(v == g, (b - r) / safe_c + 2, (r - g) / safe_c + 4)) * 60.0
    h = np.where(c > 0, h, 0.0)
    s = np.where(v > 0, c / np.where(v > 0, v, 1.0), 0.0)
    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0] % 360.0, hsv[..., 1], hsv[..., 2]
    c = v * s
    hp = h / 60.0
    x = c * (1 - np.abs(hp % 2 - 1))
    m = v - c
    sector = np.floor(hp).astype(int) % 6
    zero = np.zeros_like(c)
    # (R, G, B) before adding m, one row per 60-degree sector
    table = [(c, x, zero), (x, c, zero), (zero, c, x), (zero, x, c), (x, zero, c), (c, zero, x)]
    out = np.zeros(hsv.shape, dtype=np.float64)
    for k, (r1, g1, b1) in enumerate(table):
        mask = sector == k
        out[..., 0] = np.where(mask, r1 + m, out[..., 0])
        out[..., 1] = np.where(mask, g1 + m, out[..., 1])
        out[..., 2] = np.where(mask, b1 + m, out[..., 2])
    return out


# ---------- the Color spaces tool ----------

def channel_levels(rgb: np.ndarray, space: str, channel: str) -> np.ndarray:
    """One channel as gray levels in [0, 255]: H spread over 0-255, S times 255."""
    if space == "hsv":
        hsv = rgb_to_hsv(rgb)
        if channel == "h":
            return hsv[..., 0] * (255.0 / 360.0)
        if channel == "s":
            return hsv[..., 1] * 255.0
        return hsv[..., 2]
    ycc = rgb_to_ycbcr(rgb)
    return ycc[..., CHANNELS["ycbcr"].index(channel)]


def _false_colour(rgb: np.ndarray, space: str, channel: str) -> np.ndarray:
    """H at full saturation and value; Cb or Cr with the other two neutral.

    S, V and Y have no colour of their own and are shown in gray.
    """
    if space == "hsv" and channel == "h":
        hsv = rgb_to_hsv(rgb)
        full = np.stack([hsv[..., 0], np.ones_like(hsv[..., 0]), np.full_like(hsv[..., 0], 255.0)], axis=-1)
        return hsv_to_rgb(full)
    if space == "ycbcr" and channel in ("cb", "cr"):
        ycc = rgb_to_ycbcr(rgb)
        k = 1 if channel == "cb" else 2
        only = np.full_like(ycc, 128.0)
        only[..., k] = ycc[..., k]
        return ycbcr_to_rgb(only)
    gray = channel_levels(rgb, space, channel)
    return np.repeat(gray[..., None], 3, axis=-1)


def log_spectrum(gray: np.ndarray) -> np.ndarray:
    """Centred Fourier magnitude for display: s = 255 log(1 + |F|) / max log(1 + |F|).

    F is the unnormalised DFT (Eq. 36); fftshift moves F(0, 0) to the centre,
    like multiplying f(x, y) by (-1)^(x+y) before the transform.
    """
    spectrum = np.abs(sfft.fftshift(sfft.fft2(gray, workers=-1)))
    s = np.log1p(spectrum)
    peak = float(s.max()) or 1.0
    return s * (255.0 / peak)


def color_space(rgb: np.ndarray, space: str = "ycbcr", channel: str = "y",
                view: str = "channel") -> np.ndarray:
    """The "Color spaces" tool. view: channel (gray), false_color, spectrum."""
    if view == "false_color":
        out = _false_colour(rgb, space, channel)
    elif view == "spectrum":
        s = log_spectrum(channel_levels(rgb, space, channel))
        out = np.repeat(s[..., None], 3, axis=-1)
    else:
        gray = channel_levels(rgb, space, channel)
        out = np.repeat(gray[..., None], 3, axis=-1)
    return round_half_up(clip(out))


# ---------- Apply to Y / V ----------

def apply_on_channel(rgb: np.ndarray, target: str, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Run an intensity tool on Y (YCbCr) or V (HSV) only, keeping the colour.

    The channel is given to the tool as a gray image (three equal channels),
    and the first channel of the result is put back:

      Y: R' = R + (Y' - Y), the same for G and B. With the inverse transform
         above, a change of Y by d moves R, G and B by d while Cb and Cr stay.
      V: (R', G', B') = (R, G, B) V' / V. Scaling all three channels by the
         same factor keeps H and S exactly; a black pixel (V = 0) becomes the
         gray (V', V', V').
    Values that leave [0, 255] are clipped, then rounded half up.
    """
    if target == "y":
        y = rgb_to_ycbcr(rgb)[..., 0]
        y_new = fn(np.repeat(y[..., None], 3, axis=-1))[..., 0]
        out = rgb + (y_new - y)[..., None]
    elif target == "v":
        v = rgb.max(axis=-1)
        v_new = fn(np.repeat(v[..., None], 3, axis=-1))[..., 0]
        ratio = np.where(v > 0, v_new / np.where(v > 0, v, 1.0), 0.0)
        out = np.where((v > 0)[..., None], rgb * ratio[..., None], v_new[..., None])
    else:
        return fn(rgb)
    return round_half_up(clip(out))


__all__ = [
    "CHANNELS", "apply_on_channel", "channel_levels", "color_space", "hsv_to_rgb",
    "log_spectrum", "rgb_to_hsv", "rgb_to_ycbcr", "ycbcr_to_rgb",
]
