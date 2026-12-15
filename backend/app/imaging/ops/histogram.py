"""Histogram equalization and histogram matching (Gonzalez & Woods, 3.3).

Both work on each channel separately: on R, G and B by default, or on the
YCbCr luma Y or the HSV value V when the step's apply_to says so (then the
colour is kept, see color.apply_on_channel).

Equalization. With n_j pixels at level r_j and MN pixels in all, the
probability of r_j is p_r(r_j) = n_j / MN and

    s_k = T(r_k) = (L - 1) sum_{j=0}^{k} p_r(r_j),    k = 0, ..., L - 1,

rounded half up. The cumulative histogram becomes as close to a straight
line as the discrete levels allow.

Matching (specification). For a wanted histogram p_z:

    1. s_k = T(r_k), the equalization of the input, as above
    2. G(z_q) = (L - 1) sum_{i=0}^{q} p_z(z_i), rounded half up
    3. each s_k maps to the z_q whose G(z_q) is closest to s_k (the smallest
       such z_q on a tie), so r_k -> z_q = G^{-1}(T(r_k))

The wanted histogram is a Gaussian with mean mu and standard deviation sigma,
or the histogram of a reference image (uploaded like any other image). When
the input is gray (three equal channels, also the case for apply_to Y or V)
it is matched to the reference's luma; otherwise channel by channel.

Inputs and outputs are float64 RGB arrays of shape (H, W, 3) in [0, 255].
"""

import numpy as np

from .basic import L, clip, luma, round_half_up
from .geometry import OperationError

LEVELS = np.arange(L)


def _levels(channel: np.ndarray) -> np.ndarray:
    """The channel as integer levels 0..255 (it already is, up to rounding)."""
    return clip(round_half_up(channel)).astype(np.intp)


def _histogram(levels: np.ndarray) -> np.ndarray:
    return np.bincount(levels.ravel(), minlength=L)


def equalization_lut(levels: np.ndarray) -> np.ndarray:
    """s_k = round((L - 1) * cumulative p_r(r_k)) for k = 0..255."""
    cdf = np.cumsum(_histogram(levels)) / levels.size
    return round_half_up((L - 1) * cdf)


def matching_lut(levels: np.ndarray, target_pdf: np.ndarray) -> np.ndarray:
    """z = G^{-1}(T(r)) for every level r, as in the three steps above."""
    s = equalization_lut(levels).astype(np.intp)
    pdf = np.asarray(target_pdf, dtype=np.float64)
    total = pdf.sum()
    if total <= 0:
        raise OperationError("The wanted histogram is empty.")
    g = round_half_up((L - 1) * np.cumsum(pdf / total))
    # for each value 0..255 of s: the first z whose G(z) is closest to it
    closest = np.abs(g[None, :] - LEVELS[:, None]).argmin(axis=1)
    return closest[s].astype(np.float64)


def gaussian_pdf(mean: float, std: float) -> np.ndarray:
    """p_z(z) proportional to exp(-(z - mu)^2 / (2 sigma^2)) on z = 0..255."""
    return np.exp(-((LEVELS - mean) ** 2) / (2.0 * std * std))


def histogram_equalization(rgb: np.ndarray) -> np.ndarray:
    out = np.empty_like(rgb, dtype=np.float64)
    for c in range(rgb.shape[2]):
        levels = _levels(rgb[..., c])
        out[..., c] = equalization_lut(levels)[levels]
    return out


def _reference(reference_id: str | None) -> np.ndarray:
    from ...storage import store  # noqa: PLC0415 - the uploaded reference image

    item = store.get(reference_id) if reference_id else None
    if item is None:
        raise OperationError("The reference image is no longer on the server; choose it again.")
    return item.rgb.astype(np.float64)


def histogram_matching(rgb: np.ndarray, target: str = "gaussian", mean: float = 128.0,
                       std: float = 40.0, reference_id: str | None = None) -> np.ndarray:
    channels = rgb.shape[2]
    if target == "image":
        ref = _reference(reference_id)
        gray_input = all(np.array_equal(rgb[..., 0], rgb[..., c]) for c in range(1, channels))
        if gray_input:
            pdfs = [_histogram(_levels(luma(ref)))] * channels
        else:
            pdfs = [_histogram(_levels(ref[..., c])) for c in range(channels)]
    else:
        pdfs = [gaussian_pdf(mean, std)] * channels
    out = np.empty_like(rgb, dtype=np.float64)
    for c in range(channels):
        levels = _levels(rgb[..., c])
        out[..., c] = matching_lut(levels, pdfs[c])[levels]
    return out


__all__ = [
    "equalization_lut", "gaussian_pdf", "histogram_equalization", "histogram_matching", "matching_lut",
]
