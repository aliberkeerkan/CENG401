"""Educational Gaussian / DoG scale-space preview inspired by IPOL-SIFT.

Rey-Otero and Delbracio, *Anatomy of the SIFT Method* (IPOL 2014),
Sections 2 and 3.1. This is deliberately a separate, first-octave teaching
view. It is not OpenCV SIFT's internal image pyramid and does not change the
project's OpenCV-based keypoint detector.
"""

import cv2
import numpy as np

from .basic import luma

_PREVIEW_MAX_SIDE = 320
_TILE_W = 200
_IMAGE_H = 160
_LABEL_H = 28
_MARGIN = 12
_HEADER_H = 54


def gaussian_scale_stack(gray: np.ndarray, sigma: float = 1.6, layers: int = 3):
    """Return (absolute sigmas, Gaussian images, adjacent DoG images).

    The target sigmas follow sigma_i = sigma * 2**(i/layers), i=0..layers.
    Each next image is obtained from the previous one with the incremental
    Gaussian sigma sqrt(sigma_i**2 - sigma_(i-1)**2). DoG_i = G_(i+1) - G_i.
    """
    source = np.asarray(gray, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("The scale-space preview needs a single-channel image.")

    sigmas = [float(sigma) * 2.0 ** (i / int(layers)) for i in range(int(layers) + 1)]
    gaussians = [cv2.GaussianBlur(
        source, (0, 0), sigmaX=sigmas[0], sigmaY=sigmas[0],
        borderType=cv2.BORDER_REFLECT_101,
    )]
    for i in range(1, layers + 1):
        incremental = float(np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2))
        gaussians.append(cv2.GaussianBlur(
            gaussians[-1], (0, 0), sigmaX=incremental, sigmaY=incremental,
            borderType=cv2.BORDER_REFLECT_101,
        ))
    dogs = [gaussians[i + 1] - gaussians[i] for i in range(layers)]
    return sigmas, gaussians, dogs


def _gray_u8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(image * 255.0 + 0.5), 0, 255).astype(np.uint8)


def _dog_u8(dog: np.ndarray) -> np.ndarray:
    """Zero is mid-gray; brighter/darker pixels are positive/negative DoG."""
    scale = float(np.percentile(np.abs(dog), 99.5))
    if scale < 1e-12:
        return np.full(dog.shape, 128, dtype=np.uint8)
    return np.clip(np.floor(128.0 + 127.0 * dog / scale + 0.5), 0, 255).astype(np.uint8)


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox a grayscale image into an RGB tile without changing aspect."""
    h, w = image.shape
    factor = min(width / w, height / h)
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST)
    tile = np.full((height, width, 3), 238, dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    tile[y:y + nh, x:x + nw] = resized[..., None]
    return tile


def _text(sheet, text, x, y, scale=0.45, color=(42, 49, 54)):
    cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def scale_space_sheet(rgb: np.ndarray, sigma: float = 1.6, layers: int = 3) -> np.ndarray:
    """Build a labelled two-row RGB sheet: Gaussian scales above, DoG below."""
    gray = luma(rgb).astype(np.float32) / 255.0
    h, w = gray.shape
    factor = min(1.0, _PREVIEW_MAX_SIDE / max(h, w))
    if factor < 1:
        gray = cv2.resize(
            gray, (max(1, round(w * factor)), max(1, round(h * factor))),
            interpolation=cv2.INTER_AREA,
        )

    sigmas, gaussians, dogs = gaussian_scale_stack(gray, sigma, layers)
    columns = layers + 1
    cell_h = _LABEL_H + _IMAGE_H + _MARGIN
    sheet = np.full((
        _HEADER_H + 2 * cell_h + _MARGIN,
        2 * _MARGIN + columns * _TILE_W,
        3,
    ), 250, dtype=np.uint8)
    _text(sheet, "Gaussian scales (top) / DoG (bottom) - educational first-octave preview",
          _MARGIN, 22, 0.5)
    _text(sheet, "Not OpenCV SIFT internals. DoG: zero = mid-gray, bright = positive, dark = negative.",
          _MARGIN, 42, 0.43)

    for i, (value, image) in enumerate(zip(sigmas, gaussians)):
        x = _MARGIN + i * _TILE_W
        y = _HEADER_H
        _text(sheet, f"G{i}  sigma={value:.3f}", x + 7, y + 19)
        tile = _fit(_gray_u8(image), _TILE_W - 8, _IMAGE_H)
        sheet[y + _LABEL_H:y + _LABEL_H + _IMAGE_H, x + 4:x + _TILE_W - 4] = tile

    dog_y = _HEADER_H + cell_h
    for i, dog in enumerate(dogs):
        x = _MARGIN + i * _TILE_W
        _text(sheet, f"D{i} = G{i + 1} - G{i}", x + 7, dog_y + 19)
        tile = _fit(_dog_u8(dog), _TILE_W - 8, _IMAGE_H)
        sheet[dog_y + _LABEL_H:dog_y + _LABEL_H + _IMAGE_H, x + 4:x + _TILE_W - 4] = tile

    # Use the otherwise empty final cell to state the relationship explicitly.
    x = _MARGIN + layers * _TILE_W
    _text(sheet, "Adjacent difference", x + 10, dog_y + 55, 0.48)
    _text(sheet, "D_i = G_(i+1) - G_i", x + 10, dog_y + 82, 0.45)
    _text(sheet, f"{layers} DoG / {layers + 1} Gaussian", x + 10, dog_y + 109, 0.42)
    return sheet
