"""Operation registry.

To add a new tool (for example a noise model or a filter):
  1. write the function in a module in this package,
  2. add its parameter schema in app/schemas.py,
  3. register it in OPERATIONS below (geometric=True if it changes the
     image size, so the alpha channel is transformed with it).
The /process and /export endpoints then accept it with no other changes.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .. import accel
from . import basic, color, detection, features, filters, frequency, geometry, histogram, noise
from . import fast as fast_ops
from .geometry import OperationError


@dataclass(frozen=True)
class OpSpec:
    fn: Callable[..., np.ndarray]
    geometric: bool = False


OPERATIONS: dict[str, OpSpec] = {
    "crop": OpSpec(geometry.crop, geometric=True),
    "resize": OpSpec(geometry.resize, geometric=True),
    "grayscale": OpSpec(basic.grayscale),
    "brightness": OpSpec(basic.brightness),
    "contrast": OpSpec(basic.contrast),
    "gaussian_blur": OpSpec(filters.gaussian_blur),
    "sharpen": OpSpec(filters.sharpen),
    "median": OpSpec(filters.median),
    "arithmetic_mean": OpSpec(filters.arithmetic_mean),
    "geometric_mean": OpSpec(filters.geometric_mean),
    "harmonic_mean": OpSpec(filters.harmonic_mean),
    "minimum": OpSpec(filters.minimum),
    "maximum": OpSpec(filters.maximum),
    "midpoint": OpSpec(filters.midpoint),
    "alpha_trimmed_mean": OpSpec(filters.alpha_trimmed_mean),
    "adaptive_median": OpSpec(filters.adaptive_median),
    "salt_pepper_noise": OpSpec(noise.salt_pepper),
    "quantization_noise": OpSpec(noise.quantization),
    "rayleigh_noise": OpSpec(noise.rayleigh),
    "exponential_noise": OpSpec(noise.exponential),
    "gamma_noise": OpSpec(noise.gamma_speckle),
    "poisson_noise": OpSpec(noise.poisson),
    "uniform_noise": OpSpec(noise.uniform),
    "band_reject": OpSpec(frequency.band_reject),
    "band_pass": OpSpec(frequency.band_pass),
    "wiener": OpSpec(frequency.wiener),
    "kalman": OpSpec(frequency.kalman),
    "lowpass": OpSpec(frequency.lowpass),
    "highpass": OpSpec(frequency.highpass),
    "notch": OpSpec(frequency.notch),
    "spectrum": OpSpec(frequency.spectrum),
    "periodic_noise": OpSpec(noise.periodic),
    "high_boost": OpSpec(frequency.high_boost),
    "high_freq_emphasis": OpSpec(frequency.high_freq_emphasis),
    "denoise_salt_pepper": OpSpec(filters.denoise_salt_pepper),
    "denoise_uniform": OpSpec(filters.denoise_uniform),
    "denoise_quantization": OpSpec(filters.denoise_quantization),
    "denoise_poisson": OpSpec(filters.denoise_poisson),
    "denoise_gaussian": OpSpec(filters.denoise_gaussian),
    "denoise_rayleigh": OpSpec(filters.denoise_rayleigh),
    "denoise_exponential": OpSpec(filters.denoise_exponential),
    "denoise_gamma": OpSpec(filters.denoise_gamma),
    "line_detection": OpSpec(detection.line_detection),
    "edge_detection": OpSpec(detection.edge_detection),
    "corner_detection": OpSpec(detection.corner_detection),
    "lane_detection": OpSpec(detection.lane_detection),
    "keypoint_detection": OpSpec(features.keypoint_detection),
    "color_space": OpSpec(color.color_space),
    "histogram_equalization": OpSpec(histogram.histogram_equalization),
    "histogram_matching": OpSpec(histogram.histogram_matching),
}


def _gpu_ops() -> dict:
    """ops/gpu.py, imported only once a GPU is in use (it needs PyTorch)."""
    from . import gpu  # noqa: PLC0415
    return gpu.GPU


def run_pipeline(rgb: np.ndarray, alpha: np.ndarray | None, operations: list,
                 fast: bool = False):
    """Apply operations in order, starting from the original image.

    Returns (rgb, alpha). Geometric operations are applied to the alpha
    channel too; intensity operations and filters leave it unchanged.
    With fast=True (the live camera) the window filters use the OpenCV
    versions in fast.py: the same formulas, equal up to rounding.
    A step with apply_to "y" or "v" works on the YCbCr luma or the HSV value
    only and keeps the colour (color.apply_on_channel).
    """
    out = rgb.astype(np.float64)
    a = alpha.astype(np.float64) if alpha is not None else None
    for op in operations:
        spec = OPERATIONS[op.type]
        params = op.params.model_dump() if op.params is not None else {}
        if spec.geometric and a is not None:
            both = spec.fn(np.dstack([out, a]), **params)
            out, a = both[..., :3], both[..., 3]
        else:
            fn = fast_ops.FAST.get(op.type, spec.fn) if fast else spec.fn
            # The GPU filters are band filters only (no show parameter); the
            # show guard keeps any other view off that path.
            if (fast and accel.use_gpu() and op.type in _gpu_ops()
                    and params.get("show", "image") == "image"):
                fn = _gpu_ops()[op.type]  # the camera's FFT filters on the GPU
            target = getattr(op, "apply_to", "rgb")
            if target == "rgb":
                out = fn(out, **params)
            else:
                out = color.apply_on_channel(out, target, lambda img: fn(img, **params))
    return out, (np.clip(a, 0, 255).astype(np.uint8) if a is not None else None)


__all__ = ["OPERATIONS", "OperationError", "run_pipeline"]
