"""The camera's FFT filters on a GPU through PyTorch (CUDA or Intel XPU).

Used by run_pipeline(fast=True) when imaging/accel.py found a GPU; the same
formulas as the float32 versions in fast.py, so the camera shows the same
picture on every machine, equal up to the last rounding step:

  band_reject, band_pass  Eq. (40) / (41) on the 2M x 2N padded frame
  wiener                  Eq. (44) with the noise power spectrum m n sigma^2

These are the camera tools whose time goes into large FFTs, the work a GPU
does well; the window filters and the detectors spend their time in OpenCV
code or around it, where moving the frame to the GPU and back would cost
more than it saves. Every function takes the torch device as `device` and
runs on "cpu" too, which is how the tests check it on machines without a GPU.
"""

from functools import lru_cache

import numpy as np
import torch

from .. import accel
from .frequency import band_transfer


def _to_device(rgb: np.ndarray, device: str) -> torch.Tensor:
    """H x W x C float frame -> C x H x W float32 tensor on the device."""
    x = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))
    return x.permute(2, 0, 1).to(device)


def _from_device(x: torch.Tensor) -> np.ndarray:
    """floor(x + 0.5) clipped to [0, 255] (the project's rounding), back as H x W x C float64."""
    x = torch.clamp(torch.floor(x + 0.5), 0, 255)
    return x.permute(1, 2, 0).cpu().numpy().astype(np.float64)


@lru_cache(maxsize=16)
def _transfer(p: int, q: int, c0: float, width: float, kind: str, n: int,
              bandpass: bool, device: str) -> torch.Tensor:
    """H(u, v) on the device, once per frame size and setting (like band_transfer)."""
    h = band_transfer(p, q, c0, width, kind, n, bandpass).astype(np.float32)
    return torch.from_numpy(h).to(device)


def _band(rgb, c0, width, kind, n, bandpass, device):
    device = device or accel.torch_device()
    height, width_px = rgb.shape[:2]
    p, q = 2 * height, 2 * width_px
    h = _transfer(p, q, float(c0), float(width), kind, int(n), bool(bandpass), device)
    x = _to_device(rgb, device)
    padded = torch.zeros((x.shape[0], p, q), dtype=torch.float32, device=device)
    padded[:, :height, :width_px] = x
    g = torch.fft.rfft2(padded)
    g *= h
    out = torch.fft.irfft2(g, s=(p, q))[:, :height, :width_px]
    if bandpass:
        out = out + 128.0
    return _from_device(out)


def band_reject(rgb, c0, width, kind="butterworth", n=2, device=None):
    return _band(rgb, c0, width, kind, n, False, device)


def band_pass(rgb, c0, width, kind="butterworth", n=2, device=None):
    return _band(rgb, c0, width, kind, n, True, device)


def wiener(rgb, noise_std, device=None):
    device = device or accel.torch_device()
    x = _to_device(rgb, device)
    if noise_std <= 0:
        return _from_device(x)
    m, n = rgb.shape[:2]
    s_eta = float(m * n * noise_std ** 2)
    g = torch.fft.rfft2(x)
    power = g.real * g.real + g.imag * g.imag
    s_f = torch.clamp(power - s_eta, min=0)
    g *= s_f / (s_f + s_eta)
    return _from_device(torch.fft.irfft2(g, s=(m, n)))


# operation type -> GPU function, used by run_pipeline(fast=True) when a GPU is in use
GPU = {
    "band_reject": band_reject,
    "band_pass": band_pass,
    "wiener": wiener,
}
