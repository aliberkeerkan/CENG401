"""Hardware acceleration for the live camera: CUDA, then OpenCL, then the CPU.

Chosen once, when the backend starts:

  cuda    an NVIDIA GPU through CuPy (pip install cupy-cuda12x or -cuda11x,
          matching the "CUDA Version" that nvidia-smi shows). Detected and
          reported here; the CUDA versions of the operations come next, and
          until then the OpenCL or CPU path below runs.
  opencl  any GPU with an OpenCL driver (Intel, AMD, NVIDIA) through OpenCV's
          transparent API (cv2.UMat). Used only where it was measured to be
          both faster and identical to the CPU: the median (exact) and the
          box filter (float32, within 2e-5). OpenCV's OpenCL Gaussian
          (sepFilter2D) and Canny gave different results and are not used.
  cpu     NumPy, SciPy and OpenCV on the processor.

A self-check runs a small median and box filter on both the CPU and the
GPU; if they disagree, OpenCL is turned off. IMAGELAB_ACCEL (in the
environment or backend/.env) forces a choice: auto (default), cuda, opencl
or cpu. The choice is shown by GET /health.

Only the camera path (run_pipeline with fast=True) uses the GPU; the exact
path of the Edit view always runs on the CPU.
"""

import os

import cv2
import numpy as np

CHOICES = ("auto", "cuda", "opencl", "cpu")

state = {
    "backend": "cpu",      # what the fast path uses now: cuda, opencl or cpu
    "device": "",
    "cuda": "not checked",
    "opencl": "not checked",
}


def _check_cuda() -> tuple[bool, str]:
    try:
        import cupy  # noqa: PLC0415 - optional, only on machines with an NVIDIA GPU
    except Exception:  # not installed, or installed without a working CUDA runtime
        return False, "CuPy is not installed (no NVIDIA GPU, or not set up yet)"
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as e:
        return False, f"CuPy found no usable NVIDIA GPU ({type(e).__name__})"
    if count < 1:
        return False, "no NVIDIA GPU"
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
    name = name.decode() if isinstance(name, bytes) else str(name)
    return True, name


def _check_opencl() -> tuple[bool, str]:
    if not cv2.ocl.haveOpenCL():
        return False, "OpenCV found no OpenCL driver"
    cv2.ocl.setUseOpenCL(True)
    if not cv2.ocl.useOpenCL():
        return False, "OpenCL could not be enabled"
    try:
        rng = np.random.default_rng(0)
        u8 = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
        f32 = u8.astype(np.float32)
        border = cv2.BORDER_REFLECT_101
        same_median = np.array_equal(cv2.medianBlur(u8, 5), cv2.medianBlur(cv2.UMat(u8), 5).get())
        box_cpu = cv2.blur(f32, (5, 5), borderType=border)
        box_gpu = cv2.blur(cv2.UMat(f32), (5, 5), borderType=border).get()
        same_box = float(np.abs(box_cpu - box_gpu).max()) < 1e-3
    except cv2.error as e:
        cv2.ocl.setUseOpenCL(False)
        return False, f"OpenCL self-check failed ({e.err})"
    if not (same_median and same_box):
        cv2.ocl.setUseOpenCL(False)
        return False, "OpenCL results differ from the CPU; turned off"
    return True, cv2.ocl.Device.getDefault().name()


def detect(choice: str | None = None) -> dict:
    """Pick the backend. choice: auto, cuda, opencl or cpu (default: IMAGELAB_ACCEL)."""
    choice = (choice or os.environ.get("IMAGELAB_ACCEL", "auto")).strip().lower()
    if choice not in CHOICES:
        choice = "auto"
    cuda_ok, cuda_note = _check_cuda() if choice in ("auto", "cuda") else (False, "not used")
    opencl_ok, opencl_note = _check_opencl() if choice in ("auto", "cuda", "opencl") else (False, "not used")
    if not opencl_ok:
        cv2.ocl.setUseOpenCL(False)
    state["cuda"] = cuda_note
    state["opencl"] = opencl_note
    if cuda_ok:
        # no CUDA operation yet: the GPU work runs through OpenCL meanwhile
        state["backend"] = "opencl" if opencl_ok else "cpu"
        state["device"] = opencl_note if opencl_ok else ""
        state["cuda"] = f"{cuda_note} (detected; CUDA operations not added yet)"
    elif opencl_ok:
        state["backend"], state["device"] = "opencl", opencl_note
    else:
        state["backend"], state["device"] = "cpu", ""
    state["requested"] = choice
    return dict(state)


def use_opencl() -> bool:
    return state["backend"] == "opencl"


def median_u8(u8: np.ndarray, size: int) -> np.ndarray:
    """cv2.medianBlur on the GPU when OpenCL is on (identical result)."""
    if use_opencl():
        return cv2.medianBlur(cv2.UMat(u8), size).get()
    return cv2.medianBlur(u8, size)


def box_f32(x: np.ndarray, size: int, border: int) -> np.ndarray:
    """cv2.blur in float32 on the GPU when OpenCL is on (equal within 2e-5)."""
    if use_opencl():
        return cv2.blur(cv2.UMat(x), (size, size), borderType=border).get()
    return cv2.blur(x, (size, size), borderType=border)


detect()
