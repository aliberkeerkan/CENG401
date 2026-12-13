"""Hardware for the live camera: CUDA when it is available, otherwise the CPU.

Chosen once, when the backend starts:

  cuda  an NVIDIA GPU through CuPy (pip install cupy-cuda12x or -cuda11x,
        matching the "CUDA Version" that nvidia-smi shows). Detected and
        reported here; the CUDA versions of the operations come next, and
        until then the CPU path runs.
  cpu   NumPy, SciPy and OpenCV on the processor.

OpenCL is not used: on the test machine it sped up only the median and the
mean by about a millisecond, and OpenCV's OpenCL Gaussian, Canny and box
sums gave results different from the CPU, so it is turned off to keep every
machine on the same numbers.

IMAGELAB_ACCEL (in the environment or backend/.env) forces a choice: auto
(default), cuda or cpu. GET /health shows the choice under "accel". Only the
camera path (run_pipeline with fast=True) would use the GPU; the exact path
of the Edit view always runs on the CPU.
"""

import os

import cv2

CHOICES = ("auto", "cuda", "cpu")

# OpenCV may run some functions through OpenCL on its own; keep it on the CPU
cv2.ocl.setUseOpenCL(False)

state = {
    "backend": "cpu",  # what the camera path uses now: cuda or cpu
    "device": "",
    "cuda": "not checked",
    "requested": "auto",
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


def detect(choice: str | None = None) -> dict:
    """Pick the backend. choice: auto, cuda or cpu (default: IMAGELAB_ACCEL)."""
    choice = (choice or os.environ.get("IMAGELAB_ACCEL", "auto")).strip().lower()
    if choice not in CHOICES:
        choice = "auto"
    if choice == "cpu":
        state.update(backend="cpu", device="", cuda="not used", requested=choice)
        return dict(state)
    found, note = _check_cuda()
    # no CUDA operation yet: a detected GPU is reported and the CPU runs meanwhile
    state.update(
        backend="cpu",
        device=note if found else "",
        cuda=f"{note} (detected; CUDA operations not added yet)" if found else note,
        requested=choice,
    )
    return dict(state)


def use_cuda() -> bool:
    return state["backend"] == "cuda"


detect()
