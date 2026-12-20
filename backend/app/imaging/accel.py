"""Hardware for the live camera: a GPU through PyTorch when there is one, otherwise the CPU.

Chosen once, when the backend starts, in this order:

  cuda  an NVIDIA GPU. Needs PyTorch built for CUDA, which brings its own
        CUDA libraries: only the NVIDIA driver has to be installed, no CUDA
        toolkit and no nvidia-smi version matching. For example
        pip install torch --index-url https://download.pytorch.org/whl/cu126
  xpu   an Intel Arc / Intel graphics GPU (PyTorch 2.5 or later built for XPU,
        pip install torch --index-url https://download.pytorch.org/whl/xpu).
  cpu   NumPy, SciPy and OpenCV on the processor; also what runs when
        PyTorch is not installed at all. PyTorch is optional (see
        requirements-gpu.txt): the platform works the same without it.

On a GPU, the camera's FFT filters (band-reject, band-pass, Wiener; ops/gpu.py)
run there. Every other tool, and the exact path of the Edit view, always runs
on the CPU.

OpenCL is not used: on the test machine it sped up only the median and the
mean by about a millisecond, and OpenCV's OpenCL Gaussian, Canny and box
sums gave results different from the CPU, so it is turned off to keep every
machine on the same numbers.

IMAGELAB_ACCEL (in the environment or backend/.env) forces a choice: auto
(default), cuda, xpu or cpu. A forced GPU that is not there falls back to the
CPU. GET /health shows the choice under "accel".
"""

import os

import cv2

CHOICES = ("auto", "cuda", "xpu", "cpu")

# OpenCV may run some functions through OpenCL on its own; keep it on the CPU
cv2.ocl.setUseOpenCL(False)

state = {
    "backend": "cpu",  # what the camera's FFT filters use: cuda, xpu or cpu
    "device": "",      # the GPU's name
    "gpu": "not checked",
    "torch": "",       # PyTorch version, if installed
    "requested": "auto",
}


def _find_gpus() -> tuple[dict, str, str]:
    """({kind: name} of the usable GPUs, PyTorch version, a note when none)."""
    try:
        import torch  # noqa: PLC0415 - optional, only on machines set up for a GPU
    except Exception:
        return {}, "", "PyTorch is not installed, so the CPU is used (see requirements-gpu.txt)"
    found = {}
    try:
        if torch.cuda.is_available():
            found["cuda"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            found["xpu"] = torch.xpu.get_device_name(0)
    except Exception:
        pass
    note = "" if found else f"PyTorch {torch.__version__} found no CUDA or XPU GPU"
    return found, torch.__version__, note


def detect(choice: str | None = None) -> dict:
    """Pick the backend. choice: auto, cuda, xpu or cpu (default: IMAGELAB_ACCEL)."""
    choice = (choice or os.environ.get("IMAGELAB_ACCEL", "auto")).strip().lower()
    if choice not in CHOICES:
        choice = "auto"
    if choice == "cpu":
        state.update(backend="cpu", device="", gpu="not used (IMAGELAB_ACCEL=cpu)", torch="", requested=choice)
        return dict(state)
    found, version, note = _find_gpus()
    wanted = ["cuda", "xpu"] if choice == "auto" else [choice]
    kind = next((k for k in wanted if k in found), None)
    if kind:
        state.update(backend=kind, device=found[kind], gpu=f"{kind}: {found[kind]}", torch=version, requested=choice)
    else:
        if found:  # a forced kind that is missing while another one exists
            note = f"no {choice.upper()} GPU (found: {', '.join(found)})"
        state.update(backend="cpu", device="", gpu=note, torch=version, requested=choice)
    return dict(state)


def use_gpu() -> bool:
    return state["backend"] in ("cuda", "xpu")


def torch_device() -> str:
    """The torch device of the chosen GPU ("cuda", "xpu"), or "cpu"."""
    return state["backend"] if use_gpu() else "cpu"


detect()
