"""Hardware choice for the camera path (imaging/accel.py): a GPU through
PyTorch (CUDA or Intel XPU) when there is one, otherwise the CPU. OpenCL
stays off. These run on any machine: with no GPU, a GPU is faked where needed."""

import cv2
import pytest
from fastapi.testclient import TestClient

from app.imaging import accel
from app.main import app


@pytest.fixture(autouse=True)
def restore_backend():
    before = accel.state["requested"]
    yield
    accel.detect(before)


def test_cpu_can_be_forced():
    info = accel.detect("cpu")
    assert info["backend"] == "cpu" and not accel.use_gpu() and accel.torch_device() == "cpu"


def test_unknown_choice_means_auto():
    assert accel.detect("opencl")["requested"] == "auto"


def test_auto_takes_cuda_before_xpu(monkeypatch):
    monkeypatch.setattr(accel, "_find_gpus", lambda: ({"xpu": "Arc", "cuda": "RTX"}, "2.x", ""))
    info = accel.detect("auto")
    assert info["backend"] == "cuda" and info["device"] == "RTX" and accel.torch_device() == "cuda"
    assert accel.detect("xpu")["backend"] == "xpu"


def test_a_forced_gpu_that_is_missing_falls_back_to_the_cpu(monkeypatch):
    monkeypatch.setattr(accel, "_find_gpus", lambda: ({"xpu": "Arc"}, "2.x", ""))
    info = accel.detect("cuda")
    assert info["backend"] == "cpu" and "no CUDA" in info["gpu"]
    monkeypatch.setattr(accel, "_find_gpus", lambda: ({}, "", "PyTorch is not installed"))
    assert accel.detect("auto")["backend"] == "cpu"


def test_opencv_does_not_use_opencl():
    assert not cv2.ocl.useOpenCL()


def test_health_reports_the_backend():
    body = TestClient(app).get("/health").json()
    assert body["accel"]["backend"] in ("cuda", "xpu", "cpu") and "gpu" in body["accel"]
