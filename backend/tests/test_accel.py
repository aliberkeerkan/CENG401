"""Hardware choice for the camera path (imaging/accel.py): CUDA when an
NVIDIA GPU is found through CuPy, otherwise the CPU. OpenCL stays off."""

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
    assert info["backend"] == "cpu" and info["cuda"] == "not used" and not accel.use_cuda()


def test_unknown_choice_means_auto():
    assert accel.detect("opencl")["requested"] == "auto"


def test_auto_reports_cuda_and_runs_on_the_cpu_for_now():
    info = accel.detect("auto")
    assert info["backend"] == "cpu"  # no CUDA operations yet
    assert info["cuda"]


def test_opencv_does_not_use_opencl():
    assert not cv2.ocl.useOpenCL()


def test_health_reports_the_backend():
    body = TestClient(app).get("/health").json()
    assert body["accel"]["backend"] in ("cuda", "cpu") and "cuda" in body["accel"]
