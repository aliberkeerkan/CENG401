"""Hardware acceleration (imaging/accel.py): the choice of backend and that
the GPU path gives the same results as the CPU."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.imaging import accel
from app.imaging.ops import fast
from app.main import app


@pytest.fixture(autouse=True)
def restore_backend():
    before = accel.state["requested"]
    yield
    accel.detect(before)


def test_cpu_can_be_forced():
    info = accel.detect("cpu")
    assert info["backend"] == "cpu" and not accel.use_opencl()
    assert info["opencl"] == "not used" and info["cuda"] == "not used"


def test_unknown_choice_means_auto():
    assert accel.detect("quantum")["requested"] == "auto"


def test_auto_reports_every_option():
    info = accel.detect("auto")
    assert info["backend"] in ("opencl", "cpu")  # no CUDA operations yet
    assert info["cuda"] and info["opencl"]
    if info["backend"] == "opencl":
        assert info["device"]


def _frames():
    rng = np.random.default_rng(4)
    yield np.floor(rng.uniform(0, 256, (48, 64, 3)))
    img = np.floor(rng.uniform(0, 256, (31, 17, 3)))
    img[::3, ::4] = 0  # black pixels: the hardest case for the harmonic mean
    yield img


@pytest.mark.parametrize("name,kw", [
    ("median", {"size": 3}), ("median", {"size": 7}),
    ("arithmetic_mean", {"size": 5}), ("harmonic_mean", {"size": 5}),
    ("geometric_mean", {"size": 3}), ("denoise_gaussian", {"noise_std": 20, "size": 5}),
])
def test_gpu_and_cpu_paths_agree(name, kw):
    if accel.detect("opencl")["backend"] != "opencl":
        pytest.skip("no OpenCL device on this machine")
    for img in _frames():
        gpu = fast.FAST[name](img, **kw)
        accel.detect("cpu")
        cpu = fast.FAST[name](img, **kw)
        accel.detect("opencl")
        assert np.abs(gpu - cpu).max() <= (0 if name == "median" else 1), name


def test_health_reports_the_backend():
    body = TestClient(app).get("/health").json()
    assert body["accel"]["backend"] in ("cuda", "opencl", "cpu")
    assert "cuda" in body["accel"] and "opencl" in body["accel"]
