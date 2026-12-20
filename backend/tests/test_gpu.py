"""The camera's FFT filters through PyTorch (ops/gpu.py) give the picture of
the CPU versions in ops/fast.py. Run on the "cpu" torch device, so they check
the formulas on any machine with PyTorch; skipped without it."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.imaging import accel  # noqa: E402
from app.imaging.ops import fast, gpu, run_pipeline  # noqa: E402
from app.schemas import FrameOperations  # noqa: E402


def frame(h=120, w=160, seed=3):
    """A photo-like frame: smooth shapes, stripes and some noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    base = 90 + 60 * np.sin(xx / 17) * np.cos(yy / 23) + 25 * np.sin(xx / 2.5)
    rgb = np.stack([base, base * 0.8 + 20, 255 - base], axis=-1) + rng.normal(0, 6, (h, w, 3))
    return np.clip(np.floor(rgb + 0.5), 0, 255)


CASES = [
    ("band_reject", {"c0": 0.3, "width": 0.05}),
    ("band_reject", {"c0": 0.5, "width": 0.2, "kind": "ideal"}),
    ("band_pass", {"c0": 0.2, "width": 0.1, "kind": "gaussian"}),
    ("wiener", {"noise_std": 10}),
    ("wiener", {"noise_std": 0}),
]


@pytest.mark.parametrize("op, params", CASES)
@pytest.mark.parametrize("shape", [(120, 160), (37, 53)])
def test_gpu_matches_the_cpu_version(op, params, shape):
    rgb = frame(*shape)
    cpu = fast.FAST[op](rgb, **params)
    out = gpu.GPU[op](rgb, device="cpu", **params)
    diff = np.abs(cpu - out)
    # float32 sums in another order may round a .5 the other way: one level, rarely
    assert out.shape == cpu.shape and out.dtype == np.float64
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3


def test_pipeline_uses_the_gpu_only_for_the_camera(monkeypatch):
    calls = []
    real = gpu.GPU["wiener"]
    monkeypatch.setitem(gpu.GPU, "wiener", lambda rgb, **p: calls.append(1) or real(rgb, device="cpu", **p))
    monkeypatch.setitem(accel.state, "backend", "cuda")  # as if a GPU had been found
    ops = FrameOperations.model_validate({"operations": [{"type": "wiener", "params": {"noise_std": 5}}]}).operations
    run_pipeline(frame(), None, ops, True)
    assert calls == [1]
    run_pipeline(frame(), None, ops, False)  # the Edit view's exact path stays on the CPU
    assert calls == [1]
    monkeypatch.setitem(accel.state, "backend", "cpu")
    run_pipeline(frame(), None, ops, True)
    assert calls == [1]
