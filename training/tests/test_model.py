"""The model takes what the sim gives and its ONNX file gives the same answers.  Runs only in training/.venv."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

from training.model import OUTPUTS, DrivingModel, export, laplace, loss  # noqa: E402
from training.sim import SCALARS, SIZE, curvature_of, lateral_accel  # noqa: E402


def _batch(n=3, seed=0):
    rng = np.random.default_rng(seed)
    width, height = SIZE
    pictures = [rng.integers(0, 256, (n, height, width, 3), dtype=np.uint8) for _ in range(2)]
    return (*pictures, rng.normal(size=(n, len(SCALARS))).astype(np.float32))


def test_the_model_takes_the_sims_pictures_and_gives_its_outputs():
    out = DrivingModel(pretrained=False)(*(torch.from_numpy(x) for x in _batch()))
    assert out.shape == (3, len(OUTPUTS))


def test_the_onnx_file_gives_what_the_model_gives(tmp_path):
    model = DrivingModel(pretrained=False).eval()
    path = tmp_path / "m.onnx"
    export(model, str(path))
    road, wide, scalars = _batch(2, seed=1)
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"road": road, "wide": wide, "scalars": scalars})[0]
    with torch.no_grad():
        want = model(*(torch.from_numpy(x) for x in (road, wide, scalars))).numpy()
    assert np.abs(got - want).max() < 1e-4


def test_missing_labels_are_left_out_of_the_loss():
    mu, log_b = torch.zeros(4), torch.zeros(4)
    y = torch.tensor([1.0, float("nan"), -1.0, float("nan")])
    assert laplace(mu, log_b, y).item() == pytest.approx(1.0)
    out = torch.zeros(2, len(OUTPUTS))
    parts = loss(out, torch.tensor([float("nan")] * 2), torch.tensor([0.0, 0.0]), torch.tensor([False, True]))
    assert math.isfinite(parts["total"].item()) and parts["steer"].item() == 0.0


def test_steering_as_lateral_acceleration_turns_back_into_the_same_curvature():
    for curvature, speed in ((0.01, 20.0), (-0.05, 1.0), (0.0, 0.0)):
        assert curvature_of(lateral_accel(curvature, speed), speed) == pytest.approx(curvature)
