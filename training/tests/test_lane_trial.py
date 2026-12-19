from types import SimpleNamespace

import numpy as np
import pytest

from training.lane_trial import STATIONS, lane_targets


def test_lane_targets_in_camera_frame_and_missing_edge():
    s = np.arange(61.)
    x = np.full_like(s, .5)
    lines = np.full((len(s), 4, 3), np.nan)
    lines[:, 1] = np.column_stack((x - 1.8, np.zeros_like(s), s))
    route = SimpleNamespace(s=s, points=np.column_stack((x, s)), lines=lines,
                            height=np.zeros_like(s))
    env = SimpleNamespace(world=SimpleNamespace(route=route),
                          _planner=SimpleNamespace(_last_projection=(0., 0., 0.)))
    forward, right, up = np.eye(3)[[2, 0, 1]]
    device = SimpleNamespace(env=env, pose=lambda: (np.zeros(3), forward, right, up))
    center, left, missing = lane_targets(device).reshape(3, -1) * (2 + .12 * STATIONS)
    np.testing.assert_allclose(center, .5, atol=1e-6)
    np.testing.assert_allclose(left, -1.3, atol=1e-6)
    assert np.isnan(missing).all()


def test_missing_lane_targets_cannot_supply_gradients():
    torch = pytest.importorskip("torch")
    from training.lane_fit import lane_loss

    pred = torch.tensor([1., -1.], requires_grad=True)
    lane_loss(pred, torch.tensor([float("nan"), 2.])).backward()
    assert pred.grad[0] == 0 and pred.grad[1] < 0
    assert lane_loss(pred, torch.full_like(pred, float("nan"))).item() == 0.


@pytest.mark.parametrize("name", ["control", "camera", "lanes", "both"])
def test_trial_gradient_paths(monkeypatch, name):
    torch = pytest.importorskip("torch")
    from training.lane_fit import Trial
    from training.pid_fit import Planner
    from training.pid_plan import SIZE

    weights = Planner(absolute_speed=True).state_dict()
    monkeypatch.setattr(torch, "load", lambda *a, **kw: weights)
    tail = torch.nn.BatchNorm2d(784)
    model = Trial(tail, name)
    maps = torch.randn(2, 1568, 6, 16)
    state = torch.randn(2, 3)
    y = torch.randn(2, SIZE + 3 * len(STATIONS))
    model.training_step((maps, state, y), 0).backward()
    assert not tail.training
    assert (tail.weight.grad is not None) == (name in ("camera", "both"))
    assert (model.lanes.weight.grad is not None) == (name in ("lanes", "both"))
    assert model.planner.lstm.weight_ih_l0.grad is not None
