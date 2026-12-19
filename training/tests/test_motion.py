from types import SimpleNamespace

import numpy as np
import pytest

from training import pid_plan
from training.one_road import Assisted
from training.pid_driver import LaneDriver


def test_expert_pose_only_changes_pose(monkeypatch):
    driver = Assisted.__new__(Assisted)
    driver.mode = "expert-pose"
    driver.teacher = SimpleNamespace(target=SimpleNamespace(road_lateral_error=1., road_heading_error=-.2))
    monkeypatch.setattr(LaneDriver, "accept", lambda self, outputs: outputs)
    plan = np.ones((1, pid_plan.SIZE), dtype="f")
    memory = np.ones((1, 256))
    result, state = driver.accept((plan, memory))
    np.testing.assert_array_equal(result[0, :2], [1., -2.])
    np.testing.assert_array_equal(result[:, 2:], plan[:, 2:])
    assert state is memory and plan[0, 1] == 1.


@pytest.mark.parametrize("mode", ["frame", "history", "motion", "gate"])
def test_streaming_matches_whole_drive(mode):
    torch = pytest.importorskip("torch")
    from training.motion_fit import Correction

    x = torch.randn(2, 14, 10)
    model = Correction(mode).eval()
    expected, _ = model(x)
    memory = None
    actual = []
    for frame in x.split(1, 1):
        out, memory = model(frame, memory)
        actual.append(out)
    torch.testing.assert_close(torch.cat(actual, dim=1), expected)
    if mode == "gate":
        assert (expected <= torch.maximum(x[..., :2], x[..., 5:7])).all()
        assert (expected >= torch.minimum(x[..., :2], x[..., 5:7])).all()


def test_motion_does_not_reward_flattening_real_changes():
    torch = pytest.importorskip("torch")
    from training.motion_fit import objective

    target = torch.tensor([[[.1, .2], [.3, .4]], [[1., .8], [1.2, 1.]]])
    biased = target + torch.tensor([[[1.]], [[-1.]]])
    torch.testing.assert_close(objective(biased, target, True), objective(biased, target, False))
    flat = torch.zeros_like(target)
    assert objective(flat, target, True) > objective(flat, target, False)


def test_only_training_roads_and_no_crossing_resets():
    torch = pytest.importorskip("torch")
    from training.motion_fit import batches

    def episode(seed, n):
        return seed, torch.full((n, 10), float(seed)), torch.zeros(n, 2)

    rows = [episode(102, 80), episode(801, 80), episode(102, 400), episode(701, 80)]
    short, long = batches(rows, (102, 701), "cpu")
    assert short[0].shape == (2, 80, 10)
    assert long[0].shape == (1, 400, 10)
    assert short[0][:, 0, 0].tolist() == [102., 701.]


def test_geometry_is_not_a_student_input():
    torch = pytest.importorskip("torch")
    from training.motion_fit import inputs

    plan = torch.arange(pid_plan.SIZE).float().view(1, -1)
    camera = torch.tensor([[.3, -.4]])
    state = torch.tensor([[.5, .1, -.2]])
    expected = torch.tensor([[0., 1., 3., 11., 19., .3, -.4, .5, .1, -.2]])
    torch.testing.assert_close(inputs(plan, camera, state), expected)


def test_spatial_pose_gradient_and_units():
    torch = pytest.importorskip("torch")
    from training.motion_fit import errors
    from training.near_field import Near, spatial_loss

    camera = Near("ground-contrast-spatial")
    logits = torch.zeros((2, 2, len(camera.bins)), requires_grad=True)
    target = torch.tensor([[1., -.3], [-1., .3]])
    spatial_loss(logits, target, camera.bins).backward()
    pred = camera.pose(-logits.grad)
    assert pred[0, 0] > 0 and pred[1, 0] < 0
    actual = torch.tensor([[[0., 0.], [1., torch.pi / 2]]])
    assert errors(actual, torch.zeros_like(actual)) == [.5, 4.5, 1., 9., .5, 4.5]


def test_only_complete_successful_returns_are_accepted():
    from training.motion_data import accepted

    report = dict(ended="time", violations=[], crash=None)
    trace = [(3., 0., 8.)] * 70 + [(0., 0., 8.)] * 10
    assert accepted(report, trace, "return")
    assert not accepted(report, trace[1:], "return")
    assert not accepted(report, trace[::-1], "return")
    assert not accepted(dict(report, crash={"kind": "wall"}), trace, "return")
    assert not accepted(dict(report, violations=["red"]), trace, "return")
    assert not accepted(report, trace, "student")
