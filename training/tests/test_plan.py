"""Check output units, missing geometry, and spectator-only plan alignment."""

from types import SimpleNamespace

import numpy as np
import pytest

from training import plan
from training.plan import road_state
from training.preview import CYAN, GREEN, WHITE, Preview, ribbon


def test_targets_keep_boundaries_spatial_when_car_is_stopped():
    device = SimpleNamespace(future_path=lambda: (np.zeros((33, 3)), np.zeros(33)),
                             lane_lines=lambda: (np.zeros((4, 33, 2)), np.full((2, 33, 2), np.nan)))
    labels = plan.targets(device)
    assert labels.shape == plan.SHAPE
    assert np.isnan(labels[:, 4]).all()
    assert (labels[:, 9:11] == 1).all()
    assert (labels[:, 11:] == 0).all()
    assert 30 < plan.METRES[-1] < 33


def test_missing_edges_do_not_mask_expert_controls_or_other_curves():
    torch = pytest.importorskip("torch")
    from training.episode import imitation

    y = torch.zeros(1, 2, 3 + plan.SIZE)
    y[0, 0] = torch.nan
    y[0, 1, 3+7] = torch.nan
    output = torch.ones_like(y, requires_grad=True)
    loss = imitation(output, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert not output.grad[0, 0].any()
    assert output.grad[0, 1, 0] and output.grad[0, 1, 3]
    assert not output.grad[0, 1, 3+7]


def test_preview_modes_and_capture_pose():
    frame = SimpleNamespace(position=np.array([10., 2., 10.]), axes=np.eye(3)[[2, 0, 1]])
    future = np.zeros(plan.SHAPE)
    future[:, 0] = plan.METRES
    future[:, 1] = 2
    future[:, 9:] = 1
    ref = np.zeros((33, 3))
    ref[plan.TIME_INDEX, 0] = plan.METRES
    preview = Preview()
    preview.update(frame, future, ref)
    env = SimpleNamespace(terrain=SimpleNamespace(get_height=lambda x, z, y: 0.))
    def points(color):
        rows = preview.vertices(env).reshape(-1, 7)
        return rows[np.all(np.isclose(rows[:, 3:], color), axis=1)]
    assert points(CYAN)[:, 0].mean() == pytest.approx(12)
    assert points(GREEN)[:, 0].mean() == pytest.approx(10)
    preview.cycle()
    assert not len(points(GREEN))
    preview.cycle()
    assert len(points(WHITE))
    preview.cycle()
    preview.cycle()
    assert preview.vertices(env) is None
    assert not ribbon(np.array([[0., 0.], [1., np.nan], [3., 4.]]), .1, WHITE, lambda x, z: 0.)


def test_plan_export_restores_metres_and_probabilities(tmp_path):
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from training.episode import DrivingModel, Policy, export_stream
    from training.sim import SCALARS, SIZE

    policy = Policy(16, planning=True, feedback=True)
    with torch.no_grad():
        policy.plan.weight.zero_()
        policy.plan.bias.fill_(1.)
    path = tmp_path / "plan.onnx"
    export_stream(path, DrivingModel(pretrained=False), policy)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    image = np.zeros((1, SIZE[1], SIZE[0], 3), dtype=np.uint8)
    future, = session.run(["plan"], dict(road=image, wide=image,
                                         scalars=np.zeros((1, len(SCALARS) + 2), dtype="f"),
                                         memory=np.zeros((1, 32), dtype="f")))
    assert future.shape == (1, *plan.SHAPE)
    np.testing.assert_allclose(future[0, 0, :9], plan.SCALE[:9])
    np.testing.assert_allclose(future[:, :, 9:], 1 / (1 + np.exp(-1)))


def test_tracking_steers_toward_path_and_can_keep_direct_pedals():
    future = np.zeros(plan.SHAPE)
    future[:, 0] = np.linspace(0., 30., len(future))
    future[:, 1] = future[:, 0] ** 2 / 100
    future[:, 2] = 8.
    right, accel, stop = plan.track(future, 10., 0., 1., False, pedals=False)
    assert 1.9 < right < 2.1
    assert (accel, stop) == (1., False)
    future[:, 1] *= -1
    assert plan.track(future, 10., 0., 1., False, pedals=True) == (-right, -2., False)


def test_tracking_short_path_preserves_steering_and_holds_stop():
    future = np.zeros(plan.SHAPE)
    assert plan.track(future, .1, .3, 1., False, pedals=True) == (.3, -.1, True)


def test_road_state_is_signed_and_drops_past_end():
    planner = SimpleNamespace(_last_projection=(50., 0., 0.), s=[0., 75.],
                              _curvatures_at=lambda stations: (stations - 60.) / 1000.)
    target = SimpleNamespace(road_lateral_error=-1.25, road_heading_error=.15)
    np.testing.assert_allclose(road_state(planner, target), [-1.25, .15, -.005, .005, np.nan])
