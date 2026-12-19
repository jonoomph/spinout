from types import SimpleNamespace

import numpy as np
import pytest

from training import pid_plan
from training.perception_data import STATIONS, TEST, TRAIN, VALIDATION, lane_geometry
from training.pid_driver import LanePreview


def test_geometry_in_vehicle_axes_and_missing_edges():
    s = np.arange(41.)
    points = np.stack((np.zeros_like(s), s), 1)
    lines = np.full((len(s), 4, 3), np.nan)
    lines[:, 1] = np.column_stack((s * 0 - 1.75, s * 0, s))
    route = SimpleNamespace(s=s, points=points, lines=lines)
    center, left, right = lane_geometry(route, 0., [-1., 0.], 0.)
    np.testing.assert_array_equal(center[:-1], 1.)
    np.testing.assert_array_equal(left[:-1], -.75)
    assert np.isnan(right).all() and np.isnan(center[-1])
    turn = lane_geometry(route, 0., [0., 0.], np.radians(30))
    np.testing.assert_allclose(turn[0, :-1], -.5 * STATIONS[:-1], atol=1e-6)
    assert not (set(TRAIN) & set(VALIDATION + TEST) or set(VALIDATION) & set(TEST))


def test_preview_uses_predicted_edges_at_arc_stations():
    preview = LanePreview()
    assert preview.cycle() == "Model only"
    assert "edges" in preview.cycle()
    frame = SimpleNamespace(lanes=np.stack((STATIONS * 0, STATIONS * 0 - 1.5, STATIONS * 0 + 1.6)))
    left, right = preview.boundaries(frame, (.9 * pid_plan.METRES)[:, None])
    np.testing.assert_allclose(left[:, 0], .9 * STATIONS)
    np.testing.assert_allclose(left[:, 1], -1.5)
    np.testing.assert_allclose(right[:, 1], 1.6)


def test_fit_preserves_sign_and_units_of_straight_and_constant_bend():
    torch = pytest.importorskip("torch")
    from training.perception import curve_fit, reference_geometry

    plan = torch.zeros(2, pid_plan.SIZE)
    plan[:, 0] = torch.tensor([.35, -.5])
    plan[:, 1] = torch.tensor([.2, -.2])
    plan[1, 3::4] = .10
    observations = reference_geometry(plan)
    fitted = observations @ curve_fit().T
    torch.testing.assert_close(fitted[:, :2], plan[:, :2], atol=.001, rtol=.01)
    torch.testing.assert_close(fitted[:, 2:], plan[:, 3::4], atol=.002, rtol=.02)


def test_both_camera_feature_maps_contribute_and_missing_labels_are_masked():
    torch = pytest.importorskip("torch")
    from training.perception import LaneReader, objective

    model = LaneReader().eval()
    x = torch.randn(2, 640, 12, 32, requires_grad=True)
    pred, errors = model(x)
    pred.retain_grad()
    y = torch.zeros_like(pred)
    y[:, -1] = torch.nan
    objective(pred, y, model.scale).backward()
    assert pred.grad[:, -1].abs().sum() == 0
    assert all(g.abs().sum() > 0 for g in x.grad.chunk(2, 1))
    assert (errors > 0).all()


def test_memory_stream_matches_continuous_drive():
    torch = pytest.importorskip("torch")
    from training.perception import History

    model = History().eval()
    x = torch.randn(2, 13, 2 + 3 * len(STATIONS))
    state = torch.randn(2, 13, 3)
    expected, _ = model(x, state)
    memory = None
    rows = []
    for image, sensor in zip(x.split(1, 1), state.split(1, 1)):
        output, memory = model(image, sensor, memory)
        rows.append(output)
    torch.testing.assert_close(torch.cat(rows, 1), expected)
    torch.testing.assert_close(expected[..., 2:], x[..., 2:])
