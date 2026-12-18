"""Recovery labels and camera training should not leak geometry into observations."""

from types import SimpleNamespace

import numpy as np
import pytest

from training.plan import ROAD_SCALE, SIZE, road_state


def test_road_state_is_signed_and_drops_past_end():
    planner = SimpleNamespace(_last_projection=(50., 0., 0.), s=[0., 75.],
                              _curvatures_at=lambda stations: (stations - 60.) / 1000.)
    target = SimpleNamespace(road_lateral_error=-1.25, road_heading_error=.15)
    np.testing.assert_allclose(road_state(planner, target), [-1.25, .15, -.005, .005, np.nan])


def test_visual_targets_do_not_depend_on_navigation_or_memory():
    torch = pytest.importorskip("torch")
    from training.episode import DrivingModel, Policy
    from training.sim import SCALARS
    from training.vision_fit import objective

    policy = Policy(16, planning=True, geometry=True)
    x = torch.randn(1, 4, 2 * DrivingModel.FEATURES + len(SCALARS))
    other = x.clone()
    other[..., -len(SCALARS):] = 0.
    a, state = policy(x)
    b, _ = policy(other, state)
    torch.testing.assert_close(a[..., -len(ROAD_SCALE):], b[..., -len(ROAD_SCALE):])
    assert a.shape[-1] == 3 + SIZE + len(ROAD_SCALE)
    y = torch.zeros_like(a)
    y[..., -1] = torch.nan
    loss = objective(a, y, True)
    assert loss.isfinite()
    loss.backward()
    assert policy.geometry.weight.grad[:-1].abs().sum() > 0
    assert not policy.geometry.weight.grad[-1].any()


def test_split_camera_matches_full_encoder():
    torch = pytest.importorskip("torch")
    from training.model import DrivingModel
    from training.vision_fit import split_camera

    camera = DrivingModel(False).road.eval()
    early, late = split_camera(camera)
    image = torch.randn(1, 3, 64, 128)
    with torch.no_grad():
        torch.testing.assert_close(late(early(image)), camera(image))
