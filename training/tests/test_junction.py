from types import SimpleNamespace

import numpy as np
import pytest

from training.junction_data import labels, project
from training.sim import Views

POSE = (np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))


def test_views_share_the_same_lane_pixels_and_project_forward():
    class Camera:
        def image(self, spec):
            return np.broadcast_to(np.arange(spec.height)[:, None, None], (spec.height, spec.width, 3))
    road, wide = Views(Camera())()
    tall, wide2 = Views(Camera(), full_road=True)()
    assert tall.shape == (288, 512, 3)
    np.testing.assert_array_equal(road, tall[-192:])
    np.testing.assert_array_equal(wide, wide2)
    np.testing.assert_allclose(project([0., 0., 10.], POSE), [[256, 144], [256, 96]])
    assert (project([0., 0., -10.], POSE) == -1).all()


def test_paint_is_independent_of_visible_light_and_reaction_delay():
    ref = ("junction", 9)
    stop = dict(kind="signal", s=35., ref=ref)
    route = SimpleNamespace(stops=[stop], points=[(0., 35.)], height=[0.], s=[35.])
    thing = SimpleNamespace(facing=True, shows=lambda t: "green" if t > 1 else "red",
                            aim=lambda t: [np.array([0., 3., 41.])])
    signs = SimpleNamespace(things={ref: thing}, can_see=lambda item, t: t < 3,
                            _blocking=lambda: SimpleNamespace(hides=lambda eye, pts: [False]))
    env = SimpleNamespace(world=SimpleNamespace(route=route), time=0., road_signs=signs)
    for t, expected in [(0., 2), (2., 4), (4., 0)]:
        env.time = t
        kind, distance, marks = labels(env, POSE, 15.)
        assert distance == 20. and kind == expected
        assert (marks[0] == -1).all() == (kind == 0)
    assert labels(env, POSE, 36.)[:2] == (0, -1.)


def test_detector_crop_geometry_and_empty_frames():
    torch = pytest.importorskip("torch")
    from training.junction import CELLS, GRID, locations, point, detection_loss, pixel_error

    marks = torch.tensor([[[[260., 68.], [252., 84.]], [[260., 180.], [-1., -1.]]]])
    cells = locations(marks)
    assert locations(marks, cropped=True)[0, 0, 0] == -1
    assert cells[0, 0, 0] >= 0
    # The upper-left wide cell is close to the missing-label sentinel (-1, -1).
    assert pixel_error(torch.tensor([CELLS]), marks[:, 1]).isinf().all()
    torch.testing.assert_close(point(cells[0, 0] + torch.tensor([0, CELLS])),
                               torch.tensor([[0., 260., 68.], [1., 252., 84.]]))
    output = (torch.zeros(1, 5, GRID), torch.zeros(1, GRID))
    assert detection_loss(output, torch.tensor([0]), torch.full_like(cells, -1), torch.tensor([-1.])).isfinite()


def test_objects_change_no_lane_or_pedal_output():
    torch = pytest.importorskip("torch")
    from training.junction import JunctionDriver, GRID

    def base(road, wide, state, memory):
        assert road.shape[1] == 192
        return road, wide, state, memory

    def detector(x):
        assert x.shape[1] == 480
        scores = torch.zeros(1, 5, GRID)
        scores[:, 1, 1] = 5.
        return scores, torch.zeros(1, GRID)

    driver = JunctionDriver(base, detector, [1, 1])
    tall = torch.randn(1, 288, 512, 3)
    inputs = (torch.randn(1, 192, 512, 3), torch.randn(1, 3), torch.randn(1, 4))
    *plans, objects = driver(tall, *inputs)
    assert objects[0, 0] == 2 and objects[0, 4] == -1
    for a, b in zip(plans, base(tall[:, -192:], *inputs), strict=True):
        torch.testing.assert_close(a, b)
