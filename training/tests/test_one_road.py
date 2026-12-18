from types import SimpleNamespace

import numpy as np
import pytest

from training.one_road import SECONDS, check_road, mix, perturbation, summarize
from training.pid_plan import SIZE
from training.sim import FPS


def test_assistance_separates_control_axes_without_changing_inputs():
    teacher = np.arange(SIZE)
    student = -teacher - 1
    lateral = mix(student, teacher, "learned-steering")
    speed = mix(student, teacher, "learned-speed")
    assert lateral[:3].tolist() == [-1, -2, 2]
    assert speed[:3].tolist() == [0, 1, -3]
    for column in (3, 6):
        np.testing.assert_array_equal(lateral[column::4], student[column::4])
        np.testing.assert_array_equal(speed[column::4], teacher[column::4])
    for column in (4, 5):
        np.testing.assert_array_equal(lateral[column::4], teacher[column::4])
        np.testing.assert_array_equal(speed[column::4], student[column::4])
    with pytest.raises(ValueError):
        mix(student, teacher, "joint")


def test_disturbance_is_repeatable_and_covers_the_drive():
    noise = perturbation(12)
    assert len(noise) >= int(SECONDS * FPS)
    assert np.max(abs(noise)) <= 1.6
    np.testing.assert_array_equal(noise, perturbation(12))
    assert not np.array_equal(noise, perturbation(13))


def test_controlled_road_excludes_signs():
    env = SimpleNamespace(world=SimpleNamespace(route=SimpleNamespace(maneuvers=[])),
                          _planner=SimpleNamespace(stops=[SimpleNamespace(kind="end")]))
    check_road(env)
    env._planner.stops.append(SimpleNamespace(kind="stop_sign"))
    with pytest.raises(ValueError):
        check_road(env)


def test_measurements_match_by_position():
    ref = np.array([[15., 0., 0., 0.], [25., 0., 10., 2.]])
    trace = np.array([[15., 0., 0., 0.], [20., -1.5, 5., 1.]])
    report = dict(ended="time", seconds=.2, mean_off=.75, worst_off=1.5)
    result = summarize(report, trace, ref)
    assert result["first_deviation_s"] == .2
    assert result["speed_mae"] == result["steering_deg_mae"] == 0


def test_absolute_speed_converts_only_speed_samples():
    torch = pytest.importorskip("torch")
    from training.pid_fit import Planner
    from training.pid_plan import decode
    from src.sim.control_api import VehicleState

    planner = Planner(absolute_speed=True)
    with torch.no_grad():
        planner.plan.weight.zero_()
        planner.plan.bias.zero_()
        planner.plan.bias[4::4] = 2.  # absolute target of 10 m/s
        pred, _ = planner(torch.zeros(1, 1568, 6, 16), torch.tensor([[[.5, 0., 0.]]]))
    result = decode(VehicleState(v_ego=15.), pred[0, 0].numpy(), distance_plan=True)
    np.testing.assert_allclose(result.future.speed, 10.)
    np.testing.assert_allclose(result.future.curvature, 0.)
    np.testing.assert_allclose(result.future.long_accel, 0.)
