"""The drive controller follows the speed plan with the pedals."""

import math

import numpy as np
import pytest

from src.controllers.longitudinal import PedalModel
from src.controllers.pid import PIDDriveController
from src.sim.control_api import DriverCommand
from src.sim.environment import Environment
from tests.helpers import configure_flat_drive_line

MPH = 0.44704


def _env(stops=(), speed_mph=35.0, start_z=20.0):
    env = Environment({"flat": True, "dt": 0.01, "substeps": 3}, mode="train")
    env.reset(seed=1)
    center_x = configure_flat_drive_line(env, speed_mph=speed_mph)
    env.plan["stops"] = [dict(s) for s in stops]
    env._planner.set_plan(env.plan["drive_line"], env.plan["speed_limits"], env.plan)
    env.car.body.pos[0] = center_x
    env.car.body.pos[2] = start_z
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    return env, controller


def _run(env, seconds, command=None):
    rows = []
    for _ in range(int(seconds / env.dt)):
        env.step(command)
        tel = env._telemetry
        rows.append((env.time, env.car.body.pos[2], tel.state.v_ego, tel.target.speed, env.car.accel, env.car.brake))
    return np.array(rows)


def _smooth_accel_and_jerk(rows, dt, window=0.3):
    w = int(window / dt)
    kernel = np.ones(w) / w
    v = np.convolve(rows[:, 2], kernel, mode="valid")
    a = np.convolve(np.gradient(v, dt), kernel, mode="valid")
    return a, np.gradient(a, dt)


def test_pedal_model_matches_the_car():
    env, controller = _env()
    model = controller.speed.model_for(env.car)
    assert isinstance(model, PedalModel)
    assert model.mass == pytest.approx(env.car.body.mass)
    assert 8.0 < model.brake_decel < 25.0
    assert all(a > 0.3 for a in model.full_accel)
    assert model.resistance(0.0) == 0.0
    assert model.resistance(30.0) > model.resistance(10.0) > 0.0


@pytest.fixture(scope="module")
def stop_sign_drive():
    """Pull away, cruise, stop at a sign 300 m on, wait, and pull away again."""
    env, controller = _env(stops=[{"s": 300.0, "kind": "stop_sign", "dwell": 1.5}])
    rows = _run(env, 42.0)
    return env, rows


@pytest.mark.slow
def test_drive_tracks_the_planned_speed(stop_sign_drive):
    _, rows = stop_sign_drive
    moving = rows[(rows[:, 0] > 2.0)]
    assert np.abs(moving[:, 2] - moving[:, 3]).max() < 0.6
    cruise = rows[(rows[:, 1] > 150.0) & (rows[:, 1] < 200.0)]
    assert cruise[:, 2].mean() == pytest.approx(35.0 * MPH, abs=0.25)


def test_drive_stops_at_the_sign_and_moves_on(stop_sign_drive):
    env, rows = stop_sign_drive
    target = 300.0 - env._planner.config.stop_setback_m
    still = rows[(np.abs(rows[:, 2]) < 0.05) & (rows[:, 0] > 5.0)]
    assert still.size, "the car never stopped"
    assert np.abs(still[:, 1] - target).max() < 0.5
    assert still[-1, 0] - still[0, 0] >= 1.0
    assert rows[-1, 1] > 320.0
    stop = env._planner.stops[0]
    assert stop.cleared and not stop.ran


def test_drive_is_comfortable(stop_sign_drive):
    env, rows = stop_sign_drive
    limits = env._planner.comfort
    accel, jerk = _smooth_accel_and_jerk(rows, env.dt)
    assert accel.max() < limits.accel + 0.25
    assert accel.min() > -limits.decel - 0.25
    assert np.abs(jerk).max() < limits.jerk + 1.0


def test_drive_never_uses_both_pedals(stop_sign_drive):
    _, rows = stop_sign_drive
    assert not np.any((rows[:, 4] > 0.01) & (rows[:, 5] > 0.01))


def test_driver_pedals_take_over_while_pressed():
    env, _ = _env()
    _run(env, 6.0)
    rows = _run(env, 1.0, DriverCommand(brake=0.5))
    assert rows[-1, 5] == pytest.approx(0.5)
    assert rows[-1, 4] == 0.0
    v_after_brake = rows[-1, 2]
    rows = _run(env, 4.0)
    # Released: the controller picks the plan back up.
    assert rows[-1, 2] > v_after_brake + 1.0
    assert rows[-1, 5] == 0.0


@pytest.mark.slow
def test_telemetry_reports_the_upcoming_stop():
    env, _ = _env(stops=[{"s": 300.0, "kind": "stop_sign"}])
    _run(env, 15.0)
    target = env._telemetry.target
    expected = 300.0 - env._planner.config.stop_setback_m - env.car.body.pos[2]
    assert target.stop_kind == "stop_sign"
    assert target.stop_distance == pytest.approx(expected, abs=1.0)
    obs = env._telemetry.as_observation()
    assert "stop_distance" in obs["target"] and "distance" in obs["future"]
    assert math.isfinite(obs["state"]["pitch"])


def test_a_trim_left_from_hard_braking_does_not_hold_the_car_at_rest():
    """Stopped short of where the plan said (as for someone in the road), the car still pulls away."""
    from types import SimpleNamespace

    from src.controllers.longitudinal import SpeedController
    from src.sim.control_api import FuturePreview, PlannerTarget, TelemetrySnapshot, VehicleState

    speed = SpeedController()
    speed._integral = -1.2                 # as braking hard for someone leaves it
    pull_away = FuturePreview(speed=tuple(0.01 + 0.06 * i * i for i in range(10)),
                              long_accel=tuple(0.1 * i for i in range(10)), dt=0.1)
    telemetry = TelemetrySnapshot(state=VehicleState(v_ego=0.0, pitch=0.018),
                                  target=PlannerTarget(speed=0.01, long_accel=0.0), future=pull_away)
    car = SimpleNamespace()
    throttle = brake = 0.0
    for _ in range(10):
        throttle, brake = speed.step(telemetry, car, 0.1)
    assert throttle > 0.0 and brake == 0.0


def test_pulling_away_downhill_lets_go_of_the_brake():
    """On a downhill grade the slope gives more than the plan asks to pull away, but only once
    the car rolls: a touch of brake kept for it held the car at a green light for good."""
    from types import SimpleNamespace

    from src.controllers.longitudinal import SpeedController
    from src.sim.control_api import FuturePreview, PlannerTarget, TelemetrySnapshot, VehicleState

    speed = SpeedController()
    speed._brake = 0.3                     # as holding at the light leaves it
    pull_away = FuturePreview(speed=tuple(0.013 + 0.01 * i * i for i in range(12)),
                              long_accel=tuple(0.1 * i for i in range(12)), dt=0.1)
    telemetry = TelemetrySnapshot(state=VehicleState(v_ego=0.013, pitch=-0.085),   # about 5 degrees down
                                  target=PlannerTarget(speed=0.013, long_accel=0.0), future=pull_away)
    car = SimpleNamespace()
    brake = 1.0
    for _ in range(40):
        _, brake = speed.step(telemetry, car, 0.1)
    assert speed.last_request > 0.0 and brake == 0.0


def test_a_car_rolling_slowly_over_its_line_is_braked_to_a_stand():
    """So slow a roll asked for less braking than was worth touching the pedal for: cars crept
    two metres over the line at red lights."""
    from types import SimpleNamespace

    from src.controllers.longitudinal import SpeedController
    from src.sim.control_api import FuturePreview, PlannerTarget, TelemetrySnapshot, VehicleState

    still = FuturePreview(speed=(0.0,) * 12, long_accel=(0.0,) * 12, dt=0.1)
    telemetry = TelemetrySnapshot(state=VehicleState(v_ego=0.15, pitch=0.0),
                                  target=PlannerTarget(speed=0.0, long_accel=0.0, stop_distance=0.0), future=still)
    speed, brake = SpeedController(), 0.0
    for _ in range(20):
        _, brake = speed.step(telemetry, SimpleNamespace(), 0.1)
    assert speed.holding and brake == speed.gains.hold_brake


def test_a_yellow_is_carried_on_through_only_if_the_line_is_reached_in_time():
    """A car too near for a gentle stop, but slowing for a turn, reached the line at red."""
    from src.sim.speed_plan import SpeedPlanner, StopPoint

    def stops(cap_at_line, ahead, v):
        light = StopPoint(100.0, kind="signal", state_fn=lambda t: "yellow" if t > 0.05 else "green")
        planner = SpeedPlanner()
        s = np.arange(0.0, 301.0, 1.0)
        planner.set_route(s, np.where(s < 95.0, 20.0, cap_at_line), [light])
        planner.update(100.0 - ahead, v, 0.0, 0.0, following=False)          # green: the plan is to drive on
        planner.update(100.0 - ahead, v, 0.0, 0.1, following=True)
        return light.stopping

    assert not stops(20.0, 33.0, 14.0)       # 2.4 s away, and 3 m/s^2 to stop: on through
    assert stops(5.0, 33.0, 14.0)            # the same, but slowing to 5 m/s for a turn: it stops
    assert not stops(5.0, 15.0, 14.0)        # 6.5 m/s^2: too near to stop, whatever the light will do
    assert stops(20.0, 60.0, 14.0)           # far enough to stop gently
