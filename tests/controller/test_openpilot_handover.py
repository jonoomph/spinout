"""Who drives while openpilot starts, with a stand-in for openpilot itself."""

import pytest

from src.controllers.pid import PIDDriveController
from src.openpilot_bridge.stack import OpenpilotStackController
from src.sim.control_api import DriverCommand
from src.sim.environment import Environment


class FakeStack:
    """openpilot as the car sees it: a status, and nowhere for what is sent to it."""

    def __init__(self):
        self.status = {}

    def poll(self):
        return self.status

    def send_state(self, state):
        self.sent = state

    def send_frames(self, road, wide):
        pass


def drive(env, seconds, **command):
    until = env.time + seconds
    while env.time < until:
        env.step(DriverCommand(**{"steer": 0.0, "throttle": 0.0, "brake": 0.0, **command}), [])


@pytest.fixture
def handover(monkeypatch):
    """The built-in driver under way on a bendy road, and O just pressed."""
    env = Environment({"seed": 2, "world": "country", "weather": "dry", "traffic": 0.0, "animals": 0, "debris": 0,
                       "dt": 0.01, "substeps": 3, "realtime": False}, mode="train")
    env.reset(seed=2)
    builtin = PIDDriveController()
    env.attach_controller(builtin)
    builtin.enable()
    drive(env, 6.0)
    stack = FakeStack()
    openpilot = OpenpilotStackController(stack)
    env.attach_controller(openpilot)
    monkeypatch.setattr(openpilot.device, "image", lambda camera: None)
    openpilot.enable()
    openpilot.stand_in(builtin)
    assert openpilot.press_cruise()
    return env, stack, openpilot, builtin


def test_built_in_driver_goes_on_until_openpilot_is_ready(handover):
    env, _, openpilot, _ = handover
    worst = 0.0
    for _ in range(15):
        drive(env, 1.0)
        worst = max(worst, abs(env._telemetry.target.road_lateral_error))
    assert openpilot.controls_speed
    assert worst < 0.6
    assert env._telemetry.state.v_ego > 5.0


def test_openpilot_takes_over_when_it_engages(handover):
    env, stack, openpilot, builtin = handover
    drive(env, 1.0)
    stack.status = {"engageable": True, "active": True, "steer_request": True, "torque_cmd": 0.0, "accel_cmd": -2.0}
    speed = env._telemetry.state.v_ego
    drive(env, 1.5)
    assert openpilot.cruise_active and not openpilot.controls_speed and not builtin.enabled
    assert env._telemetry.state.v_ego < speed - 1.5


@pytest.mark.parametrize("command", [{"steer": 0.5}, {"brake": 0.5}])
def test_the_person_can_always_take_the_car(handover, command):
    env, _, openpilot, _ = handover
    drive(env, 1.0)
    before = env._telemetry.state
    drive(env, 0.5, **command)
    assert not openpilot.controls_speed
    after = env._telemetry.state
    if "steer" in command:
        assert after.steering_angle > before.steering_angle + 0.02
    else:
        assert after.v_ego < before.v_ego - 0.5


def test_s_gives_the_car_back_to_the_built_in_driver(handover):
    env, _, openpilot, builtin = handover
    drive(env, 1.0)
    env.attach_controller(builtin)
    builtin.enable()
    drive(env, 5.0)
    assert builtin.enabled and openpilot._env is None
    assert abs(env._telemetry.target.road_lateral_error) < 0.6


def test_steering_and_pedals_reach_the_car_while_openpilot_drives(handover):
    env, stack, openpilot, _ = handover
    stack.status = {"engageable": True, "active": True, "steer_request": True, "torque_cmd": 0.0, "accel_cmd": 0.0}
    drive(env, 1.0)
    before = env._telemetry.state
    drive(env, 0.5, steer=0.5, throttle=1.0)
    after = env._telemetry.state
    assert openpilot.cruise_active
    assert after.steering_angle > before.steering_angle + 0.02
    assert after.v_ego > before.v_ego + 0.3
    drive(env, 0.1, brake=0.5)
    assert not openpilot.cruise_active
