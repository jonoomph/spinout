"""Reverse gear: each car's own ratio, engaged only at a standstill."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.sim.control_api import DriverCommand
from src.sim.environment import Environment

CARS = json.loads((Path(__file__).resolve().parents[2] / "data" / "cars.json").read_text())


def _env(car_index: int = 0) -> Environment:
    env = Environment({"flat": True, "car_index": car_index, "sun_time_hours": 12.0, "traffic": None}, mode="train")
    env.reset(seed=1)
    return env


def _forward_speed(env) -> float:
    forward = env.car.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    return float(np.dot(env.car.body.vel, forward))


def _run(env, seconds: float, throttle: float = 0.0, brake: float = 0.0) -> None:
    for _ in range(int(round(seconds / env.dt))):
        env.step(DriverCommand(throttle=throttle, brake=brake), [])


def test_every_car_has_its_own_reverse_ratio():
    for car in CARS:
        engine = car["engine"]
        ratio = engine["reverse_ratio"]
        # A reverse gear is about as short as first: never a tall gear.
        assert 0.55 * engine["gear_ratios"][0] < ratio < 1.25 * engine["gear_ratios"][0], car["model"]


def test_reverse_drives_the_car_backwards_and_brakes_stop_it():
    env = _env()
    _run(env, 1.0, brake=1.0)
    assert env.car.select_reverse(True) and env.car.in_reverse
    _run(env, 3.0, throttle=1.0)
    assert _forward_speed(env) < -3.0
    assert env.car.current_gear == -1
    _run(env, 6.0, brake=1.0)
    assert abs(_forward_speed(env)) < 0.2
    assert env.car.select_reverse(False) and not env.car.in_reverse
    _run(env, 3.0, throttle=1.0)
    assert _forward_speed(env) > 3.0 and env.car.current_gear >= 1


def test_the_gearbox_will_not_change_direction_while_rolling():
    env = _env()
    _run(env, 4.0, throttle=1.0)
    assert _forward_speed(env) > 5.0
    assert not env.car.select_reverse(True) and not env.car.in_reverse
    _run(env, 8.0, brake=1.0)
    assert env.car.select_reverse(True)
    _run(env, 3.0, throttle=1.0)
    assert not env.car.select_reverse(False) and env.car.in_reverse


@pytest.mark.slow
@pytest.mark.parametrize("car_index", [0, 3])
def test_reverse_tops_out_where_the_engine_runs_out_of_revs(car_index):
    env = _env(car_index)
    car = env.car
    _run(env, 1.0, brake=1.0)
    assert car.select_reverse(True)
    _run(env, 12.0, throttle=1.0)
    train = car.powertrain
    radius = next(w.radius for w in car.wheels if w.is_driven)
    limit = train.max_rpm * 2.0 * math.pi / 60.0 / (train.reverse_ratio * train.final_drive) * radius
    # One gear and a rev limiter: it gets close to that speed and no faster.
    assert -1.03 * limit < _forward_speed(env) < -0.8 * limit
    assert 20.0 < limit * 2.237 < 60.0                          # mph: what real cars manage in reverse
