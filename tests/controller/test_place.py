"""Putting the car off its line: only where it can get back, and then it does."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.place import Spot, put, random_spot, way_back
from tests.scenes import Driver, Hole, Start, Thing, Walker, make


def drive(env, seconds: float = 8.0):
    """Drive on; how long until the car had been back on its line for a second (None: never), and the crash."""
    planner, began, since = env._planner, env.time, None
    while env.time < began + seconds:
        over = env.step(None)[2]
        s, error, _ = planner._last_projection
        merging = planner._merge.sample(s - planner._merge_start_s)[0] if planner._merge is not None else 0.0
        on_line = abs(merging) < 0.15 and abs(error - planner.line_shift - planner.merge_at(s)[0]) < 0.4
        since = (since if since is not None else env.time) if on_line else None
        if over or (since is not None and env.time - since >= 1.0):
            break
    return (None if since is None or env.time - since < 1.0 else since - began), env.crash


def test_the_car_is_put_where_it_is_asked_and_the_driver_brings_it_back():
    env = make("test_flat", start=Start(100.0, speed=13.0))
    for _ in range(50):
        env.step(None)
    spot = Spot(left=1.5, turn=6.0, speed=11.0)
    assert way_back(env, spot) == ""
    put(env, spot)
    planner = env._planner
    s, error, heading = planner._project(env.car.body.pos)
    forward = env.car.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    assert error == pytest.approx(1.5, abs=0.02)
    assert math.degrees(heading - math.atan2(forward[0], forward[2])) == pytest.approx(6.0, abs=0.1)
    assert float(np.hypot(env.car.body.vel[0], env.car.body.vel[2])) == pytest.approx(11.0, abs=0.01)
    back, crash = drive(env)
    assert crash is None and back is not None and back < 6.0


@pytest.mark.parametrize("world, at, speed", [("test_flat", 100.0, 13.0), ("test_bends", 60.0, 11.0),
                                              ("test_highway", 60.0, 26.8), ("test_hill", 80.0, 14.0),
                                              ("test_four_lane", 100.0, 19.0)])
def test_wherever_it_is_put_it_gets_back(world, at, speed):
    rng = np.random.default_rng(11)
    found = 0
    for k in range(8):
        env = make(world, start=Start(at + 15.0 * k, speed=speed))
        for _ in range(30):
            env.step(None)
        spot = random_spot(env, rng)
        if spot is None:
            continue
        found += 1
        put(env, spot)
        back, crash = drive(env)
        assert crash is None and back is not None, (world, k, spot)
    assert found >= 5


def test_at_speed_it_is_put_less_far_off():
    def most(speed):
        env = make("test_highway", start=Start(200.0, speed=speed))
        for _ in range(30):
            env.step(None)
        now = float(np.hypot(env.car.body.vel[0], env.car.body.vel[2]))
        return max(turn for turn in np.arange(0.0, 30.5, 1.0) if way_back(env, Spot(0.0, -turn, now)) == "")

    assert most(8.0) > most(26.8) + 3.0


def test_it_is_not_put_where_it_cannot_get_back():
    def why(spot=Spot(1.0, 2.0, 12.0), speed=13.0, at=100.0, world="test_flat", **what):
        env = make(world, start=Start(at, speed=speed), **what)
        for _ in range(30):
            env.step(None)
        return way_back(env, spot)

    assert why() == ""
    assert why(Spot(-4.0, 0.0, 12.0)) == "off the paving on its own side"
    assert why(Spot(5.5, 0.0, 12.0)) == "off the paving across the road"
    assert why(Spot(9.0, 0.0, 12.0)) == "too long a way back"
    assert why(Spot(0.5, 0.0, 30.0)) == "too fast for the road ahead"
    assert why(Spot(0.5, 0.0, 0.0), speed=0.0) == "standing"
    assert why(Spot(1.2, -6.0, 26.8), world="test_highway", speed=26.8, at=200.0) == "too sharp a way back"
    # Out in the other lane with a car coming, or beside someone at the kerb.
    assert why(Spot(3.2, 0.0, 12.0), drivers=[Driver(190.0, 3.6, 12.0)]) == "someone in the way"
    assert why(Spot(-1.2, 0.0, 12.0), walkers=[Walker(110.0, -3.0, -3.0)]) == "someone in the way"
    assert why(Spot(0.8, 0.0, 12.0), things=[Thing("cone", 125.0, 0.9)]) == "someone in the way"
    assert why(Spot(1.5, 0.0, 12.0), holes=[Hole(118.0, 1.0)]) == "a pothole in the way"
    # A red light or a stop sign coming up: it should be on its line before it has that to do.
    assert why(world="test_stop", at=130.0, speed=10.0, spot=Spot(0.8, 0.0, 10.0)) in ("a stop too near", "too fast for the stop ahead")


def test_what_the_driver_had_seen_is_kept():
    env = make("test_flat", start=Start(100.0, speed=13.0), walkers=[Walker(150.0, -5.0, -5.0)])
    for _ in range(80):
        env.step(None)
    truth = env._controller.leads.truth
    assert len(truth.known.uid) == 1
    put(env, Spot(0.6, 1.0, 12.0))
    env.step(None)
    assert len(truth.known.uid) == 1                    # (not half a second blind, as after a reset)
