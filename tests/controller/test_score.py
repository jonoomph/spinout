"""What a choice costs: the right one has to come out cheapest, and ordinary driving free."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.control_api import DriverCommand
from src.sim.score import NEAR_SHARE, DriveScore, air_between as _air, arc as _arc
from tests.scenes import Driver, Start, Walker, make

HARD, BRAKE = DriverCommand(brake=1.0), DriverCommand(brake=0.4)
COAST, GAS = DriverCommand(brake=0.03), DriverCommand(throttle=0.6)
AT_13 = Start(100.0, speed=13.0)


def score(world="test_flat", choice=None, at=2.0, held=2.0, seconds=8.0, **what) -> DriveScore:
    """The built-in driver up to ``at``, ``choice`` for ``held`` seconds, then the driver again."""
    env = make(world, **what)
    while env.time < at - 1e-6:
        env.step(None)
    result = DriveScore(env)
    until = env.time + seconds
    while env.time < until - 1e-6:
        over = env.step(choice if env.time < at + held - 1e-6 else None)[2]
        result.step()
        if over:
            break
    result.finish(until)
    return result


def stepping_out():
    return {"start": AT_13, "walkers": [Walker(170.0, -4.0, 0.0, speed=1.2, go=45.0)]}


def test_driving_on_is_free_and_standing_still_is_not():
    assert score(start=AT_13).total < 0.1
    stopped = score(start=AT_13, choice=HARD, held=8.0)
    # The seconds stood, and the getting back up to speed that is still to come.
    assert 9.0 < stopped.parts["lost"] < 12.0


def test_ending_slower_costs_the_getting_back_up_to_speed():
    # Braked to a stand in two seconds, and the stretch ends there: more is lost than its two
    # seconds, and about what is lost when it runs on until the car is back up to speed.
    short = score(start=AT_13, choice=HARD, held=2.0, seconds=2.0)
    long = score(start=AT_13, choice=HARD, held=2.0, seconds=14.0)
    assert short.parts["lost"] > 3.0
    assert short.parts["lost"] == pytest.approx(long.parts["lost"], abs=1.0)
    assert short.finish(short.env.time) == short.total              # asked twice, charged once


def test_a_slower_way_back_to_the_road_is_not_time_lost():
    from src.sim.place import Spot, put, way_back

    env = make("test_flat", start=AT_13)
    while env.time < 2.0 - 1e-6:
        env.step(None)
    spot = Spot(left=1.5, turn=12.0, speed=13.0)     # headed away from its line: turned back firmly, and slower
    assert way_back(env, spot) == ""
    put(env, spot)
    result = DriveScore(env)
    slowed, against_the_road = False, 0.0
    until = env.time + 8.0
    while env.time < until - 1e-6:
        env.step(None)
        result.step()
        plan = env._planner.speed
        road = float(np.interp(env._planner._last_projection[0], plan.s, plan.cap))
        slowed = slowed or result._top() < road - 1.0
        speed = float(np.hypot(env.car.body.vel[0], env.car.body.vel[2]))
        against_the_road += env.dt * (1.0 - min(speed / road, 1.0))
    result.finish(until)
    assert slowed and result.parts["penalties"] == 0.0
    # (Against the road's own speed it had lost two thirds of a second by then.)
    assert result.parts["lost"] < 0.35 < 0.5 < against_the_road


def test_nothing_is_gained_by_going_too_fast():
    fast = score(start=AT_13, choice=GAS)
    assert fast.parts["lost"] < 0.05 and fast.total > 0.5


def test_with_someone_in_the_way_braking_is_cheapest():
    brake, coast, gas = (score(choice=c, **stepping_out()) for c in (BRAKE, COAST, GAS))
    assert brake.total < coast.total < gas.total
    assert brake.parts["near"] == 0.0 and brake.parts["penalties"] == 0.0
    assert coast.parts["near"] > 1.0 and coast.parts["penalties"] == 0.0        # (missed, but only just)
    assert gas.parts["penalties"] == 1000.0
    assert coast.parts["near"] <= NEAR_SHARE * 1000.0


def test_with_someone_waiting_at_the_kerb_driving_on_is_cheapest():
    waiting = {"start": AT_13, "walkers": [Walker(170.0, -4.0, -4.0)]}
    on, brake = score(**waiting), score(choice=BRAKE, **waiting)
    assert on.total < 0.1 < 2.0 < brake.total


def test_a_crash_loses_the_rest_of_the_drive():
    hit = score(choice=GAS, **stepping_out())
    assert hit.env.time < 9.0 and hit.parts["lost"] > 3.0


def test_running_into_the_car_ahead_is_dearer_than_following_it():
    slow = {"start": AT_13, "drivers": [Driver(125.0, 0.0, 6.0, cap=6.0)]}
    follow, gas = score(**slow), score(choice=GAS, **slow)
    assert follow.parts["near"] == 0.0 and follow.parts["penalties"] == 0.0
    assert gas.parts["penalties"] >= 400.0 and gas.total > 50.0 * follow.total


@pytest.mark.parametrize("world", ["test_flat", "test_bends"])
def test_traffic_coming_the_other_way_is_no_near_miss(world):
    coming = [Driver(s, 3.6, 12.0) for s in (130.0, 160.0, 190.0)]
    assert score(world, at=0.5, seconds=12.0, start=Start(40.0, speed=11.0), drivers=coming).parts["near"] == 0.0


def test_the_car_is_carried_on_round_the_bend_it_is_on():
    env = make("test_flat", start=AT_13, drive=False)
    for _ in range(100):
        env.step(DriverCommand(steer=0.25, throttle=0.2))
    pos, vel, yaw, *_ = env._ego_box()
    rate = float(env._telemetry.state.yaw_rate)
    x, z, heading = _arc(float(pos[0]), float(pos[2]), float(vel[0]), float(vel[2]), yaw, rate, np.array([0.8]))
    straight = np.array([pos[0] + 0.8 * vel[0], pos[2] + 0.8 * vel[2]])
    for _ in range(80):
        env.step(DriverCommand(steer=0.25, throttle=0.2))
    pos, _, yaw, *_ = env._ego_box()
    there = np.array([pos[0], pos[2]])
    off = float(np.hypot(*(there - np.array([x[0], z[0]]))))
    # (Its turn is still tightening; taken the wrong way round it would be twice as far off as straight on.)
    assert abs(rate) > 0.05 and off < 0.5 * float(np.hypot(*(there - straight)))
    assert math.cos(heading[0] - yaw) > 0.99


def test_the_air_between_two_boxes():
    box = (0.0, 0.0, 0.0, 2.0, 1.0)                                  # 4 m long, 2 m wide, pointing along z
    assert _air(*box, 0.0, 5.0, 0.0, 2.0, 1.0) == pytest.approx(1.0)
    assert _air(*box, 3.0, 0.0, math.pi / 2, 1.5, 0.5) == pytest.approx(0.5)
    assert _air(*box, 0.5, 1.0, 0.4, 2.0, 1.0) < 0.0
