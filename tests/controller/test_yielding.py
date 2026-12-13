"""Giving way: stop short of whoever will be in the car's path, as hard as it takes."""

from __future__ import annotations

import numpy as np
import pytest

from src.controllers.yielding import Users, Yielder
from src.sim.speed_plan import SpeedPlanner

PERSON, CYCLIST, VEHICLE = 5, 6, 4


def _users(*rows):
    """Rows of (uid, kind, ahead, beside, speed, cross[, along, across])."""
    out = []
    for r in rows:
        uid, kind, ahead, beside, speed, cross = r[:6]
        along, across = (r[6], r[7]) if len(r) > 6 else ((2.3, 0.9) if kind == VEHICLE else (0.3, 0.3))
        out.append((uid, kind, ahead, beside, along, across, speed, cross))
    a = np.array(out, dtype=float)
    return Users(uid=a[:, 0].astype(int), kind=a[:, 1].astype(int), ahead=a[:, 2], beside=a[:, 3],
                 along=a[:, 4], across=a[:, 5], speed=a[:, 6], cross=a[:, 7])


def test_someone_crossing_well_ahead_is_stopped_for_gently():
    y = Yielder()
    stops, cap = y.step(_users((1, PERSON, 40.0, -3.0, 0.0, 1.4)), v=12.0, want=13.0)
    assert stops[1] == pytest.approx(40.0 - 0.3 - y.gains.gap)
    assert cap is None                                     # the plan brakes, comfortably
    assert "giving way" in y.reason


def test_someone_stepping_out_close_gets_the_brakes_at_once():
    y = Yielder()
    stops, cap = y.step(_users((1, PERSON, 12.0, -1.5, 0.0, 1.5)), v=15.0, want=15.0)
    assert 1 in stops and cap is not None
    assert cap == -y.gains.max_brake
    assert "braking hard" in y.reason
    # Further off, less: the braking matches how near they are.
    _, cap_far = Yielder().step(_users((1, PERSON, 30.0, -1.5, 0.0, 1.5)), v=15.0, want=15.0)
    assert cap_far is not None and cap < cap_far < 0.0


def test_people_walking_along_the_pavement_are_no_reason_to_stop():
    stops, cap = Yielder().step(_users((1, PERSON, 25.0, -4.0, 1.4, 0.0), (2, PERSON, 40.0, 4.5, -1.2, 0.0)),
                                v=11.0, want=11.0)
    assert stops == {} and cap is None


def test_too_far_from_the_path_to_reach_it_in_time():
    stops, _ = Yielder().step(_users((1, PERSON, 50.0, -9.0, 0.0, 1.0)), v=15.0, want=15.0)
    assert stops == {}


def test_past_before_they_get_there():
    # Will reach the path in 3.6 s; the car is past them in 1 s.
    stops, _ = Yielder().step(_users((1, PERSON, 15.0, -5.5, 0.0, 1.0)), v=15.0, want=15.0)
    assert stops == {}


def test_a_cyclist_riding_ahead_is_followed_not_stopped_for():
    stops, _ = Yielder().step(_users((1, CYCLIST, 30.0, 0.2, 5.0, 0.0, 0.85, 0.4)), v=10.0, want=13.0)
    assert stops == {}


def test_a_vehicle_crossing_the_path_is_given_way_to_but_not_one_going_along_it():
    crossing = _users((7, VEHICLE, 25.0, -6.0, 0.0, 6.0, 0.9, 2.3))
    stops, _ = Yielder().step(crossing, v=10.0, want=12.0)
    assert 7 in stops
    along = _users((8, VEHICLE, 25.0, 0.0, 8.0, 0.0))
    assert Yielder().step(along, v=10.0, want=12.0)[0] == {}


def test_waiting_at_rest_until_they_are_across():
    y = Yielder()
    # Standing still, someone stepping into the path just ahead: wait.
    assert 1 in y.step(_users((1, PERSON, 5.0, -1.0, 0.0, 1.4)), v=0.0, want=11.0)[0]
    # Past the middle and walking on: by the time the car gets there they are clear.
    assert y.step(_users((1, PERSON, 5.0, 0.5, 0.0, 1.4)), v=0.0, want=11.0)[0] == {}
    # Nearly across and walking away from the path: go.
    assert y.step(_users((1, PERSON, 5.0, 3.0, 0.0, 1.4)), v=0.0, want=11.0)[0] == {}


def _planner():
    sp = SpeedPlanner()
    s = np.linspace(0.0, 400.0, 401)
    sp.set_route(s, np.full_like(s, 13.0))
    return sp


def test_the_plan_stops_short_of_them_and_goes_when_they_have_gone():
    sp = _planner()
    sp.update(0.0, 13.0, 0.0, 0.0, following=True)
    assert sp.profile.speed_at(80.0) > 12.0
    sp.set_hazards({1: 80.0})
    sp.update(0.0, 13.0, 0.0, 0.1, following=True)
    assert sp.profile.speed_at(80.0) == pytest.approx(0.0, abs=0.05)
    assert sp.status.stop_kind == "yield" and sp.status.stop_distance == pytest.approx(80.0)
    # Standing there, it is not let go of by itself...
    for k in range(20):
        sp.set_hazards({1: 80.0})
        sp.update(80.0, 0.0, 0.0, 1.0 + 0.1 * k, following=True)
    assert sp.target(80.0)[0] == 0.0
    # ...only when they have gone.
    sp.set_hazards({})
    sp.update(80.0, 0.0, 0.0, 4.0, following=True)
    assert sp.profile.speed_at(120.0) > 5.0


def test_a_stop_that_moves_with_them_redraws_the_plan():
    sp = _planner()
    sp.set_hazards({1: 80.0})
    sp.update(0.0, 13.0, 0.0, 0.0, following=True)
    before = sp.replans
    sp.set_hazards({1: 80.2})
    sp.update(0.5, 13.0, 0.0, 0.1, following=True)
    assert sp.replans == before                       # a fidget is not worth a new plan
    sp.set_hazards({1: 70.0})
    sp.update(1.0, 13.0, 0.0, 0.2, following=True)
    assert sp.replans == before + 1
    assert sp.profile.speed_at(70.0) == pytest.approx(0.0, abs=0.05)


def test_hard_braking_that_will_stop_in_time_is_not_a_reason_to_swerve():
    # Someone standing in the car's path. Close enough to brake hard, but the brakes
    # can still stop it short of them: stop, and do not swing into the oncoming lane.
    y = Yielder()
    _, cap = y.step(_users((7, 5, 12.0, 0.0, 0.0, 0.0)), 10.0, 12.0)
    assert cap is not None and "braking hard" in y.reason
    assert not y.cannot_stop
    # Too close for the brakes alone at this speed: going round is allowed.
    y = Yielder()
    y.step(_users((7, 5, 9.0, 0.0, 0.0, 0.0)), 14.0, 14.0)
    assert y.cannot_stop
    # And nothing ahead, nothing to judge.
    y.step(None, 14.0, 14.0)
    assert not y.cannot_stop


def test_a_stop_is_steadied_not_flickered_on_and_off():
    """Someone at the edge of the path, in it one moment and out the next, gets one steady stop."""
    from src.controllers.yielding import Users, Yielder

    def users(beside):
        return Users(uid=np.array([7]), kind=np.array([5]), ahead=np.array([50.0]), beside=np.array([beside]),
                     along=np.array([0.3]), across=np.array([0.3]), speed=np.array([0.0]), cross=np.array([0.0]))

    y = Yielder()
    s, v, dt = 0.0, 10.0, 0.1
    seen = []
    for i in range(30):
        inside = i % 3 != 2                     # in the path two periods in three
        stops, _ = y.step(users(0.0 if inside else 3.0), v, v, s=s, dt=dt)
        seen.append(7 in stops)
        s += v * dt
    # Not at once (it is not urgent), then held through every gap.
    assert not seen[0] and not seen[1]
    first = seen.index(True)
    assert all(seen[first:])
    # And let go a while after they are gone for good.
    for _ in range(15):
        stops, _ = y.step(users(3.0), v, v, s=s, dt=dt)
        s += v * dt
    assert 7 not in stops
