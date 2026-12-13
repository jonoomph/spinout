"""Road users across or beyond the next stop sign or signal do not move the line."""

from __future__ import annotations

import math

import numpy as np

from src.controllers.avoid import Evader
from src.controllers.pid import junction_ahead, short_of
from src.controllers.yielding import Users
from src.sim.speed_plan import StopPoint

RIGHT = -1.0
VEHICLE = 4
SETBACK = 2.9


def _users(*rows):
    """Rows of (ahead, beside, speed)."""
    a = np.array(rows, dtype=float)
    n = len(a)
    return Users(uid=np.arange(n), kind=np.full(n, VEHICLE), ahead=a[:, 0], beside=a[:, 1],
                 along=np.full(n, 2.3), across=np.full(n, 0.9), speed=a[:, 2], cross=np.zeros(n))


def test_the_next_stop_line_not_yet_passed_bounds_the_reach():
    stops = [StopPoint(s=100.0, kind="stop_sign"), StopPoint(s=300.0, kind="signal")]
    assert junction_ahead(stops, 50.0, SETBACK) == 100.0 + SETBACK - 50.0
    stops[0].cleared = True
    assert junction_ahead(stops, 105.0, SETBACK) == 300.0 + SETBACK - 105.0


def test_no_junction_ahead_reaches_everywhere():
    assert math.isinf(junction_ahead([], 0.0, SETBACK))
    assert math.isinf(junction_ahead([StopPoint(s=40.0, kind="yield")], 0.0, SETBACK))


def test_only_users_short_of_the_reach_are_kept():
    users = _users((20.0, 0.0, 0.0), (60.0, 1.0, -10.0))
    seen = (users.ahead, users.beside, users.speed, users.kind.astype(float))
    seen2, users2 = short_of(seen, users, 40.0)
    assert list(seen2[0]) == [20.0] and list(users2.ahead) == [20.0]
    assert short_of(seen, users, math.inf) == (seen, users)


def test_an_oncoming_car_beyond_a_stop_sign_does_not_make_room():
    # Coming straight at the line, 40 m on, but beyond the stop line 25 m ahead.
    seen = (np.array([40.0]), np.array([0.5]), np.array([-12.0]), np.array([float(VEHICLE)]))
    reach = junction_ahead([StopPoint(s=20.0, kind="stop_sign")], 0.0, SETBACK) + 1.0
    kept, _ = short_of(seen, None, reach)
    evader = Evader()
    for _ in range(30):
        shift, _ = evader.step(kept, 13.0, RIGHT, 0.1)
    assert shift == 0.0
    evader = Evader()
    for _ in range(30):
        shift, _ = evader.step(seen, 13.0, RIGHT, 0.1)
    assert shift != 0.0, "without the junction the same car is made room for"
