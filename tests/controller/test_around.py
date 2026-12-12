"""Going round: the line bends round what stands in the way, commits to a side, and swerves when it must."""

from __future__ import annotations

import numpy as np
import pytest

from src.controllers.around import Around
from src.controllers.yielding import Users

RIGHT = -1.0                     # traffic keeps right: the car's own side is negative
PERSON, VEHICLE = 5, 4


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


def _none(s):
    return 0.0


def test_nothing_in_the_way_leaves_the_line_alone():
    a = Around()
    assert a.step(None, 0.0, 12.0, RIGHT, _none) is None
    assert a.step(_users((1, VEHICLE, 40.0, -3.4, 0.0, 0.0)), 0.0, 12.0, RIGHT, _none) is None


def test_eases_round_something_standing_half_in_the_lane_and_back_after_it():
    a = Around()
    parked = _users((1, 7, 50.0, -2.0, 0.0, 0.0, 2.3, 0.9))        # a skip, car-sized
    nudge = a.step(parked, 100.0, 12.0, RIGHT, _none)
    assert nudge is not None and 0.4 < nudge.offset <= 1.0          # towards the middle, no further than needed
    g = a.gains
    assert abs(nudge.offset + 2.0) - 0.9 - g.car_half >= g.margin - 1e-9
    # Over before it gets there, and back only once well past it.
    assert nudge.start_s + nudge.length <= 100.0 + 50.0 - 2.3
    assert nudge.back_s >= 100.0 + 50.0 + 2.3 + g.after - 1e-6
    assert "going round" in a.reason
    # The line is smooth all the way.
    s = np.linspace(100.0, nudge.end_s + 5.0, 400)
    off = np.array([nudge.sample(x)[0] for x in s])
    assert np.abs(np.diff(off)).max() < 0.05 and off[0] == pytest.approx(0.0) and off[-1] == pytest.approx(0.0)


def test_more_room_for_a_person_than_for_a_thing():
    thing = Around().step(_users((1, 7, 40.0, -1.6, 0.0, 0.0, 0.3, 0.3)), 0.0, 10.0, RIGHT, _none)
    person = Around().step(_users((1, PERSON, 40.0, -1.6, 0.0, 0.0)), 0.0, 10.0, RIGHT, _none)
    assert person.offset > thing.offset


def test_no_way_round_leaves_the_line_for_stopping_short():
    # Someone standing in the middle of the lane, no room either side within the limits.
    assert Around().step(_users((1, PERSON, 30.0, 0.0, 0.0, 0.0)), 0.0, 10.0, RIGHT, _none) is None


def test_keeps_to_the_side_it_chose():
    from src.controllers.around import AroundGains

    a = Around(AroundGains(max_own=2.6, max_cross=2.6, cross_cost=0.0))
    cone = (1, 7, 40.0, 0.0, 0.0, 0.0, 0.1, 0.1)
    first = a.step(_users(cone), 0.0, 8.0, RIGHT, _none)
    side = np.sign(first.offset)
    # It edges a little towards that side: the other side would now be nearer...
    edged = 0.15 * side
    now = lambda s: first.sample(s)[0]
    again = a.step(_users((1, 7, 39.0, edged - now(40.0), 0.0, 0.0, 0.1, 0.1)), 1.0, 8.0, RIGHT, now)
    # ...but the car keeps to the side it chose.
    assert np.sign(again.offset) == side
    # Without that, it would have flipped.
    fresh = Around(AroundGains(max_own=2.6, max_cross=2.6, cross_cost=0.0))
    assert np.sign(fresh.step(_users((1, 7, 39.0, edged, 0.0, 0.0, 0.1, 0.1)), 1.0, 8.0, RIGHT, _none).offset) == -side


def test_swerves_hard_where_it_is_most_open_when_it_cannot_stop():
    a = Around()
    stepping = _users((1, PERSON, 20.0, -2.0, 0.0, 1.0))
    nudge = a.step(stepping, 0.0, 15.0, RIGHT, _none, emergency=True)
    assert nudge is not None and abs(nudge.offset) >= 0.5
    assert nudge.length < 20.0                                      # over before it gets there
    assert "swerving" in a.reason
    # Where they will be when the car is there, give or take half a second, it passes clear.
    for dt in (-0.5, 0.0, 0.5):
        there = -2.0 + 1.0 * (20.0 / 15.0 + dt)
        assert abs(nudge.offset - there) - 0.3 - a.gains.car_half > 0.2


def test_does_not_swerve_where_no_swerve_can_miss():
    # Too close and too fast to get round: brakes alone, line kept.
    assert Around().step(_users((1, PERSON, 14.0, -1.5, 0.0, 1.5)), 0.0, 15.0, RIGHT, _none, emergency=True) is None


def test_a_vehicle_standing_in_the_road_is_followed_not_gone_round():
    # A car waiting at a junction, half in the lane: the car queues behind it.
    assert Around().step(_users((1, VEHICLE, 30.0, -1.8, 0.0, 0.0)), 0.0, 8.0, RIGHT, _none) is None


def test_waits_for_oncoming_traffic_before_going_round_into_the_other_lane():
    # Someone standing at the edge of the lane: round them takes the car well
    # into the other lane, and a car is coming the other way.
    person = (1, PERSON, 40.0, -1.4, 0.0, 0.0)
    coming = (2, VEHICLE, 60.0, 3.4, -12.0, 0.0)
    a = Around()
    nudge = a.step(_users(person, coming), 0.0, 10.0, RIGHT, _none)
    assert nudge is None or -RIGHT * nudge.offset <= a.gains.lane_spare + 1e-9
    # The other lane clear: round them it goes.
    nudge = Around().step(_users(person), 0.0, 10.0, RIGHT, _none)
    assert nudge is not None and nudge.offset > Around().gains.lane_spare
