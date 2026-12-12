"""Passing a slow car: when the car pulls out, when it does not, and coming back."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.controllers.follow import Lead
from src.controllers.overtake import Passer, RouteAhead
from src.sim.lane_move import LANE_CHANGE_LAT_ACCEL, LaneMove, lane_change_length

WIDTH = 3.5


class _Road:
    """A straight road with a passing lane, and maybe a turn or a lane end ahead."""

    def __init__(self, turn_at=None, lane_ends_at=None, length=5000.0):
        self.turn_at, self.lane_ends_at, self.length = turn_at, lane_ends_at, length

    def pass_shift(self, s0, s1):
        if self.lane_ends_at is not None and s1 > self.lane_ends_at:
            return 0.0
        return WIDTH if s1 <= self.length else 0.0

    def clear(self, s, reach):
        return self.turn_at is None or not (s < self.turn_at <= s + reach)


def _seen(*things):
    """``(ahead, left of the line, speed, kind)`` for each thing on the radar."""
    if not things:
        return None
    a = np.array(things, dtype=float).reshape(-1, 4)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _drive(passer, road, *, v, want, lead_at, lead_speed, others=(), seconds=60.0, dt=0.1,
           blindspot=lambda time, move: (False, False)):
    """Drive along with a slow car ahead in the car's lane; returns the reasons seen in order."""
    s, gap = 0.0, lead_at
    others = [list(o) for o in others]
    reasons = []
    move = None
    for k in range(int(seconds / dt)):
        # Sideways from the driving line as it was last period.
        offset = move.sample(s + gap)[0] if move is not None else 0.0
        things = [(gap, -offset, lead_speed, 4)] if gap > 0.0 else []
        for ahead, lane, speed in others:
            o = move.sample(s + ahead)[0] if move is not None else 0.0
            things.append((ahead, lane - o, speed, 4))
        in_lane = move is None or abs(move.sample(s)[0]) < 1.0
        lead = Lead(gap, lead_speed, v - lead_speed, 4) if (gap > 0.0 and in_lane) else None
        if not in_lane:
            # Out in the passing lane the follower looks for what is ahead there.
            there = [o for o in others if o[0] > 0.0 and abs(o[1] - WIDTH) < 1.0]
            if there:
                ahead, _, speed = min(there)
                lead = Lead(ahead, speed, v - speed, 4)
                v = min(v, speed + max(ahead - 30.0, 0.0) * 0.1)
        move = passer.step(s=s, v=v, want=want, lead=lead, seen=_seen(*things), road=road, dt=dt,
                           blindspot=blindspot(k * dt, move))
        if not reasons or reasons[-1] != passer.reason:
            reasons.append(passer.reason)
        s += v * dt
        gap -= (v - lead_speed) * dt
        for other in others:
            other[0] -= (v - other[2]) * dt
        if move is None and len(reasons) > 2:
            break
    return reasons, move


def test_lane_move_goes_over_smoothly_and_back():
    move = LaneMove(start_s=100.0, width=WIDTH, length=120.0)
    assert move.sample(99.0) == (0.0, 0.0, 0.0)
    assert move.sample(220.0)[0] == pytest.approx(WIDTH)
    assert move.sample(220.0)[1:] == (0.0, 0.0)
    move.begin_back(300.0, 120.0)
    assert move.sample(500.0)[0] == pytest.approx(0.0)
    # Calm: the bend never asks for more than the lane-change comfort limit at the speed it was sized for.
    speed = 120.0 / math.sqrt(5.77 * WIDTH / LANE_CHANGE_LAT_ACCEL)
    peak = max(abs(move.sample(x)[2]) for x in np.arange(100.0, 220.0, 0.5)) * speed ** 2
    assert peak < 1.2 * LANE_CHANGE_LAT_ACCEL
    assert move.changing(90.0, reach=20.0) == ("left", 10.0)
    assert move.changing(310.0)[0] == "right"
    assert move.changing(250.0) is None and move.done(421.0)


def test_lane_change_takes_about_five_seconds():
    assert 4.0 < lane_change_length(WIDTH, 25.0) / 25.0 < 6.0
    assert lane_change_length(WIDTH, 1.0) >= 30.0


def test_passes_a_slow_car_and_comes_back():
    passer = Passer()
    reasons, move = _drive(passer, _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0)
    assert [r for r in reasons if r][:3] == ["pulling out to pass", "passing", "back into its lane"]
    assert move is None or move.back_s < math.inf


def test_does_not_pass_a_car_going_nearly_as_fast():
    reasons, _ = _drive(Passer(), _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=23.0, seconds=10.0)
    assert reasons == [""]


def test_does_not_pass_a_queue_or_a_stopped_car():
    reasons, _ = _drive(Passer(), _Road(), v=10.0, want=25.0, lead_at=30.0, lead_speed=0.5, seconds=5.0)
    assert reasons == [""]


def test_does_not_pass_with_a_turn_or_exit_coming():
    reasons, _ = _drive(Passer(), _Road(turn_at=400.0), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0,
                        seconds=10.0)
    assert reasons == [""]


def test_does_not_pass_where_the_passing_lane_ends_too_soon():
    reasons, _ = _drive(Passer(), _Road(lane_ends_at=300.0), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0,
                        seconds=10.0)
    assert reasons == [""]


def test_does_not_pull_out_into_slower_traffic():
    # Another slow car ahead in the passing lane.
    reasons, _ = _drive(Passer(), _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0,
                        others=[(120.0, WIDTH, 14.0)], seconds=10.0)
    assert reasons == [""]


def test_does_not_pass_in_a_slow_street():
    reasons, _ = _drive(Passer(), _Road(), v=8.0, want=8.9, lead_at=20.0, lead_speed=3.5, seconds=10.0)
    assert reasons == [""]


def test_route_ahead_reads_the_passing_lane_and_what_is_coming():
    class Route:
        s = np.arange(0.0, 1000.0, 1.0)
        pass_shift = np.where(s < 600.0, WIDTH, 0.0)
        stops = [{"s": 900.0}]

        def intent_at(self, s, reach=300.0):
            return ("turn_left", 750.0 - s) if 0.0 <= 750.0 - s <= reach else ("none", math.nan)

    road = RouteAhead(Route())
    assert road.pass_shift(100.0, 500.0) == WIDTH
    assert road.pass_shift(100.0, 700.0) == 0.0
    assert road.clear(100.0, 400.0) and not road.clear(100.0, 700.0)
    assert not RouteAhead(Route()).clear(800.0, 150.0)          # the stop


def test_gives_up_when_held_up_in_the_passing_lane_too():
    # A slower car in the passing lane, beyond where it was looked for at the start.
    passer = Passer()
    reasons, _ = _drive(passer, _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=12.0,
                        others=[(300.0, WIDTH, 11.0)], seconds=60.0)
    assert "back into its lane" in reasons
    assert passer.target is None or passer.target.distance > 0.0          # still behind: it dropped back


def test_never_cuts_back_in_beside_the_car_being_passed():
    passer = Passer()
    passer.gains.max_hold = 1.0
    move = None
    s, v = 0.0, 20.0
    passer.step(s=s, v=v, want=25.0, lead=Lead(50.0, 15.0, 5.0, 4), seen=_seen((50.0, 0.0, 15.0, 4)), road=_Road())
    assert passer.active
    # Out in the passing lane, level with it: whatever the time, it stays out.
    s = passer.move.out_end + 1.0
    passer.target.distance = 0.0
    for _ in range(30):
        move = passer.step(s=s, v=v, want=25.0, lead=None, seen=None, road=_Road())
        passer.target.distance = 0.0
        s += v * 0.1
    assert move is not None and move.back_s == math.inf


def test_waits_for_someone_in_the_blind_spot_before_pulling_out():
    # Someone beside on the left for the first 6 s.
    reasons, _ = _drive(Passer(), _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0,
                        blindspot=lambda time, move: (time < 6.0, False))
    seen = [r for r in reasons if r]
    assert seen[0] == "waiting for a gap to pass"
    assert seen[1:4] == ["pulling out to pass", "passing", "back into its lane"]


def test_waits_for_the_lane_it_left_to_clear_before_coming_back():
    # Out passing, someone comes up on the right, in the lane it came from, for a while.
    state = {}

    def right(time, move):
        if move is not None and math.isinf(move.back_s) and "out" not in state:
            state["out"] = time
        return False, "out" in state and time - state["out"] < 14.0

    reasons, _ = _drive(Passer(), _Road(), v=24.0, want=25.0, lead_at=70.0, lead_speed=15.0, blindspot=right)
    seen = [r for r in reasons if r]
    assert "waiting for a gap to get back in" in seen
    assert seen.index("waiting for a gap to get back in") < seen.index("back into its lane")
