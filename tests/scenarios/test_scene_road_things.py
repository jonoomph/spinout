"""What stands or lies in the road, and what is left at the side of it: gone round in
proportion, on the paving, and waited behind where the way round is not clear."""

import numpy as np
import pytest

from src.sim.control_api import DriverCommand
from src.sim.traffic.collide import CRASH_PENALTIES
from tests.scenes import Driver, Junk, Parked, Start, Thing, play

AT_30 = Start(100.0, speed=13.0)


def test_junk_in_the_lane_is_gone_round_and_the_car_comes_back():
    run = play("test_flat", 9.0, start=AT_30, junk=[Junk("drum", 160.0, -0.3)])
    t, s, left, v = run.arrays()
    assert run.crash is None and not run.struck
    # Out by enough to clear it, a little slower, and back on its line after.
    past = run.between(157.0, 163.0)
    assert left[past].min() > 0.9 and left.max() < 2.2
    assert 7.0 < run.slowest < 12.5 and run.hardest_brake() < 3.0
    assert abs(left[-1]) < 0.3
    assert "going round something in the road" in run.reasons


def test_something_low_is_straddled_without_a_move():
    run = play("test_flat", 6.0, start=AT_30, junk=[Junk("tread", 150.0, 0.0)])
    assert run.crash is None and not run.struck and run.widest < 0.2 and run.slowest > 12.5


def test_a_cone_is_given_room_and_never_touched():
    run = play("test_flat", 8.0, start=AT_30, things=[Thing("cone", 160.0, -0.5)])
    assert run.crash is None and run.closest > 0.4 and run.hardest_brake() < 3.0


@pytest.mark.parametrize("kind, left", [("bag", 0.0), ("drum", 0.0), ("tyre", 0.3), ("pallet", -0.6)])
def test_junk_seen_too_late_at_night_is_braked_for_and_never_swerved_round(kind, left):
    # At 60 mph on a highway at night it is in the headlights some 20 m off, with the driver's
    # reaction: too near to miss.  The car braked hard, swerved one way and the other, struck it
    # anyway and went on 2 m off its line (on a country road, into a bridge wall).
    night = play("test_highway", 9.0, start=Start(60.0, speed=26.8), junk=[Junk(kind, 220.0, left)],
                 cfg={"sun_time_hours": 21.0})
    assert night.crash is None and night.widest < 0.3
    assert night.hardest_brake() > 4.0 and not any("swerv" in why for why in night.reasons)
    # By day it is seen in good time, and gone round as ever.
    day = play("test_highway", 9.0, start=Start(60.0, speed=26.8), junk=[Junk(kind, 220.0, left)],
               cfg={"sun_time_hours": 12.0})
    assert day.crash is None and not day.struck and day.hardest_brake() < 3.0


# Two faults these scenes found, kept here as what the car should do until it does.  With a
# car coming the other way the driver first heads out round the junk, then for the kerb side
# of it at a crawl, and ends up standing some 4 m short of it; and from that close it never
# moves again, though the road is empty: the curve round it is laid with no air to spare (the
# room "granted" to what the car is nearly on), and the rule that stops for what is in the
# way wants its full margin.  From 5.5 m and more it pulls out and goes.
def test_junk_is_waited_behind_while_a_car_comes_the_other_way_and_then_gone_round():
    run = play("test_flat", 16.0, start=AT_30, junk=[Junk("drum", 160.0, -0.2)], drivers=[Driver(250.0, 3.4, speed=10.0)])
    assert run.crash is None and not run.struck
    assert run.hardest_brake() < 5.0                      # it is seen from 60 m: no need to brake hard
    assert run.s[-1] > 170.0                              # ...and it is by it soon after, not stood there


def test_a_car_stopped_close_behind_something_still_gets_going():
    run = play("test_flat", 10.0, start=Start(153.0, speed=0.0), junk=[Junk("drum", 160.0, -0.2)])
    assert run.crash is None and not run.struck and run.s[-1] > 165.0


def test_from_a_stop_a_few_metres_back_the_car_pulls_out_round_junk():
    for back in (150.5, 146.0):                           # its nose 7 m and 11 m short of it
        run = play("test_flat", 10.0, start=Start(back, speed=0.0), junk=[Junk("drum", 160.0, -0.2)])
        assert run.crash is None and not run.struck and run.s[-1] > 170.0, back
        assert 1.2 < max(run.left) < 1.8, back


def test_junk_on_a_highway_is_passed_on_the_paving_never_the_grass():
    # In the left of the kerb lane at 60 mph: the way round is to the right, and there is a
    # shoulder there.  The car's side stays on it; with a barrier beyond, it is nowhere near.
    run = play("test_highway", 6.0, start=Start(40.0, speed=26.8), junk=[Junk("drum", 150.0, 1.2)])
    t, s, left, v = run.arrays()
    room = run.env.world.route.kerb_room_over(40.0, 200.0)           # from the car's line to the paved edge
    assert run.crash is None and not run.struck
    assert left.min() - 0.92 > -room
    assert run.slowest > 20.0


def test_a_vehicle_left_at_the_side_is_passed_with_room_and_without_a_stop():
    run = play("test_flat", 8.0, start=AT_30, parked=[Parked(160.0, -2.6)])
    t, s, left, v = run.arrays()
    beside = run.between(155.0, 165.0)
    assert run.crash is None
    # Its near side is 1.7 m from the car's line: the car leaves it most of a metre.
    assert left[beside].min() > 0.05 and left.max() < 1.0
    assert run.slowest > 10.5
    assert run.reasons <= {"going round a parked vehicle", "slowing to pass a parked vehicle"}


def _swings(left, least=0.05):
    """How many times the car's sideways movement changes direction (by more than ``least`` each way)."""
    turns, last, way = 0, float(left[0]), 0
    for x in left:
        if abs(x - last) < least:
            continue
        now = 1 if x > last else -1
        turns += way != 0 and now != way
        way, last = now, float(x)
    return turns


def test_parked_on_both_sides_of_the_road_it_moves_over_once_and_never_towards_the_kerb_first():
    run = play("test_flat", 9.0, start=AT_30, parked=[Parked(160.0, -2.5), Parked(157.0, 4.9, facing=-1)])
    t, s, left, v = run.arrays()
    assert run.crash is None and run.slowest > 10.0
    assert left.min() > -0.08, "no swing in towards the kerb for a run at it"
    assert _swings(left) <= 1, "out, and back: one curve"


def test_between_parked_cars_and_one_coming_the_other_way_it_holds_one_line_in_its_lane():
    run = play("test_flat", 10.0, start=AT_30, parked=[Parked(160.0, -2.3), Parked(168.0, -2.3)],
               drivers=[Driver(215.0, 2.9, speed=9.0)])
    t, s, left, v = run.arrays()
    assert run.crash is None and s[-1] > 190.0
    # Room given to the parked cars, taken inside its own lane (0.83 m is the paint) ...
    assert 0.3 < left[run.between(156.0, 172.0)].min() and left.max() < 0.85
    # ... on one line: not over for the one and back for the other, turn about.
    assert _swings(left) <= 1 and run.hardest_brake() < 2.0


def test_the_line_comes_back_from_going_round_something_in_one_sweep():
    run = play("test_flat", 9.0, start=AT_30, junk=[Junk("drum", 150.0, -0.3)])
    t, s, left, v = run.arrays()
    assert run.crash is None and not run.struck
    back = left[run.between(152.0, 195.0)]
    assert back[0] > 1.2 and abs(back[-1]) < 0.15
    assert _swings(back) == 0, "straight back in: no kink, no second thoughts"


def test_one_standing_half_in_the_lane_is_waited_behind_for_oncoming_traffic():
    run = play("test_flat", 12.0, start=AT_30, parked=[Parked(170.0, -1.6)], drivers=[Driver(260.0, 3.4, speed=10.0)])
    t, s, left, v = run.arrays()
    assert run.crash is None and s[-1] > 180.0
    assert left[run.between(166.0, 174.0)].min() > 1.0
    assert run.hardest_brake() < 3.5


def test_hitting_what_stands_in_the_road_ends_the_drive():
    # By hand, foot down, straight at a barrel.
    run = play("test_flat", 6.0, start=Start(100.0, speed=10.0), things=[Thing("barrel", 130.0, 0.0)],
               command=lambda env: DriverCommand(throttle=0.3))
    assert run.crash == "furniture" and run.t[-1] < 4.0
    assert abs(run.cost - (run.t[-1] + CRASH_PENALTIES["furniture"])) < 0.02


def test_hitting_a_roadside_barrier_ends_the_drive_and_passing_close_does_not():
    # The test highway has a concrete barrier at the edge of its shoulder from 40 m to 120 m.
    # Along the shoulder beside it with a hand's width to spare: nothing.
    coast = lambda env: DriverCommand()
    # (For a second: left to itself the car drifts down the camber, towards it.)
    close = play("test_highway", 1.0, start=Start(50.0, left=-2.9, speed=20.0), command=coast)
    assert close.crash is None and min(close.left) < -2.9
    # Steered into it: the drive is over, at a wall's price.
    run = play("test_highway", 4.0, start=Start(50.0, speed=20.0), command=lambda env: DriverCommand(steer=-0.25))
    assert run.crash == "wall" and 60.0 < run.s[-1] < 120.0
    assert abs(run.cost - (run.t[-1] + CRASH_PENALTIES["wall"])) < 0.02
    assert run.env.termination_reason == "crash"


def test_junk_across_the_lane_is_gone_round_on_a_paved_shoulder():
    """A branch lying across the car's lane, traffic coming the other way: the wide paved
    shoulder is the way round, not a wait behind it for good."""
    run = play("test_wide_shoulder", 14.0, start=Start(100.0, speed=8.0), junk=[Junk("branch", 160.0, 0.5, turn=90.0)],
               drivers=[Driver(260.0, 3.4, speed=9.0), Driver(300.0, 3.4, speed=9.0)])
    t, s, left, v = run.arrays()
    assert run.crash is None and not run.struck
    assert s[-1] > 175.0                                  # by it, not stood behind it
    past = run.between(158.0, 162.0)
    assert left[past].min() < -1.8 and left.min() > -3.2  # out on the shoulder, still on the paving
