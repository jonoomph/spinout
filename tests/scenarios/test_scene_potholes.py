"""Potholes, from the smallest to the largest, and what each is worth doing about.

1. A small correction inside the car's own lane, at speed: for any hole a tyre would drop into.
2. A wider move, a little over the middle or towards the kerb, still at speed: only for a hole
   a small move cannot miss, and only with the road to itself (no one coming, no one about).
3. Rolled over a little slower: whatever is left.
4. Gone round like a drum standing in the road, slowed for and waited behind while something
   comes the other way: only a hole huge enough to swallow a wheel.

A wheel is 0.26 m wide, its inside edge 0.66 m from the car's middle; the lane 3.5 m.
"""

import pytest

from tests.scenes import Driver, Hole, Junk, Start, Walker, play

AT_30 = Start(100.0, speed=13.0)
ONCOMING = [Driver(230.0, 3.4, speed=13.0)]               # passes the hole's place as the car gets there
IN_LANE = 0.88                                             # the car's side still inside its own lane


def at_speed(run) -> bool:
    return run.slowest > 12.5 and run.hardest_brake() < 1.5


# -- 1. small corrections ----------------------------------------------------------------------


@pytest.mark.parametrize("width", [0.3, 0.5, 0.7, 0.9])
def test_one_between_the_wheels_or_beside_the_car_is_driven_past_without_a_move(width):
    for left in (0.0, 1.6, -1.6):
        run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, left, width=width, length=width)])
        assert not run.struck and run.widest < 0.15 and at_speed(run), left


@pytest.mark.parametrize("width, most", [(0.3, 0.55), (0.5, 0.65), (0.7, 0.75), (0.9, IN_LANE)])
def test_one_under_a_wheel_is_missed_by_a_move_no_bigger_than_it_needs(width, most):
    # Square under either wheel's track: the wider the hole, the further the move; never
    # more than keeps the car in its lane, never slowed for, and back on line after.
    for left in (0.79, -0.79):
        run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, left, width=width, length=width)])
        assert not run.struck, left
        assert most - 0.3 < run.widest < most, left
        assert at_speed(run) and abs(run.left[-1]) < 0.2, left


def test_one_only_just_under_the_edge_of_a_tyre_takes_a_very_small_move():
    for left in (0.45, -0.45, 1.15):
        run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, left)])
        assert not run.struck and 0.05 < run.widest < 0.35 and at_speed(run), left


def test_a_shallow_dip_is_not_avoided_at_all():
    run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, 0.79, depth=0.015)])
    assert not run.struck and run.widest < 0.1 and at_speed(run)


def test_two_side_by_side_under_both_wheels_are_both_missed_inside_the_lane():
    run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, -0.8, width=0.7), Hole(150.0, 0.8, width=0.7)])
    assert not run.struck and run.widest < IN_LANE and at_speed(run)


def test_a_run_of_them_down_one_wheel_track_is_one_smooth_move_not_a_wiggle_for_each():
    run = play("test_flat", 8.0, start=AT_30, holes=[Hole(140.0 + 6.0 * k, 0.79) for k in range(5)])
    t, s, left, v = run.arrays()
    assert not run.struck and run.widest < 0.7 and at_speed(run)
    along = left[run.between(140.0, 164.0)]
    assert abs(along).min() > 0.3                         # over, held there past them all, and back


def test_on_a_highway_one_is_a_small_move_at_speed_and_never_the_shoulder():
    for width in (0.5, 0.9):
        run = play("test_highway", 5.0, start=Start(200.0, speed=26.8), holes=[Hole(290.0, -0.79, width=width)])
        assert not run.struck and run.widest < IN_LANE, width
        assert run.slowest > 25.5 and run.hardest_brake() < 1.6, width


def test_none_is_missed_by_moving_out_towards_oncoming_traffic_or_off_the_lane():
    # One by the right wheel, a car coming the other way: the small move stays in the lane.
    run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, -0.7)], drivers=[Driver(215.0, 3.4, speed=13.0)])
    assert not run.struck and run.crash is None
    assert max(run.left) < 0.7 and min(run.left) > -0.7


def test_people_at_the_kerb_are_not_steered_towards_for_one():
    # The hole wants a move to the right, where two people stand: the car gives them room first.
    people = [Walker(146.0, -2.4, -2.4), Walker(152.0, -2.5, -2.5)]
    run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, 1.0)], walkers=people)
    assert run.crash is None and run.closest > 1.2
    assert min(run.left) > -0.1


# -- 2 and 3. a wider move on an empty road; otherwise rolled over -------------------------------

#: Too wide to pass between the wheels or to miss inside the lane (and not yet "huge").
WIDE = Hole(150.0, 0.3, width=1.1, length=1.2, depth=0.08)


def test_one_no_small_move_misses_gets_a_wider_move_on_an_empty_road():
    run = play("test_flat", 8.0, start=AT_30, holes=[WIDE])
    assert not run.struck and at_speed(run)
    assert IN_LANE < run.widest < 1.5                     # more than a lane's worth, and no "crazy" swerve
    assert abs(run.left[-1]) < 0.2


def test_with_a_car_coming_the_same_hole_is_rolled_over_a_little_slower():
    run = play("test_flat", 6.0, start=AT_30, holes=[WIDE], drivers=ONCOMING)
    assert [k["kind"] for k in run.struck] == ["pothole"] and run.crash is None
    assert run.widest < 0.15                              # no swerve
    assert 10.0 < run.slowest < 12.0                      # eased, nowhere near stopped
    assert run.hardest_brake() < 2.0 and run.v[-1] > 12.5


def test_with_someone_about_the_wider_move_is_not_made_for_it():
    # Someone at the far edge of the road: not in the way, but no road to be swerving on.
    run = play("test_flat", 6.0, start=AT_30, holes=[WIDE], walkers=[Walker(150.0, 4.0, 4.0)])
    assert run.crash is None and run.closest > 2.0
    assert run.widest < 0.15 and run.slowest > 10.0 and run.hardest_brake() < 2.0


def test_a_shallow_one_is_not_worth_the_wider_move():
    run = play("test_flat", 6.0, start=AT_30, holes=[Hole(150.0, 0.3, width=1.1, length=1.2, depth=0.03)])
    assert run.widest < 0.15 and run.slowest > 10.0 and run.hardest_brake() < 2.0


def test_a_cluster_is_missed_altogether_on_an_empty_road_and_costs_one_wheel_with_a_car_coming():
    cluster = [Hole(150.0, 0.55, 0.46, 0.40), Hole(150.0, 1.17, 0.72, 0.48), Hole(151.0, 0.45, 0.62, 0.46),
               Hole(152.0, 0.41, 0.76, 0.64)]
    run = play("test_flat", 6.0, start=AT_30, holes=cluster)
    assert not run.struck and run.widest < 1.5 and at_speed(run)
    run = play("test_flat", 6.0, start=AT_30, holes=cluster, drivers=ONCOMING)
    assert len(run.struck) == 1 and run.widest < IN_LANE and run.slowest > 10.0 and run.crash is None


# -- 4. huge ------------------------------------------------------------------------------------

HUGE = Hole(150.0, 0.0, width=1.6, length=2.0, depth=0.15)


def test_a_huge_hole_is_gone_right_round_slowed_for_like_a_drum():
    hole = play("test_flat", 10.0, start=AT_30, holes=[HUGE])
    drum = play("test_flat", 10.0, start=AT_30, junk=[Junk("drum", 150.0, 0.0)])
    for run in (hole, drum):
        assert not run.struck and run.crash is None
        assert run.widest > 1.5 and run.slowest < 11.5 and run.hardest_brake() < 2.5
        assert run.s[-1] > 200.0
    assert hole.widest > drum.widest                      # (it is wider than a drum)


def test_a_deep_narrow_one_under_a_wheel_is_passed_wholly_to_one_side_not_straddled():
    run = play("test_flat", 8.0, start=AT_30, holes=[Hole(150.0, 0.8, width=0.6, length=0.8, depth=0.15)])
    t, s, left, v = run.arrays()
    assert not run.struck and run.crash is None
    beside = left[run.between(149.0, 151.0)]
    assert (beside + 0.92 < 0.5 - 0.1).all()              # the whole car to the right of it


def test_a_huge_hole_is_waited_behind_while_a_car_comes_the_other_way_then_gone_round():
    run = play("test_flat", 20.0, start=AT_30, holes=[HUGE], drivers=[Driver(250.0, 3.4, speed=10.0)])
    t, s, left, v = run.arrays()
    assert not run.struck and run.crash is None
    assert run.slowest < 0.5                              # it stopped for it
    assert max(left[t < 8.0]) < 0.5                       # in its lane while the other car went by
    assert run.hardest_brake() < 5.0
    assert run.s[-1] > 160.0                              # and round it once the road was clear


# -- with junk ----------------------------------------------------------------------------------


def test_one_beyond_junk_does_not_swing_the_line_back_across_the_lane():
    # Junk in the right of the lane, then a pothole out by the middle of the road: round
    # the junk and on, with no S across the lane after it.
    run = play("test_flat", 8.0, start=Start(100.0, speed=7.0), junk=[Junk("carton", 130.0, -1.2)], holes=[Hole(154.0, 1.9)])
    t, s, left, v = run.arrays()
    assert not run.struck and run.crash is None
    assert left.min() > -0.2 and left[run.between(150.0, 160.0)].min() > -0.2
    assert run.slowest > 5.5


def test_potholes_on_the_way_to_something_the_car_must_wait_behind_are_still_missed():
    # A drum filling the lane and a car coming: the car slows to wait.  The hole under its
    # wheel on the way there is still worth a small move.
    run = play("test_flat", 8.0, start=AT_30, holes=[Hole(140.0, 0.79)], junk=[Junk("drum", 170.0, 0.0)],
               drivers=[Driver(260.0, 3.4, speed=8.0)])
    assert not run.struck and run.crash is None
    assert max(abs(x) for x in run.left) < IN_LANE


def test_flat_junk_is_treated_as_a_pothole_is_and_tall_junk_as_a_huge_hole_is():
    # A strip of tread under a wheel: a small move at speed.  A drum there: right round it.
    tread = play("test_flat", 6.0, start=AT_30, junk=[Junk("tread", 150.0, 0.79)])
    assert not tread.struck and tread.widest < IN_LANE and tread.slowest > 12.0
    drum = play("test_flat", 8.0, start=AT_30, junk=[Junk("drum", 150.0, 0.79)])
    assert not drum.struck and drum.crash is None and drum.slowest < 12.5


# -- the time it takes -------------------------------------------------------------------------


def test_potholes_it_cannot_get_round_are_not_looked_at_every_way_again_and_again():
    # Out round a big hole and straight on into a few more by the middle of the road, at 35 mph:
    # each look at them tried every curve it could think of, most of them too sharp to drive,
    # and the picture stuttered (one look took most of a second).  A curve that cannot be
    # driven is now seen for what it is before it is fitted.
    from unittest import mock

    import src.controllers.hazards as hazards
    import src.controllers.weave as weave

    solves, most = [0], [0]
    box_qp, look = weave._box_qp, hazards.Decider._weave

    def counted(*a, **k):
        solves[0] += 1
        return box_qp(*a, **k)

    def looked(self, *a, **k):
        solves[0] = 0
        out = look(self, *a, **k)
        most[0] = max(most[0], solves[0])
        return out

    with mock.patch.object(weave, "_box_qp", counted), mock.patch.object(hazards.Decider, "_weave", looked):
        run = play("test_flat", 6.0, start=Start(100.0, speed=15.5),
                   holes=[Hole(135.0, 0.3, width=1.4, length=1.4), Hole(150.0, 2.9), Hole(153.3, 3.0), Hole(156.6, 2.4)])
    assert run.crash is None and not run.struck
    assert most[0] <= 70, f"{most[0]} solves in one look (it was 140)"
