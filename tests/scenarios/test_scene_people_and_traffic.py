"""People on foot and other vehicles: given way to, followed and passed, in proportion."""

import numpy as np

from tests.scenes import Driver, Start, Walker, play

AT_30 = Start(100.0, speed=13.0)


def test_someone_crossing_well_ahead_is_given_way_to_gently():
    run = play("test_flat", 9.0, start=AT_30, walkers=[Walker(160.0, -4.0, 6.0, go=45.0)])
    assert run.crash is None and run.closest > 2.0
    assert "giving way to someone in the road" in run.reasons
    # ...and the car is on its way again once they are over.
    assert run.v[-1] > run.slowest + 2.0


def test_someone_running_out_late_is_braked_hard_for_and_not_hit():
    run = play("test_flat", 6.0, start=AT_30, walkers=[Walker(150.0, -4.0, 6.0, speed=3.2, go=22.0)])
    assert run.crash is None and run.closest > 1.0
    assert run.hardest_brake() > 4.0 and "braking hard for someone in the road" in run.reasons


def test_someone_walking_into_the_road_too_late_to_give_way_to_is_still_slowed_for():
    # From the far lane and walking in, seen under two seconds out: no time to stop for them
    # gently, and no need to (they are metres off yet).  Not sailed by at 30 mph either.
    run = play("test_flat", 5.0, start=AT_30, walkers=[Walker(150.0, 5.6, -6.0, speed=1.3, go=24.0)])
    assert run.crash is None and run.closest > 1.2
    level = float(np.asarray(run.v)[run.at(149.0)])
    assert level < run.fastest - 1.0, "eased off by the time it is level with them"
    assert run.hardest_brake() < 3.0, "...and no more than eased"
    assert "slowing for someone crossing" in run.reasons


def test_someone_standing_clear_of_the_road_is_passed_without_fuss():
    run = play("test_flat", 6.0, start=AT_30, walkers=[Walker(150.0, -4.5, -4.5)])
    assert run.crash is None and run.closest > 2.5
    assert run.slowest > 12.0 and run.widest < 0.3


def test_someone_at_the_edge_of_the_lane_is_given_room():
    run = play("test_flat", 6.0, start=AT_30, walkers=[Walker(150.0, -2.4, -2.4)])
    # Half a metre off the paving, at 30 mph: passed a good metre clear, moving over a little.
    assert run.crash is None and run.closest > 1.2 and run.widest < 1.0


def test_a_slower_car_ahead_is_followed_at_its_speed_with_a_gap():
    run = play("test_flat", 12.0, start=AT_30, drivers=[Driver(165.0, 0.0, speed=6.0, cap=6.0)])
    t, s, left, v = run.arrays()
    other = run.env.traffic
    gap = run.env.scenario.locate((other.x[0], other.z[0]))[0] - s[-1] - other.half_len[0] - 2.3
    assert run.crash is None and run.widest < 0.3
    assert 5.5 < v[-1] < 7.0 and 5.0 < gap < 25.0
    assert run.hardest_brake() < 3.5


def test_a_car_standing_in_the_lane_is_stopped_behind():
    run = play("test_flat", 12.0, start=AT_30, drivers=[Driver(175.0, 0.0, speed=0.0, cap=0.0)])
    other = run.env.traffic
    gap = run.env.scenario.locate((other.x[0], other.z[0]))[0] - run.s[-1] - other.half_len[0] - 2.3
    assert run.crash is None and run.v[-1] < 1.2 and 2.0 < gap < 9.0
    assert other.v[0] < 0.1                               # (held still, as the scene said)
    assert run.hardest_brake() < 3.5


def test_a_car_coming_the_other_way_in_its_own_lane_is_no_business_of_ours():
    run = play("test_flat", 6.0, start=AT_30, drivers=[Driver(220.0, 3.4, speed=12.0)])
    assert run.crash is None and not run.reasons
    assert run.widest < 0.15 and run.slowest > 12.5


def test_scene_drivers_go_the_way_their_lane_goes_and_keep_to_their_speed():
    run = play("test_four_lane", 4.0, start=Start(60.0, speed=15.0),
               drivers=[Driver(120.0, 0.0, speed=10.0, cap=10.0), Driver(120.0, 3.4, speed=14.0, cap=14.0),
                        Driver(200.0, 6.8, speed=12.0, cap=12.0)])
    t = run.env.traffic
    along = [run.env.scenario.locate((x, z))[0] for x, z in zip(t.x, t.z)]
    assert 150.0 < along[0] < 165.0 and 170.0 < along[1] < 180.0          # with us, in our lane and the next
    assert 145.0 < along[2] < 160.0                                      # against us, beyond the middle
    assert np.allclose(t.v, [10.0, 14.0, 12.0], atol=0.6)
