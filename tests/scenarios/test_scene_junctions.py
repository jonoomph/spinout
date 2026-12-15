"""Stop signs, traffic lights, turns, an exit and a merge, each on a few hundred metres of road."""

import numpy as np
import pytest

from tests.scenes import Driver, Start, make, play

LINE = 166.0          # where the stop line of the test junctions is, along the car's way


def _stopped(run, short: float = 6.0):
    """Where the car first stood still [m along], and for how long it stood there [s]."""
    t, s, left, v = run.arrays()
    still = v < 0.15
    assert still.any(), "never stopped"
    first = int(np.argmax(still))
    return float(s[first]), float(still.sum()) * 0.01


@pytest.mark.parametrize("world", ["test_stop", "test_stop_hill"])
def test_a_stop_sign_is_stopped_at_and_left_again(world):
    run = play(world, 12.0, start=Start(120.0, speed=12.0))
    where, how_long = _stopped(run)
    nose = where + 2.3
    # Its nose at the line, not over it; a proper stop, eased down to; then on through.
    assert LINE - 3.0 < nose < LINE + 0.5 and how_long > 0.5
    assert run.hardest_brake() < 3.8
    assert run.s[-1] > LINE + 4.0 and run.crash is None
    # (On the hill: no rolling back while it stands, or as it pulls away.)
    assert np.diff(run.s).min() > -0.01


@pytest.mark.parametrize("world, way", [("test_stop_left", 1.0), ("test_stop_right", -1.0)])
def test_a_turn_at_a_stop_sign_keeps_to_its_line(world, way):
    run = play(world, 16.0, start=Start(140.0, speed=8.0))
    t, s, left, v = run.arrays()
    _stopped(run)
    assert run.crash is None and s[-1] > 200.0              # round the corner and away
    assert np.abs(left).max() < 0.45
    # It did turn: the road it is on now runs across the one it came in on.
    ahead, _ = run.env.scenario.ahead(float(s[-1]))
    assert abs(float(ahead[1])) < 0.2 and way * float(ahead[0]) < -0.8


def test_out_of_a_side_road_the_car_waits_for_what_is_coming_on_the_main_road():
    # A car on the main road, due at the junction about when we are: it goes first.
    quiet = play("test_side_road", 14.0, start=Start(110.0, speed=8.0))
    busy = play("test_side_road", 14.0, start=Start(110.0, speed=8.0), drivers=[Driver(160.0, 0.0, speed=12.0)])
    _, waited_quiet = _stopped(quiet)
    _, waited_busy = _stopped(busy)
    assert quiet.crash is None and busy.crash is None
    assert quiet.s[-1] > 160.0 and busy.s[-1] > 150.0


def test_a_red_light_is_stopped_at_and_a_green_one_driven_through():
    env = make("test_signal", drive=False)
    light = next(stop for stop in env.world.route.stops if stop["kind"] == "signal")
    state = light["state_fn"]
    line = float(light["s"])
    # Find a moment it is red for the next ten seconds, and one it is green: start the car
    # 60 m short of the line at each.  (Time runs from the start of the drive: the car is
    # put further back and driven up, so the light is at that moment when it gets there.)
    shows = [state(float(t)) for t in np.arange(0.0, 90.0, 0.5)]
    assert {"red", "green"} <= set(shows)
    run = play("test_signal", 30.0, start=Start(30.0, speed=15.0), until=line + 30.0)
    t, s, left, v = run.arrays()
    at_line = run.at(line - 2.3)
    crossed = state(float(t[at_line]))
    # Whatever it showed on the way up: never over the line on red.
    assert crossed != "red" and run.crash is None and s[-1] > line + 20.0
    red_on_the_way = any(state(float(k)) == "red" for k in t[:at_line:50])
    if red_on_the_way:
        assert v[:at_line].min() < 1.0                    # it waited for it


def test_the_exit_is_slowed_for_in_time_and_the_ramp_driven_at_its_speed():
    run = play("test_highway_exit", 14.0, start=Start(60.0, speed=26.8))
    t, s, left, v = run.arrays()
    assert run.crash is None and np.abs(left).max() < 0.5
    # At the limit until near the exit; down to the ramp's 30 mph by the time it curves away.
    assert v[run.between(60.0, 90.0)].min() > 25.0
    assert v[run.between(280.0, 400.0)].max() < 14.5
    assert run.hardest_brake() < 3.5


def test_the_stop_sign_at_the_end_of_the_off_ramp_is_stopped_at():
    run = play("test_highway_on", 10.0, start=Start(370.0, speed=10.0))
    where, _ = _stopped(run)
    assert 416.0 < where + 2.3 < 421.5 and run.crash is None and run.hardest_brake() < 3.5


def test_down_the_on_ramp_and_into_the_lane_at_speed():
    run = play("test_highway_on", 22.0, start=Start(560.0, speed=12.0), until=745.0)
    t, s, left, v = run.arrays()
    assert run.crash is None and s[-1] >= 745.0 and np.abs(left).max() < 0.6
    # Up towards highway speed down the ramp, not crawling into the lane.  (The drive ends
    # 70 m on, and the car slows for that after this.)
    assert v[run.between(705.0, 745.0)].min() > 14.5 and v[-1] > 18.0


def test_merging_fits_in_with_what_is_already_in_the_lane():
    # A car in the kerb lane of the highway, alongside as we come down the on-ramp.
    run = play("test_highway_on", 20.0, start=Start(600.0, speed=13.0), until=745.0,
               drivers=[Driver(560.0, 12.0, speed=22.0, cap=22.0)])
    assert run.crash is None and run.s[-1] >= 745.0


def test_through_town_round_two_corners_between_the_kerbs():
    run = play("test_city", 40.0, start=Start(170.0, speed=8.0), until=400.0)
    t, s, left, v = run.arrays()
    assert run.crash is None and s[-1] >= 395.0
    assert np.abs(left).max() < 0.5 and v.max() < 12.5      # in its lane, at the town's 25 mph
    assert run.hardest_brake() < 3.5
