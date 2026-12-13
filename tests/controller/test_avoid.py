"""Making room: the driving line moves over for oncoming traffic and comes back."""

from __future__ import annotations

import numpy as np
import pytest

from src.controllers.avoid import AvoidGains, Evader
from src.sim.planner import PlannerPreviewer

RIGHT = -1.0          # traffic keeps right: the car's own side is the right, negative


def _seen(*things):
    """``(ahead, left of the line, speed, kind)`` for each thing."""
    a = np.array(things, dtype=float).reshape(-1, 4)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _run(evader, seen, v=15.0, seconds=3.0, dt=0.1, moving=True):
    """Step it, the thing staying where it is on the road as the line moves."""
    cap = None
    for _ in range(int(seconds / dt)):
        shown = None if seen is None else (seen[0], seen[1] - (evader.shift if moving else 0.0), seen[2], seen[3])
        _, cap = evader.step(shown, v, RIGHT, dt)
    return cap


def test_nothing_about_leaves_the_line_alone():
    evader = Evader()
    assert _run(evader, None) is None and evader.shift == 0.0
    # Oncoming traffic properly in its own lane is no reason to move.
    assert _run(evader, _seen((60.0, 3.4, -15.0, 4))) is None
    assert evader.shift == 0.0 and evader.reason == ""


def test_moves_to_its_own_side_for_an_oncoming_car_over_the_line_and_returns():
    evader = Evader()
    # The radar has the oncoming car at its near side, 0.5 m left of the line.
    cap = _run(evader, _seen((50.0, 0.5, -12.0, 4)), v=8.0)
    # Enough that the two pass with air between them, on the right, and no further.
    clear = evader.gains.car_half + evader.gains.oncoming_margin
    assert evader.shift < 0.0
    assert abs(-evader.shift - (clear - 0.5)) < 0.1
    assert cap is None and "oncoming" in evader.reason
    # It is gone: the line stays put a moment, then comes back.
    held = evader.shift
    _run(evader, None, seconds=0.5)
    assert evader.shift == held
    _run(evader, None, seconds=4.0)
    assert evader.shift == 0.0 and evader.reason == ""


def test_it_moves_over_smoothly():
    evader = Evader()
    seen = _seen((40.0, 0.5, -10.0, 4))
    steps = []
    for _ in range(12):
        before = evader.shift
        evader.step((seen[0], seen[1] - evader.shift, seen[2], seen[3]), 8.0, RIGHT, 0.1)
        steps.append(abs(evader.shift - before))
    assert max(steps) <= evader.gains.rate * 0.1 + 1e-9


def test_a_second_car_keeps_it_over():
    evader = Evader()
    _run(evader, _seen((40.0, 0.6, -12.0, 4)), v=8.0)
    over = evader.shift
    assert over < -0.3
    _run(evader, None, seconds=0.6)                      # the first has passed
    _run(evader, _seen((45.0, 0.6, -12.0, 4)), v=8.0)    # and here is the next
    assert evader.shift <= over + 0.05


def test_slows_when_squeezing_by_and_stops_when_there_is_no_room():
    evader = Evader()
    assert _run(evader, _seen((70.0, 0.5, -15.0, 4)), v=20.0) == -1.5
    # Dead ahead and coming: moving over as far as it may is not enough.
    evader = Evader()
    cap = _run(evader, _seen((60.0, -0.9, -10.0, 4)), v=12.0)
    assert cap == -3.5 and abs(evader.shift) == evader.gains.max_shift
    assert "no room" in evader.reason


def test_goes_round_someone_at_the_edge_of_the_lane_only_if_nothing_is_coming():
    person = (18.0, -1.2, 0.0, 5)                        # standing at the kerb side of the lane
    evader = Evader()
    _run(evader, _seen(person), v=10.0)
    assert 0.0 < evader.shift <= evader.gains.max_cross  # towards the middle of the road
    evader = Evader()
    cap = _run(evader, _seen(person, (90.0, 3.4, -15.0, 4)), v=10.0)
    assert evader.shift == 0.0 and cap <= -2.0           # traffic coming: slow down instead


def test_eases_off_for_someone_walking_along_the_shoulder():
    walker = (60.0, -1.85, 1.4, 5)                       # near side at the edge of the road on the car's side
    evader = Evader()
    cap = _run(evader, _seen(walker), v=24.0, seconds=0.6)
    assert cap is not None and cap < 0.0 and evader.reason
    # And, once they have been there a moment, moves away from them towards the middle where it can.
    assert evader.shift > 0.0
    # Further off, it slows less; far enough, not at all.
    caps = []
    for left in (-2.05, -2.85, -3.65):
        e = Evader()
        caps.append(_run(e, _seen((70.0, left, 1.4, 5)), v=18.0, seconds=0.1) or 0.0)
    assert caps[0] < caps[1] < caps[2] <= 0.0
    assert _run(Evader(), _seen((40.0, -5.65, 1.4, 5)), v=24.0) is None


def test_passes_people_at_town_speed_without_slowing():
    # Someone on the sidewalk 4 m off the line at 25 mph is no reason to brake.
    assert _run(Evader(), _seen((25.0, -4.0, 1.4, 5)), v=11.0) is None


def test_a_cyclist_riding_along_is_passed_at_their_speed_plus_a_margin():
    evader = Evader()
    # A cyclist at 6 m/s, 1.8 m to the side: the car may pass a good deal faster, not at 25 m/s.
    cap = _run(evader, _seen((50.0, -1.8, 6.0, 6)), v=25.0, seconds=0.1)
    assert cap is not None and cap < 0.0
    assert _run(Evader(), _seen((50.0, -1.8, 6.0, 6)), v=11.0, seconds=0.1) is None


def test_the_planner_carries_the_shift_into_the_line_and_the_error():
    planner = PlannerPreviewer()
    line = [(0.0, float(z)) for z in range(0, 200, 5)]
    planner.set_plan(line, [{"start_s": 0.0, "end_s": 200.0, "limit_mph": 30}], {})
    here = (0.0, 0.0, 50.0)
    on_line = planner.immediate_target(here, 10.0, 0.0).lateral_error
    planner.line_shift = -1.5                            # the line moves 1.5 m to the right
    moved = planner.immediate_target(here, 10.0, 0.0)
    assert moved.lateral_error - on_line == 1.5          # so the car is now 1.5 m left of it
    assert moved.road_lateral_error == planner.immediate_target(here, 10.0, 0.0).road_lateral_error
    points = planner.driving_line_points(40.0, 60.0)
    assert all(abs(p[4] + 1.5) < 1e-9 for p in points)


def test_an_oncoming_car_in_its_own_lane_on_an_ordinary_road_is_left_alone():
    """Lanes of 3 m: its near side, which is what the radar sees, is about 2 m off the line."""
    evader = Evader()
    for near_side in (2.0, 2.4, 2.9):
        assert _run(evader, _seen((25.0, near_side, -12.0, 4)), v=12.0) is None
        assert evader.shift == 0.0 and evader.reason == ""


def test_a_glimpse_or_a_close_car_in_its_own_lane_does_not_move_it():
    evader = Evader()
    # Near side 1.0 m off the line: 0.2 m of room wanted, too little to move for.
    assert _run(evader, _seen((30.0, 1.0, -12.0, 4)), v=12.0) is None
    assert evader.shift == 0.0
    # One stray return well over the line, then gone.
    evader.step(_seen((40.0, 0.0, -12.0, 4)), 12.0, RIGHT, 0.1)
    _run(evader, None, seconds=1.0)
    assert evader.shift == 0.0 and evader.reason == ""


def test_holds_its_lane_creeping_through_a_crowd():
    # Someone beside the path on the car's side, others across the middle: no easing over.
    crowd = _seen((6.0, -1.3, 0.0, 5), (8.0, 1.5, 0.0, 5), (9.0, 3.4, 0.0, 5))
    evader = Evader()
    _run(evader, crowd, v=1.0, seconds=3.0)
    assert evader.shift == 0.0 and evader.target == 0.0
    # Someone standing in the path is stopped for, not eased away from.
    evader = Evader()
    _run(evader, _seen((9.0, 0.0, 0.0, 5)), v=12.0, seconds=3.0)
    assert evader.shift == 0.0


def test_room_is_made_as_a_bend_from_the_car_not_a_slide():
    """The line stays on the car and curves over ahead of it (see PIDDriveController._shift_line)."""
    from types import SimpleNamespace

    from src.controllers.pid import PIDDriveController

    planner = SimpleNamespace(_last_projection=(100.0, 0.0, 0.0), room=None, line_shift=0.0)
    planner.room_at = lambda s: 0.0 if planner.room is None else planner.room.sample(s)[0]
    pid = PIDDriveController()
    pid._env = SimpleNamespace(_planner=planner)
    pid._shift_line(1.2, v=15.0)
    assert planner.line_shift == 0.0
    assert planner.room_at(100.0) == pytest.approx(0.0)              # still under the car
    assert planner.room_at(100.0 + planner.room.length) == pytest.approx(1.2)
    # A small change of mind keeps the bend; going back is a bend from where the car is.
    room = planner.room
    pid._shift_line(1.25, v=15.0)
    assert planner.room is room
    planner._last_projection = (110.0, 0.0, 0.0)
    here = planner.room_at(110.0)
    pid._shift_line(0.0, v=15.0)
    assert planner.room_at(110.0) == pytest.approx(here)
    assert planner.room_at(110.0 + planner.room.length) == pytest.approx(0.0)


def test_a_flickering_oncoming_car_does_not_make_the_line_flutter():
    # Seen one moment, missed the next: where the line is going is set once and held.
    evader = Evader()
    car = _seen((50.0, 0.5, -12.0, 4))
    _run(evader, car, v=8.0, seconds=2.0)          # past the moment it waits before moving
    aims = {evader.target}
    for i in range(30):
        _run(evader, car if i % 2 else None, v=8.0, seconds=0.1)
        aims.add(evader.target)
    assert len(aims) == 1 and evader.target < 0.0


def test_slowing_to_pass_someone_eases_on_rather_than_switching():
    # Too close beside the path to give room: no step in the braking either side of 5 m/s,
    # where a brake switched on and off would make the car pulse.
    seen = _seen((20.0, -1.0, 0.0, 5))
    below, above = (_run(Evader(), seen, v=v, seconds=0.5, moving=False) or 0.0 for v in (4.95, 5.05))
    assert abs(above - below) < 0.2


def test_holds_its_lane_and_slows_rather_than_edge_towards_people_at_the_roadside():
    evader = Evader()
    # An oncoming car over the line, and someone walking on the car's own side, 4 m off.
    cap = _run(evader, _seen((50.0, 0.5, -12.0, 4), (30.0, -4.0, 1.5, 5)), v=11.0)
    assert evader.shift == 0.0
    assert cap is not None and cap < 0.0 and "people" in evader.reason
    # With them well back from the road it moves over as before.
    evader = Evader()
    _run(evader, _seen((50.0, 0.5, -12.0, 4), (30.0, -7.0, 1.5, 5)), v=11.0)
    assert evader.shift < 0.0
