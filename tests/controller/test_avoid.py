"""Making room: the driving line moves over for oncoming traffic and comes back."""

from __future__ import annotations

import numpy as np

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
    cap = _run(evader, _seen((50.0, 1.4, -12.0, 4)), v=8.0)
    # Enough that the two pass with air between them, on the right, and no further.
    clear = evader.gains.car_half + 1.0 + evader.gains.margin
    assert evader.shift < 0.0
    assert abs(-evader.shift - (clear - 1.4)) < 0.1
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
    _run(evader, _seen((40.0, 1.2, -12.0, 4)), v=8.0)
    over = evader.shift
    _run(evader, None, seconds=0.6)                      # the first has passed
    _run(evader, _seen((45.0, 1.2, -12.0, 4)), v=8.0)    # and here is the next
    assert evader.shift <= over + 0.05


def test_slows_when_squeezing_by_and_stops_when_there_is_no_room():
    evader = Evader()
    assert _run(evader, _seen((70.0, 1.0, -15.0, 4)), v=20.0) == -1.5
    # Dead ahead and coming: moving over as far as it may is not enough.
    evader = Evader()
    cap = _run(evader, _seen((60.0, -0.6, -10.0, 4)), v=12.0)
    assert cap == -3.5 and abs(evader.shift) == evader.gains.max_shift
    assert "no room" in evader.reason


def test_goes_round_someone_at_the_edge_of_the_lane_only_if_nothing_is_coming():
    person = (18.0, -1.2, 0.0, 5)                        # standing at the kerb side of the lane
    evader = Evader()
    _run(evader, _seen(person), v=10.0)
    assert 0.0 < evader.shift <= evader.gains.max_cross  # towards the middle of the road
    evader = Evader()
    cap = _run(evader, _seen(person, (90.0, 3.4, -15.0, 4)), v=10.0)
    assert evader.shift == 0.0 and cap == -2.0           # traffic coming: slow down instead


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
