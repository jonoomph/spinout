"""One smooth curve through what lies in the road (src/controllers/weave.py)."""

import numpy as np

from src.controllers.weave import Block, Shape, fit, merged

RIGHT = -1.0                 # traffic keeps right: the middle of the road is to the left
LO, HI = -1.8, 3.9           # as far right as the shoulder, as far left as the far edge


def lateral(d, v, step=1.0):
    """The sideways acceleration a curve of offsets peaks at, driven at ``v``."""
    return v * v * np.abs(np.diff(d, 2)).max() / (step * step)


def test_a_flat_strip_in_the_middle_of_the_lane_is_let_pass_between_the_wheels():
    d, _, v = fit([Block(40.0, 41.0, -0.4, 0.4, 0.15, low=True)], 0.0, 0.0, LO, HI, 12.0, RIGHT)
    assert np.abs(d).max() < 1e-3 and v == 12.0


def test_a_pothole_under_a_wheel_is_missed_with_a_small_step_aside():
    d, _, v = fit([Block(40.0, 41.0, 0.7, 1.0, 0.15, low=True)], 0.0, 0.0, LO, HI, 12.0, RIGHT)
    assert 0.2 < np.abs(d).max() < 0.6 and v == 12.0
    assert lateral(d, v) < 1.0


def test_a_barrel_is_gone_round_on_a_smooth_curve_back_soon_after():
    barrel = Block(40.0, 41.0, -0.3, 0.3, 0.45)
    d, _, v = fit([barrel], 0.0, 0.0, LO, HI, 12.0, RIGHT)
    k = slice(40, 46)                                             # while the car is alongside it
    assert (d[k] + 0.92 <= -0.3 - 0.45 + 1e-6).all() or (d[k] - 0.92 >= 0.3 + 0.45 - 1e-6).all()
    assert lateral(d, v) <= Shape().lat_most * 1.05
    assert np.abs(d[:10]).max() < 0.2                             # hardly moved, 30 m short of it
    assert abs(d[-1]) < 0.01


def test_it_never_leans_the_wrong_way_first():
    d, _, _ = fit([Block(60.0, 61.0, x - 0.3, x + 0.3, 0.45) for x in np.arange(-1.2, 1.21, 0.4)],
                  0.0, 0.0, LO, HI, 13.0, RIGHT)
    side = np.sign(d[np.argmax(np.abs(d))])
    assert (side * d[:60] >= -0.03).all()


def test_something_across_the_road_that_asks_nothing_does_not_hold_the_line_back():
    # A car parked on this side to be given room, and one across the road a little nearer
    # that is nowhere near the line.  The one across is no reason to wait until level with
    # it before moving over: that left two metres to do it in, and the curve swung in
    # towards the kerb first for a run at it.
    mine = [Block(28.7, 39.1, -2.96, -1.15, 0.87), Block(33.9, 44.3, -2.95, -1.16, 0.87)]
    across = [Block(26.2, 37.1, 4.28, 6.14, 0.87), Block(31.8, 42.7, 4.36, 6.22, 0.87)]
    alone, _, _ = fit(mine, 0.0, 0.0, -0.74, 1.27, 10.7, RIGHT)
    both, _, _ = fit(mine + across, 0.0, 0.0, -0.74, 1.27, 10.7, RIGHT)
    assert both.min() > -0.03 and both.max() < alone.max() + 0.05
    assert lateral(both, 10.7) < lateral(alone, 10.7) + 0.1


def test_things_too_close_to_go_between_are_gone_round_as_one():
    pair = [Block(30.0, 31.0, -0.5, 0.0, 0.45), Block(31.5, 32.5, 0.6, 1.0, 0.45)]
    assert len(merged(pair, Shape())) == 1
    apart = [Block(30.0, 31.0, -2.5, -2.0, 0.45), Block(30.0, 31.0, 1.5, 2.0, 0.45)]
    assert len(merged(apart, Shape())) == 2                       # a lane's width between them


def test_too_sharp_to_drive_at_speed_and_it_is_driven_slower():
    # Something across the lane only 15 m on, at 20 m/s: no comfortable curve fits, so slower.
    d, _, v = fit([Block(15.0, 16.0, -0.8, 0.8, 0.5)], 0.0, 0.0, LO, HI, 20.0, RIGHT)
    assert v < 20.0 and lateral(d, v) <= Shape().lat_most * 1.1


def test_the_side_already_taken_is_kept():
    box = Block(40.0, 41.0, -0.05, 0.05, 0.45)                  # dead centre: either way as good
    left, _, _ = fit([box], 0.0, 0.0, LO, HI, 10.0, RIGHT, before=np.full(80, 1.6))
    right, _, _ = fit([box], 0.0, 0.0, LO, HI, 10.0, RIGHT, before=np.full(80, -1.6))
    assert left[42] > 0.0 > right[42]
