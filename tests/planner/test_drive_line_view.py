"""The driving line's colours, chevrons and stop bars."""

import numpy as np
import pytest

from src.sim.drive_line_view import (
    CHEVRON_COLOR,
    accel_color,
    build_line_vertices,
    chevron_spacing,
    chevron_stations,
)


def test_colour_runs_from_green_to_red_with_braking():
    assert accel_color(0.0)[:3] == (0.0, 1.0, 0.0)
    assert accel_color(1.3)[:3] == (0.0, 1.0, 0.0)  # accelerating stays green
    amber = accel_color(-0.8)
    assert amber[0] == pytest.approx(1.0) and 0.5 < amber[1] < 1.0
    red = accel_color(-1.6)
    assert red[0] == pytest.approx(1.0) and red[1] < 0.2
    assert accel_color(-5.0) == pytest.approx(red)
    # More braking is never greener.
    greens = [accel_color(-b)[1] - accel_color(-b)[0] for b in np.linspace(0.0, 2.0, 30)]
    assert all(b <= a + 1e-9 for a, b in zip(greens, greens[1:]))


def test_chevrons_get_closer_with_stronger_speed_changes():
    assert chevron_spacing(0.0) is None
    assert chevron_spacing(0.1) is None
    gentle, firm, hard = chevron_spacing(0.3), chevron_spacing(-0.8), chevron_spacing(1.5)
    assert gentle > firm > hard


def test_chevrons_stay_put_on_the_road():
    accels = [-1.5] * 40
    near = chevron_stations([100.0 + i for i in range(40)], accels)
    further_back = chevron_stations([97.3 + i for i in range(40)], accels)
    shared = {round(s, 6) for s, _ in near} & {round(s, 6) for s, _ in further_back}
    assert len(shared) >= 10
    assert all(abs(s / 2.5 - round(s / 2.5)) < 1e-9 for s, _ in near)


def _line(accels, bars=()):
    n = len(accels)
    stations = [float(i) for i in range(n)]
    points = [(0.0, float(i), -1.0, 0.0) for i in range(n)]  # heading +z, left is -x
    return build_line_vertices(
        stations, points, accels, lambda x, z: 0.0, width=0.35, lift=0.07, stop_bars=bars
    ).reshape(-1, 7)


def test_steady_line_is_a_plain_green_ribbon():
    verts = _line([0.0] * 20)
    assert len(verts) == 19 * 6
    assert np.allclose(verts[:, 3:6], (0.0, 1.0, 0.0))
    assert np.allclose(verts[:, 1], 0.07)


def _chevron_tips(verts):
    """Station of each chevron's point and of its open end."""
    white = verts[np.all(np.isclose(verts[:, 3:], CHEVRON_COLOR), axis=1)]
    out = []
    for chevron in white.reshape(-1, 12, 7):
        centre = chevron[np.abs(chevron[:, 0]) < 1e-6][:, 2]
        arms = chevron[np.abs(chevron[:, 0]) > 0.3][:, 2]
        out.append((float(centre.mean()), float(arms.mean())))
    return out


def test_braking_chevrons_point_back_and_accelerating_ones_point_ahead():
    braking = _chevron_tips(_line([-1.5] * 20))
    assert braking and all(point < tails for point, tails in braking)
    speeding_up = _chevron_tips(_line([1.3] * 20))
    assert speeding_up and all(point > tails for point, tails in speeding_up)


def test_stop_bar_crosses_the_line_in_the_signal_colour():
    plain = _line([0.0] * 20)
    red = _line([0.0] * 20, bars=[(10.0, "stop")])
    bar = red[len(plain):]
    assert len(bar) == 6
    assert bar[:, 0].max() - bar[:, 0].min() == pytest.approx(2.6)
    assert bar[:, 2].min() == pytest.approx(10.0)
    assert bar[0, 3] > 0.9 and bar[0, 4] < 0.2
    yellow = _line([0.0] * 20, bars=[(10.0, "yellow")])[len(plain):]
    assert yellow[0, 3] > 0.9 and yellow[0, 4] > 0.7
    # A bar beyond the drawn stretch is left out.
    assert len(_line([0.0] * 20, bars=[(50.0, "stop")])) == len(plain)


def test_fast_surface_lookup_is_used_and_falls_back_when_out_of_range():
    n = 12
    stations = [float(i) for i in range(n)]
    points = [(0.0, float(i), -1.0, 0.0) for i in range(n)]
    asked = []

    def slow(x, z):
        asked.append((x, z))
        return 5.0

    def fast(s, lateral):
        return 2.0 + 0.1 * lateral if abs(lateral) <= 1.0 else None

    args = dict(width=0.35, lift=0.07, stop_bars=[(6.0, "stop")])
    verts = build_line_vertices(stations, points, [0.0] * n, slow, surface=fast, **args).reshape(-1, 7)
    ribbon = verts[: (n - 1) * 6]
    assert np.allclose(ribbon[:, 1], 2.07)
    # The stop bar is wider than the lookup reaches: its corners ask the slow way.
    assert len(asked) == 4 and np.allclose(verts[(n - 1) * 6:, 1], 5.09)
    # A line already off to one side reads the ground there.
    asked.clear()
    shifted = build_line_vertices(
        stations, points, [0.0] * n, slow, surface=fast, offsets=[0.5] * n, width=0.35, lift=0.07
    ).reshape(-1, 7)
    assert np.allclose(shifted[:, 1], 2.12) and not asked


def test_an_arrow_does_not_blink_as_the_samples_slide_along():
    # The plan is fixed to the road, and crosses an arrow's threshold just by one.
    from src.sim.drive_line_view import chevron_size

    plan = lambda s: -0.9 - 0.12 * (s - 50.0)              # -1.2 m/s^2 at 52.5 m
    seen = []
    for start in np.arange(40.0, 45.0, 0.18):
        stations = start + np.arange(30.0)
        seen.append({round(s, 3): chevron_size(s, a) for s, a in chevron_stations(stations, [plan(s) for s in stations])})
    for mark in (50.0, 52.5, 55.0, 57.5):
        sizes = [arrows.get(mark, 0.0) for arrows in seen]
        assert max(sizes) - min(sizes) < 1e-6


def test_arrows_grow_past_their_threshold():
    from src.sim.drive_line_view import chevron_size

    assert chevron_size(52.5, -1.19) == 0.0 and 0.0 < chevron_size(52.5, -1.25) < 1.0 and chevron_size(52.5, -2.0) == 1.0
    assert chevron_size(50.0, -0.9) == 1.0 and chevron_size(52.5, -0.9) == 0.0
