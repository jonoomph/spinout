"""Adaptive cruise: picking the lead and keeping the gap."""

import numpy as np
import pytest

from src.controllers.follow import FollowGains, Lead, follow_accel, path_offset
from src.controllers.longitudinal import SpeedController
from src.sim.control_api import FuturePreview, PlannerTarget, TelemetrySnapshot, VehicleState


def _telemetry(v, plan, curvature=0.0):
    dist = tuple(float(d) for d in np.arange(0.0, 80.0, 2.0))
    future = FuturePreview(speed=tuple(plan for _ in dist), long_accel=tuple(0.0 for _ in dist), dt=0.1,
                           curvature=tuple(curvature for _ in dist), distance=dist,
                           lat_accel=tuple(0.0 for _ in dist), roll_lataccel=tuple(0.0 for _ in dist))
    return TelemetrySnapshot(state=VehicleState(v_ego=v), target=PlannerTarget(speed=plan, curvature=curvature),
                             future=future)


def test_settles_at_the_time_gap_behind_a_slower_lead():
    gains = FollowGains()
    v, gap, lead_v, dt = 25.0, 80.0, 15.0, 0.05
    hardest = 0.0
    for _ in range(int(60 / dt)):
        a = float(np.clip(follow_accel(Lead(gap, lead_v, v - lead_v), v, gains), -6.0, 2.0))
        hardest = min(hardest, a)
        v = max(v + a * dt, 0.0)
        gap += (lead_v - v) * dt
        assert gap > 2.0
    assert abs(v - lead_v) < 0.2
    assert abs(gap - (gains.standstill + gains.time_gap * lead_v)) < 1.5
    assert hardest > -3.5                      # an ordinary catch-up is not an emergency


def test_stops_behind_a_stopped_vehicle():
    gains = FollowGains()
    v, gap, dt = 20.0, 90.0, 0.05
    for _ in range(int(40 / dt)):
        a = float(np.clip(follow_accel(Lead(gap, 0.0, v), v, gains), -6.0, 2.0))
        v = max(v + a * dt, 0.0)
        gap -= v * dt
    assert v < 0.05
    assert 1.5 < gap < gains.standstill + 2.0


def test_the_path_is_followed_round_a_bend():
    straight = path_offset(_telemetry(15.0, 15.0), np.array([40.0]))
    left = path_offset(_telemetry(15.0, 15.0, curvature=0.01), np.array([40.0]))
    assert abs(straight[0]) < 1e-6
    assert abs(left[0] - 0.5 * 0.01 * 40.0 ** 2) < 1.0      # 8 m to the left, 40 m on


def test_the_pedals_take_the_lower_of_plan_and_lead():
    free, held = SpeedController(), SpeedController()
    for _ in range(20):
        t_free, b_free = free.step(_telemetry(10.0, 20.0), None, 0.1)
        t_held, b_held = held.step(_telemetry(10.0, 20.0), None, 0.1, follow=-2.0)
    assert t_free > 0.2 and b_free == 0.0
    assert t_held == 0.0 and b_held > 0.05


def test_far_traffic_on_a_bend_is_placed_in_its_own_lane():
    """Measured from the line itself, not a line carried on straight from the preview's end."""
    from src.controllers.follow import _beside_line_points

    # A road bending left with a 300 m radius, the car at its start heading up z.
    r = 300.0
    stations = np.arange(0.0, 250.0, 1.0)
    angle = stations / r
    xs, zs = r - r * np.cos(angle), r * np.sin(angle)
    # Left-pointing normal: towards the centre of the bend at (r, 0).
    nx, nz = np.cos(angle), -np.sin(angle)
    points = np.column_stack([xs, zs, nx, nz])
    # An oncoming car 150 m round the bend, 7 m to the left of the line (the far lanes).
    k = 150
    car = np.array([xs[k] + 7.0 * nx[k], zs[k] + 7.0 * nz[k]])
    beside = _beside_line_points(points, stations, car[None, :], np.array([150.0]), np.array([95.0]))
    assert beside[0] == pytest.approx(7.0, abs=0.3)
    # Carried on straight from the car, the same car looks to be 30 m off to the left:
    # and on a right-hand bend, it would look to be in the car's own lane.
    assert abs(car[0] - 0.0) > 30.0
