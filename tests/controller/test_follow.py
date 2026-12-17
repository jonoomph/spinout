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



def test_the_line_heading_where_each_is_is_measured_for_its_width_across_the_line():
    """On a bend a truck square to the road is as wide as it is, however it is turned to the car."""
    import math
    from types import SimpleNamespace

    from src.controllers.follow import LeadFinder
    from src.sim.planner import PlannerPreviewer

    bend = math.radians(20.0)
    pts = [(0.0, float(z)) for z in range(0, 101, 5)]
    pts += [(math.sin(bend) * d, 100.0 + math.cos(bend) * d) for d in range(5, 121, 5)]
    planner = PlannerPreviewer()
    planner.set_plan(pts, [{"start_s": 0.0, "end_s": 1e9, "speed_mph": 30.0}])
    planner._last_projection = (0.0, 0.0, 0.0)
    env = SimpleNamespace(_planner=planner)
    pose = (np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    far = 100.0 + math.cos(bend) * 60.0
    angles = np.full(2, np.nan)
    LeadFinder._beside_line(env, pose, np.array([50.0, far]), np.array([0.0, -math.sin(bend) * 60.0]),
                            np.full((2, 2), np.nan), angles)
    assert angles[0] == pytest.approx(0.0, abs=0.02)
    assert abs(angles[1]) == pytest.approx(bend, abs=0.03)


def test_one_that_has_gone_round_the_corner_is_a_street_away_not_off_the_nose(monkeypatch):
    """How far on the lead is, and how fast, are along the path: round a corner that is not the way the car points."""
    import math
    from types import SimpleNamespace

    from src.controllers import follow
    from src.sim.planner import PlannerPreviewer
    from src.sim.truth import Known

    # Up z for 12 m, then round to the right and away along x.
    pts = [(0.0, float(z)) for z in range(0, 7, 2)]
    pts += [(6.0 - 6.0 * math.cos(a), 6.0 + 6.0 * math.sin(a)) for a in np.linspace(0.0, math.pi / 2.0, 12)[1:]]
    pts += [(6.0 + float(d), 12.0) for d in range(2, 121, 2)]
    planner = PlannerPreviewer()
    planner.set_plan(pts, [{"start_s": 0.0, "end_s": 1e9, "speed_mph": 25.0}])
    planner._last_projection = (0.0, 0.0, 0.0)
    env = SimpleNamespace(_planner=planner, car=object())
    pose = (np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    monkeypatch.setattr(follow, "mount_pose", lambda car, mount: pose)
    # A car 30 m down the street the path turns into, driving away at 7 m/s: 12 m ahead of
    # the nose as the car points, and going nowhere that way.
    one = np.ones(1)
    away = Known(uid=one.astype(int), kind=4 * one.astype(int), ahead=12.0 * one, left=-30.0 * one,
                 centre_ahead=12.0 * one, centre_left=-30.0 * one, speed=0.0 * one, cross=-7.0 * one,
                 half_len=2.3 * one, half_wid=0.95 * one, heading=math.pi / 2.0 * one, accel=0.0 * one)
    finder = follow.LeadFinder()
    monkeypatch.setattr(finder.truth, "look", lambda env: away)
    lead = finder.find(env, _telemetry(1.0, 5.0), 0.1)
    assert lead is not None and lead.distance > 35.0
    assert lead.speed == pytest.approx(7.0, abs=0.3)
    # ...so pulling away from the stop line is not held back for it.
    assert follow_accel(lead, 1.0, finder.gains) > 1.5


def test_never_closes_up_on_a_lead_nearer_than_it_would_stand_behind():
    # A van turning out just in front, pulling away: followed at a walk, not driven up to its bumper.
    gains = FollowGains()
    for v, lead_v in [(2.0, 6.0), (5.0, 9.0), (0.5, 3.0)]:
        assert follow_accel(Lead(0.5 * gains.standstill, lead_v, v - lead_v), v, gains) <= 0.0
