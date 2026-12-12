import math

import pytest

from src.sim.planner import PlannerPreviewer


def build_arc_drive_line(radius: float = 50.0, points: int = 25):
    angles = [math.pi * 0.5 * i / (points - 1) for i in range(points)]
    return [
        (radius * math.cos(theta), radius * math.sin(theta))
        for theta in angles
    ]


def test_preview_uses_default_frequency():
    previewer = PlannerPreviewer()
    drive_line = build_arc_drive_line()
    total_length = radius_length(drive_line)
    speed_limits = [
        {
            "start_idx": 0,
            "end_idx": len(drive_line) - 1,
            "start_s": 0.0,
            "end_s": total_length,
            "speed_mph": 30,
            "sign_idx": 0,
        }
    ]
    previewer.set_plan(drive_line, speed_limits)
    position = (drive_line[0][0], 0.0, drive_line[0][1])
    # A 50 m bend is taken at the comfortable cornering speed, not the limit.
    cruise = math.sqrt(previewer.comfort.lat_accel * 50.0)
    assert cruise < 30 * 0.44704
    preview = previewer.preview(position, speed=cruise)

    expected_steps = int(round(previewer.config.horizon_seconds * previewer.config.preview_hz))
    assert len(preview.speed) == expected_steps
    assert preview.dt == pytest.approx(0.1)
    assert all(pytest.approx(cruise, rel=0.02) == v for v in preview.speed)
    assert preview.lat_accel[0] == pytest.approx(previewer.comfort.lat_accel, rel=0.03)
    assert preview.curvature[0] == pytest.approx(1.0 / 50.0, rel=0.02)
    assert preview.distance[0] == 0.0
    assert preview.distance[10] == pytest.approx(cruise * 1.0, rel=0.03)

    heading = math.atan2(
        drive_line[1][0] - drive_line[0][0],
        drive_line[1][1] - drive_line[0][1],
    )
    target = previewer.immediate_target(position, speed=cruise, heading=heading, preview=preview)
    assert target.speed == preview.speed[0]
    assert target.lat_accel == preview.lat_accel[0]
    assert target.lateral_error == pytest.approx(0.0)
    assert target.heading_error == pytest.approx(0.0, abs=0.04)


def test_preview_from_rest_builds_speed_gently():
    previewer = PlannerPreviewer()
    drive_line = [(0.0, float(z)) for z in range(0, 401, 4)]
    previewer.set_plan(drive_line, [{"start_s": 0.0, "end_s": 400.0, "speed_mph": 30}])
    preview = previewer.preview((0.0, 0.0, 5.0), speed=0.0)

    limits = previewer.comfort
    assert preview.speed[0] == pytest.approx(0.0, abs=1e-6)
    assert all(b >= a - 1e-9 for a, b in zip(preview.speed, preview.speed[1:]))
    assert max(preview.speed) <= 30 * 0.44704 + 1e-6
    assert max(preview.long_accel) <= limits.accel + 0.02
    # Acceleration eases in instead of stepping on.
    assert preview.long_accel[0] == pytest.approx(0.0, abs=0.05)
    jerk = [(b - a) / preview.dt for a, b in zip(preview.long_accel, preview.long_accel[1:])]
    assert max(abs(j) for j in jerk) <= 1.6 * limits.jerk


def test_preview_respects_custom_rate():
    previewer = PlannerPreviewer()
    drive_line = build_arc_drive_line()
    total_length = radius_length(drive_line)
    speed_limits = [
        {
            "start_idx": 0,
            "end_idx": len(drive_line) - 1,
            "start_s": 0.0,
            "end_s": total_length,
            "speed_mph": 20,
            "sign_idx": 0,
        }
    ]
    previewer.set_plan(drive_line, speed_limits)
    position = (drive_line[0][0], 0.0, drive_line[0][1])

    preview = previewer.preview(position, speed=0.0, preview_hz=5.0)
    assert preview.dt == pytest.approx(0.2)
    assert len(preview.speed) == int(round(previewer.config.horizon_seconds * 5.0))


def test_projection_sign_convention():
    previewer = PlannerPreviewer()
    drive_line = build_arc_drive_line()
    total_length = radius_length(drive_line)
    speed_limits = [
        {
            "start_idx": 0,
            "end_idx": len(drive_line) - 1,
            "start_s": 0.0,
            "end_s": total_length,
            "speed_mph": 25,
            "sign_idx": 0,
        }
    ]
    previewer.set_plan(drive_line, speed_limits)
    start = (drive_line[0][0], 0.0, drive_line[0][1])
    left = (drive_line[0][0] - 1.0, 0.0, drive_line[0][1])
    right = (drive_line[0][0] + 1.0, 0.0, drive_line[0][1])

    base_target = previewer.immediate_target(start, speed=0.0, heading=math.pi / 2)
    left_target = previewer.immediate_target(left, speed=0.0, heading=math.pi / 2)
    right_target = previewer.immediate_target(right, speed=0.0, heading=math.pi / 2)

    assert base_target.lateral_error == pytest.approx(0.0)
    assert left_target.lateral_error > 0.0
    assert right_target.lateral_error < 0.0


def radius_length(drive_line):
    total = 0.0
    for a, b in zip(drive_line[:-1], drive_line[1:]):
        dx = b[0] - a[0]
        dz = b[1] - a[1]
        total += math.hypot(dx, dz)
    return total


def build_coarse_s_curve(points_per_section: int = 6):
    def smoothstep(s: float) -> float:
        s = max(0.0, min(1.0, s))
        return s * s * (3.0 - 2.0 * s)

    amplitude = 5.0
    z_s_start = 80.0
    s_length = 200.0
    z_s_end = z_s_start + s_length
    pts = []

    for i in range(points_per_section):
        pts.append((0.0, z_s_start * i / max(points_per_section - 1, 1)))

    for i in range(1, points_per_section * 2 + 1):
        t = i / float(points_per_section * 2)
        z = z_s_start + t * s_length
        if t <= 0.25:
            dx = amplitude * smoothstep(t / 0.25)
        elif t <= 0.5:
            dx = amplitude * (1.0 - smoothstep((t - 0.25) / 0.25))
        elif t <= 0.75:
            dx = -amplitude * smoothstep((t - 0.5) / 0.25)
        else:
            dx = -amplitude * (1.0 - smoothstep((t - 0.75) / 0.25))
        pts.append((dx, z))

    for i in range(1, points_per_section + 1):
        t = i / float(points_per_section)
        pts.append((0.0, z_s_end + t * 80.0))
    return pts


def wrapped_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def test_set_plan_resamples_coarse_path_smoothly():
    previewer = PlannerPreviewer()
    drive_line = build_coarse_s_curve(points_per_section=6)
    previewer.set_plan(drive_line, [{"start_s": 0.0, "end_s": float("inf"), "speed_mph": 20.0}])

    assert len(previewer.positions) > len(drive_line) * 8
    assert tuple(previewer.positions[0]) == pytest.approx(drive_line[0])
    assert tuple(previewer.positions[-1]) == pytest.approx(drive_line[-1])
    assert previewer.s[-1] == pytest.approx(radius_length(previewer.positions.tolist()), rel=1e-6)


def test_smoothed_path_reduces_heading_discontinuity_on_coarse_s_curve():
    drive_line = build_coarse_s_curve(points_per_section=6)
    previewer = PlannerPreviewer()
    previewer.set_plan(drive_line, [{"start_s": 0.0, "end_s": float("inf"), "speed_mph": 20.0}])

    raw_headings = [
        math.atan2(b[0] - a[0], b[1] - a[1])
        for a, b in zip(drive_line[:-1], drive_line[1:])
    ]
    raw_max_step = max(
        abs(wrapped_diff(raw_headings[i], raw_headings[i - 1]))
        for i in range(1, len(raw_headings))
    )

    smooth_headings = [
        math.atan2(t[0], t[1])
        for t in previewer.tangents
    ]
    smooth_max_step = max(
        abs(wrapped_diff(smooth_headings[i], smooth_headings[i - 1]))
        for i in range(1, len(smooth_headings))
    )

    assert smooth_max_step < raw_max_step * 0.2


def test_a_lane_move_shows_in_the_line_the_error_and_the_preview():
    from src.sim.lane_move import LaneMove

    planner = PlannerPreviewer()
    line = [(0.0, float(z)) for z in range(0, 400, 5)]
    planner.set_plan(line, [{"start_s": 0.0, "end_s": 400.0, "speed_mph": 40}], {})
    planner.lane_move = LaneMove(start_s=50.0, width=3.5, length=80.0)
    here = (0.0, 0.0, 20.0)
    # Not yet moving over: on the line.  Ahead, the line is a lane over.
    assert abs(planner.immediate_target(here, 15.0, 0.0).lateral_error) < 1e-6
    points = planner.driving_line_points(140.0, 150.0)
    assert all(abs(p[4] - 3.5) < 1e-6 for p in points)
    # Half way over, the car (still on the road line) is to the right of the line.
    mid = planner.immediate_target((0.0, 0.0, 90.0), 15.0, 0.0)
    assert mid.lateral_error == pytest.approx(-1.75, abs=0.05)
    # The preview bends left then right as it goes over.
    preview = planner.preview((0.0, 0.0, 40.0), 15.0)
    assert max(preview.curvature) > 1e-3 and min(preview.curvature) < -1e-3
    # A new plan forgets it.
    planner.set_plan(line, [{"start_s": 0.0, "end_s": 400.0, "speed_mph": 40}], {})
    assert planner.lane_move is None
