"""The comma-style device: motion sensors, cameras, labels and commands."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from src.controllers.pid import PIDDriveController
from src.sim.control_api import DriverCommand
from src.sim.device import CameraSpec, Device, DriveLog, PLAN_POINTS, T_IDXS, X_IDXS, sample_ahead, to_device_frame
from src.sim.environment import Environment


def _env(world: str = "test_stop", seed: int = 4, drive: bool = True):
    env = Environment({"seed": seed, "world": world, "weather": "dry", "dt": 0.01, "substeps": 3}, mode="train")
    env.reset(seed=seed)
    if drive:
        controller = PIDDriveController()
        controller.attach(env)
        env.attach_controller(controller)
        controller.enable()
    return env


def _run(env, seconds: float, command=None):
    for _ in range(int(round(seconds * 100))):
        env.step(command)


# -- grids and geometry ------------------------------------------------------


def test_label_grids_match_openpilot():
    assert len(T_IDXS) == len(X_IDXS) == PLAN_POINTS == 33
    assert T_IDXS[0] == 0.0 and T_IDXS[-1] == pytest.approx(10.0)
    assert X_IDXS[0] == 0.0 and X_IDXS[-1] == pytest.approx(192.0)
    # Bunched up close: quadratic spacing.
    assert T_IDXS[16] == pytest.approx(2.5) and X_IDXS[16] == pytest.approx(48.0)


def test_camera_matrix_matches_the_field_of_view():
    road, wide = CameraSpec(fov_deg=40.0), CameraSpec(fov_deg=120.0)
    # A point at the edge of the field of view lands on the edge of the picture.
    for camera in (road, wide):
        edge = math.tan(math.radians(camera.fov_deg) / 2.0)
        u = camera.intrinsics @ np.array([edge, 0.0, 1.0])
        assert u[0] / u[2] == pytest.approx(camera.width)
        assert u[1] / u[2] == pytest.approx(camera.height / 2.0)
    # The real road camera's focal length is about 2650 px.
    assert road.focal_px == pytest.approx(2648.0, rel=0.01)
    small = road.scaled(0.25)
    assert (small.width, small.height, small.fov_deg) == (482, 302, 40.0)


def test_device_frame_is_forward_right_down():
    forward, right, up = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    origin = np.array([10.0, 2.0, 5.0])
    ahead = to_device_frame(origin + 7.0 * forward, origin, forward, right, up)
    beside = to_device_frame(origin + 2.0 * right, origin, forward, right, up)
    below = to_device_frame(origin - 1.2 * up, origin, forward, right, up)
    assert np.allclose(ahead, [7.0, 0.0, 0.0])
    assert np.allclose(beside, [0.0, 2.0, 0.0])
    assert np.allclose(below, [0.0, 0.0, 1.2])


def test_sample_ahead_reads_a_line_at_set_distances():
    x = np.linspace(-5.0, 100.0, 211)
    line = np.column_stack([x, 0.02 * x - 1.5, np.full_like(x, 1.2)])
    out = sample_ahead(line)
    reached = X_IDXS <= 100.0
    assert np.allclose(out[reached, 0], 0.02 * X_IDXS[reached] - 1.5)
    assert np.allclose(out[reached, 1], 1.2)
    # Beyond the end of the line there is nothing to report.
    assert np.isnan(out[~reached]).all()


def test_sample_ahead_leaves_gaps_and_stops_where_a_line_turns_back():
    x = np.linspace(0.0, 190.0, 191)
    line = np.column_stack([x, np.ones_like(x), np.ones_like(x)])
    line[40:61] = np.nan                      # no paint from 40 m to 60 m
    out = sample_ahead(line)
    gap = (X_IDXS > 39.0) & (X_IDXS < 61.0)
    assert gap.any() and np.isnan(out[gap]).all()
    assert np.isfinite(out[~gap & (X_IDXS <= 190.0)]).all()
    # A line that doubles back (a hairpin) is reported only up to the bend.
    hairpin = np.array([[0.0, 0.0, 1.0], [30.0, 0.0, 1.0], [30.0, 5.0, 1.0], [0.0, 5.0, 1.0]])
    out = sample_ahead(hairpin)
    assert np.allclose(out[X_IDXS <= 30.0, 0], 0.0)
    assert np.isnan(out[X_IDXS > 30.0]).all()


# -- motion sensors ----------------------------------------------------------


def test_at_rest_the_accelerometer_reads_gravity_and_the_gyroscope_nothing():
    env = _env(drive=False)
    _run(env, 3.0, DriverCommand(brake=1.0))
    device = Device(env)
    readings = []
    for _ in range(50):
        env.step(DriverCommand(brake=1.0))
        readings.append(device.read(images=False))
    accel = np.mean([f.accelerometer for f in readings], axis=0)
    gyro = np.mean([f.gyroscope for f in readings], axis=0)
    # Specific force points up, which is minus z in the device frame.  The
    # road is not quite level, so a little shows on the other axes.
    assert accel[2] == pytest.approx(-9.81, abs=0.15)
    assert np.linalg.norm(accel) == pytest.approx(9.81, abs=0.1)
    assert np.abs(gyro).max() < 0.01
    assert readings[-1].speed < 0.05


def test_sensors_follow_the_motion_of_the_car():
    env = _env(drive=False)
    device = Device(env)
    _run(env, 1.0)
    # Pulling away: pushed back in the seat, so forward acceleration.
    forward = []
    for _ in range(150):
        env.step(DriverCommand(throttle=0.6))
        forward.append(device.read(images=False).accelerometer[0])
    assert np.mean(forward) > 0.5
    # Turning left: the gyroscope's yaw (about the down axis) is negative, the
    # bearing falls, the push is to the left and the wheel angle is positive.
    frames = []
    for _ in range(150):
        env.step(DriverCommand(steer=0.3, throttle=0.3))
        frames.append(device.read(images=False))
    yaw = np.mean([f.gyroscope[2] for f in frames[50:]])
    side = np.mean([f.accelerometer[1] for f in frames[50:]])
    speed = np.mean([f.speed for f in frames[50:]])
    assert frames[-1].steering_angle_deg > 5.0
    assert yaw < -0.05 and side < -0.2
    # Sideways acceleration in a turn is speed times yaw rate; the body also
    # leans out of the turn, which adds a share of gravity to the reading.
    assert speed * yaw * 2.0 < side <= speed * yaw * 0.8
    # The gyroscope agrees with how the bearing actually changed.
    turned = (frames[-1].bearing_deg - frames[50].bearing_deg + 180.0) % 360.0 - 180.0
    assert math.radians(turned) == pytest.approx(yaw * (frames[-1].time - frames[50].time), rel=0.1)
    # Velocity is forward in the device's own frame.
    assert frames[-1].velocity[0] == pytest.approx(frames[-1].speed, rel=0.02)


def test_pitch_and_roll_rates_match_how_the_body_moves():
    env = _env(drive=False)
    body = env.car.body
    for spin in ([0.3, 0.0, 0.0], [0.0, 0.0, 0.4], [0.0, 0.5, 0.0], [0.2, -0.3, 0.1]):
        body.angvel = body.rot.rotate(np.array(spin))
        gyro = np.asarray(env._compute_state(body.vel.copy()).gyroscope)
        # Move the body's axes on a moment with that spin and see what they did.
        w = np.asarray(body.angvel, dtype=float)
        forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
        right = body.rot.rotate(np.array([1.0, 0.0, 0.0]))
        up = body.rot.rotate(np.array([0.0, 1.0, 0.0]))
        step = 1e-4
        forward2, right2 = forward + np.cross(w, forward) * step, right + np.cross(w, right) * step
        nose_up = (forward2 @ up) / step
        turn_right = (forward2 @ right) / step
        right_side_down = -(right2 @ up) / step
        assert np.allclose(gyro, [right_side_down, nose_up, turn_right], atol=1e-6)


# -- commands ----------------------------------------------------------------


def test_command_turns_acceleration_and_wheel_angle_into_controls():
    env = _env(drive=False)
    device = Device(env)
    go, slow = device.command(0.8, 0.0), device.command(-2.0, 0.0)
    assert go.throttle == pytest.approx(0.5) and go.brake == 0.0
    assert slow.brake == pytest.approx(0.5) and slow.throttle == 0.0
    assert device.command(9.0, 0.0).throttle == 1.0 and device.command(-9.0, 0.0).brake == 1.0
    # A steering-wheel angle asked for is the angle the device then reports.
    for wanted in (90.0, -45.0):
        for _ in range(150):
            env.step(device.command(0.5, wanted))
        assert device.read(images=False).steering_angle_deg == pytest.approx(wanted, abs=4.0)


# -- labels ------------------------------------------------------------------


def test_plan_path_is_where_the_car_then_goes():
    env = _env("test_stop", 4)
    device = Device(env)
    _run(env, 12.0)
    frame = device.read(images=False)
    position, forward, right, up = device.pose()
    assert frame.speed > 5.0
    # Read live, the frame cannot know where the car really goes.
    assert np.isnan(frame.path).all() and np.isnan(frame.path_speed).all()
    # The plan starts under the device and runs forward.
    assert np.abs(frame.plan_path[0]).max() < 0.4
    assert np.all(np.diff(frame.plan_path[:, 0]) > -1e-6) and frame.plan_path[-1, 0] > 30.0
    assert frame.plan_speed[0] == pytest.approx(frame.speed, abs=1.0)
    # Drive on, and compare where the device really was at each of those times.
    checked = 0
    for k, t in enumerate(T_IDXS):
        if t > 5.0:
            break
        while env.time < frame.time + t - 1e-9:
            env.step(None)
        actual = to_device_frame(device.pose()[0], position, forward, right, up)
        allowed = 0.5 + 0.06 * np.linalg.norm(actual)
        assert np.linalg.norm(actual - frame.plan_path[k]) < allowed, (k, t, actual, frame.plan_path[k])
        checked += 1
    assert checked >= 20


def test_drive_log_labels_each_frame_with_where_the_device_went():
    env = _env("test_stop", 4)
    device = Device(env)
    _run(env, 8.0)
    log = DriveLog()
    poses = []
    while env.time < 22.0:
        env.step(None)
        if env.time + 1e-9 >= 8.0 + 0.05 * len(log):
            log.add(device.read(images=False).arrays())
            poses.append(device.pose())
    rows = log.arrays()
    n = len(log)
    assert rows["path"].shape == (n, 33, 3) and rows["path_speed"].shape == (n, 33)
    # Frame 0: each point is the device's later position seen from frame 0.
    position, forward, right, up = poses[0]
    checked = 0
    for k, t in enumerate(T_IDXS):
        j = int(np.argmin(np.abs(rows["time"] - rows["time"][0] - t)))
        if abs(rows["time"][j] - rows["time"][0] - t) > 2e-3:
            continue
        checked += 1
        actual = to_device_frame(poses[j][0], position, forward, right, up)
        assert np.allclose(rows["path"][0, k], actual, atol=0.05), (k, rows["path"][0, k], actual)
    assert checked >= 2
    assert np.abs(rows["path"][0, 0]).max() < 1e-6
    assert rows["path_speed"][0, 0] == pytest.approx(rows["speed"][0], abs=1e-4)
    # The last frame has no future to label.
    assert np.isnan(rows["path"][-1, 1:]).all()
    # With no traffic the car keeps to its plan: label and plan agree closely.
    gap = np.linalg.norm(rows["path"][0, :20] - rows["plan_path"][0, :20], axis=1)
    assert np.nanmax(gap) < 2.0


def test_lane_lines_lie_either_side_of_the_car_on_the_road():
    env = _env("test_stop", 4)
    device = Device(env)
    route = env.world.route
    assert route.lines.shape == (len(route.points), 4, 3) and route.edges.shape == (len(route.points), 2, 3)
    seen = 0
    for _ in range(12):
        _run(env, 2.0)
        frame = device.read(images=False)
        lines, edges = frame.lane_lines, frame.road_edges
        near = slice(1, 12)                      # 0.2 m to 23 m ahead
        left, right = lines[1, near, 0], lines[2, near, 0]
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            continue                              # crossing a junction: no paint
        seen += 1
        # The lane's own lines are left (negative) and right of the device, a
        # lane apart, on the road 1.22 m below it.
        assert left[0] < 0.0 < right[0]
        # (Measured sideways, so only close by: round a bend the gap looks wider.)
        assert np.all(right[:5] - left[:5] > 2.5) and np.all(right[:5] - left[:5] < 4.5)
        assert np.allclose(lines[1:3, :6, 1], 1.22, atol=0.35)   # close by; further on the road may climb
        # Lines are in order from left to right, with the pavement outside them.
        for outer, inner in ((lines[0], lines[1]), (lines[2], lines[3])):
            both = np.isfinite(outer[near, 0]) & np.isfinite(inner[near, 0])
            assert np.all(outer[near, 0][both] < inner[near, 0][both])
        assert np.all(edges[0, near, 0] <= left + 1e-6) and np.all(edges[1, near, 0] >= right - 1e-6)
    assert seen >= 6


def test_lane_lines_stop_across_a_junction():
    env = _env("test_city", 2)
    route = env.world.route
    painted = np.isfinite(route.lines[:, 1, 0])
    # Every turn across a junction is a stretch with no lane lines.
    for maneuver in route.maneuvers:
        if maneuver["kind"] in ("left", "right"):
            mid = (route.s > maneuver["s"] + 2.0) & (route.s < maneuver["s"] + 6.0)
            assert mid.any() and not painted[mid].any(), maneuver
    assert 0.5 < painted.mean() < 1.0


def test_frame_arrays_are_ready_to_save():
    env = _env()
    _run(env, 1.0)
    arrays = Device(env).read(images=False).arrays()
    assert arrays["path"].shape == (33, 3) and arrays["lane_lines"].shape == (4, 33, 2)
    assert arrays["plan_path"].shape == (33, 3) and arrays["axes"].shape == (3, 3)
    assert arrays["intent"].shape == (7,) and arrays["intent"].sum() == 1.0
    assert arrays["road_edges"].shape == (2, 33, 2) and arrays["accelerometer"].shape == (3,)
    assert all(isinstance(v, (np.ndarray, np.generic)) for v in arrays.values())


def test_the_drivers_commands_are_labels_while_it_drives():
    env = _env()
    device = Device(env)
    _run(env, 3.0)
    frame = device.read(images=False)
    command = env._controller_last_command
    assert frame.expert_command == pytest.approx([command.steer, command.throttle, command.brake])
    assert frame.expert_accel == pytest.approx(env._controller.speed.last_request)
    assert frame.expert_accel > 0.2 and not frame.expert_should_stop      # pulling away
    assert frame.speed_limit == pytest.approx(env._planner._speed_limit_at(env._planner._last_projection[0]))
    assert frame.speed_limit > 5.0
    arrays = frame.arrays()
    assert arrays["expert_command"].shape == (3,) and arrays["expert_should_stop"].dtype == bool
    # Nobody's labels once the driver has the car, or with no driver at all.
    env._controller.disable()
    _run(env, 0.1, DriverCommand(throttle=0.3))
    frame = device.read(images=False)
    assert math.isnan(frame.expert_accel) and math.isnan(frame.expert_curvature)
    assert np.isnan(frame.expert_command).all() and not frame.expert_should_stop
    assert math.isnan(Device(_env(drive=False)).read(images=False).expert_accel)


def test_the_curvature_label_gives_the_steering_back():
    env = _env()
    device = Device(env)
    _run(env, 4.0)
    wheelbase = float(env.car.wheelbase_m)
    for steer in (-0.6, -0.05, 0.0, 0.2, 0.9):
        curvature = device.curvature_of(steer)
        assert (curvature < 0.0) == (steer > 0.0) or steer == 0.0      # steer left is positive, curvature right
        # As the openpilot bridge steers for a curvature (``OpenpilotController.steer_command``).
        wheel = -math.atan(wheelbase * curvature)
        assert device.command(0.0, math.degrees(wheel) * device.config.steer_ratio).steer == pytest.approx(steer)


def test_standing_at_a_stop_sign_is_labelled_should_stop():
    env = _env()
    device = Device(env)
    stood = False
    for _ in range(300):        # it reaches the sign after about 20 s, and stands there under a second
        _run(env, 0.1)
        frame = device.read(images=False)
        if frame.expert_should_stop:
            stood = True
            assert frame.speed < 0.5 and frame.expert_accel == 0.0 and frame.expert_command[2] > 0.0
            break
    assert stood


# -- cameras -----------------------------------------------------------------


@pytest.fixture(scope="module")
def camera_env():
    """A drive with the renderer running off-screen (skipped where there is no OpenGL)."""
    if os.environ.get("VISUALIZE", "0") in ("", "0"):
        os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    try:
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment(
            {"seed": 4, "world": "test_stop", "weather": "dry", "dt": 0.01, "substeps": 3,
             "realtime": False, "sun_time_hours": 12.0},
            mode="eval",
        )
        env.reset(seed=4)
        env.init_renderer()
    except Exception as error:  # no display or no OpenGL here
        pytest.skip(f"no renderer: {error}")
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    for _ in range(1200):
        env.step(None, [])
    yield env
    pygame.display.quit()


def test_both_cameras_give_full_size_pictures(camera_env):
    device = Device(camera_env)
    frame = device.read()
    for image in (frame.road_image, frame.wide_image):
        assert image.shape == (1208, 1928, 3) and image.dtype == np.uint8
        # Blue sky above, grey road below: a real picture, not a blank one.
        assert image.std() > 10.0
        top, bottom = image[:150].reshape(-1, 3).mean(axis=0), image[-150:].reshape(-1, 3).mean(axis=0)
        assert top[2] - top[0] > 15.0 and abs(bottom[2] - bottom[0]) < top[2] - top[0]
    assert np.abs(frame.road_image.astype(int) - frame.wide_image.astype(int)).mean() > 2.0
    # The window's own view is left as it was.
    view = camera_env.render_ctx
    assert (view.width, view.height) == (camera_env.width, camera_env.height)
    camera_env.step(None, [])


def test_wide_camera_sees_the_road_camera_view_in_its_middle(camera_env):
    device = Device(camera_env)
    frame = device.read(image_scale=0.5)
    road, wide = device.config.road_camera.scaled(0.5), device.config.wide_camera.scaled(0.5)
    assert frame.road_image.shape == (road.height, road.width, 3)
    # The same direction lands at different pixels in the two cameras; the
    # colours there should agree.  Compare a grid of directions.
    diffs = []
    for ty in np.linspace(-0.12, 0.12, 9):
        for tx in np.linspace(-0.3, 0.3, 15):
            ray = np.array([tx, ty, 1.0])
            a, b = road.intrinsics @ ray, wide.intrinsics @ ray
            ua, va, ub, vb = int(a[0]), int(a[1]), int(b[0]), int(b[1])
            pa = frame.road_image[va - 4:va + 5, ua - 4:ua + 5].mean(axis=(0, 1))
            pb = frame.wide_image[vb, ub].astype(float)
            diffs.append(np.abs(pa - pb).mean())
    assert np.median(diffs) < 12.0


def test_lane_line_labels_land_on_the_painted_lines(camera_env):
    device = Device(camera_env)
    camera = device.config.road_camera
    hits = misses = total = 0
    for _ in range(8):
        for _ in range(150):
            camera_env.step(None, [])
        frame = device.read()
        gray = frame.road_image.astype(float).mean(axis=2)

        def pixel(x, y, z):
            u, v, w = camera.intrinsics @ np.array([y, z, x])
            return int(round(u / w)), int(round(v / w))

        for k in (1, 2):
            for i, x in enumerate(X_IDXS):
                y, z = frame.lane_lines[k, i]
                mid = 0.5 * (frame.lane_lines[1, i] + frame.lane_lines[2, i])
                if not (6.0 < x < 45.0 and np.isfinite([y, z]).all() and np.isfinite(mid).all()):
                    continue
                (u, v), (um, vm) = pixel(x, y, z), pixel(x, *mid)
                if not (8 <= u < camera.width - 8 and 8 <= v < camera.height - 8):
                    continue
                total += 1
                # Paint (yellow or white, perhaps a dash) is brighter than the
                # bare road in the middle of the lane at the same distance.
                paint = gray[v - 3:v + 4, u - 8:u + 9].max()
                road = np.median(gray[vm - 3:vm + 4, um - 8:um + 9])
                hits += paint > road + 12.0
                # The same test a third of a lane inside the line finds bare road.
                (ui, vi) = pixel(x, *(frame.lane_lines[k, i] + (mid - frame.lane_lines[k, i]) * 0.66))
                if 8 <= ui < camera.width - 8 and 8 <= vi < camera.height - 8:
                    misses += gray[vi - 3:vi + 4, ui - 8:ui + 9].max() > road + 12.0
    assert total >= 60
    # Dashed lines are bare road between the dashes, so not every label hits;
    # but far more do than just beside the lines.
    assert hits / total > 0.3
    assert hits > 4 * misses


def test_a_lane_change_to_pass_is_the_intent():
    from src.sim.device import INTENTS
    from src.sim.lane_move import LaneMove

    env = _env("test_country", 1)
    _run(env, 2.0)
    device = Device(env)
    s = float(env._planner._last_projection[0])
    env._planner.lane_move = LaneMove(start_s=s + 40.0, width=3.5, length=80.0)
    frame = device.read(images=False, labels=False)
    assert INTENTS[int(np.argmax(frame.intent))] == "lane_change_left"
    assert frame.intent_distance == pytest.approx(40.0, abs=2.0)


def test_stats_count_the_drive():
    env = _env("test_stop", 4)
    _run(env, 15.0)
    rows = dict(env.stats())
    assert env.distance_m > 50.0 and env.top_speed > 5.0
    assert rows["Time driving"] == "0:15"
    # A second of driving costs one; a pothole taken on the way (this road has a cluster no
    # small move misses altogether) costs its own.
    taken = sum(strike["penalty"] for strike in env.struck)
    assert env.episode_cost == pytest.approx(15.0 + taken, abs=0.05) and taken < 25.0
    assert rows["Score (cost, lower is better)"] == f"{env.episode_cost:.0f}"
    assert rows["Route"].endswith("mi") and "%" in rows["Route"]
    assert rows["Seed"] == "4"          # to drive the same world again (game.py --seed)


def test_pause_screen_draws_the_stats():
    import pygame
    from src.sim.pause import draw_pause

    pygame.font.init()
    surf = pygame.Surface((640, 360), pygame.SRCALPHA)
    draw_pause(surf, [("Score", "12"), ("  time", "12"), ("Distance", "0.10 mi")])
    # Dimmed all over, with lighter text in the middle.
    assert surf.get_at((5, 5)).a > 100
    middle = pygame.surfarray.pixels3d(surf)[200:440, 60:300]
    assert middle.max() > 200


def test_clicking_the_seed_copies_it_and_says_so(monkeypatch):
    import types

    import pygame
    from src import game
    from src.sim import window
    from src.sim.pause import draw_pause

    pygame.font.init()
    surf = pygame.Surface((1024, 640), pygame.SRCALPHA)
    rows = [("Score", "12"), ("Distance", "0.10 mi"), ("Seed", "535528")]
    env = types.SimpleNamespace(cfg={"seed": 535528}, pause_rows=draw_pause(surf, rows))
    copied = []
    monkeypatch.setattr(window, "copy_text", lambda text: copied.append(text) or True)
    click = game.SeedClick()
    seed_row = env.pause_rows["Seed"]
    # A click elsewhere does nothing; one on the seed copies it.
    assert not click.handle(env, pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5)))
    assert click.notes() is None
    assert click.handle(env, pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=seed_row.center))
    assert copied == ["535528"] and click.notes() == {"Seed": "Copied"}
    # The card says so, the seed still showing, and its rows stay where they were.
    again = pygame.Surface((1024, 640), pygame.SRCALPHA)
    assert draw_pause(again, rows, notes=click.notes())["Seed"] == seed_row
    # Back to driving, the note and the card's rows are gone.
    click.leave(env)
    assert click.notes() is None and env.pause_rows == {}


def test_the_clipboard_takes_text():
    import pygame
    from src.sim.window import copy_text

    pygame.display.init()
    try:
        pygame.display.set_mode((64, 64))
    except pygame.error:
        pytest.skip("no display")
    assert copy_text("535528") in (True, False)          # never raises, wherever it runs


def test_a_long_note_on_the_pause_card_is_wrapped_not_run_off_the_screen():
    import pygame

    from src.sim.pause import draw_pause

    pygame.font.init()
    long = "Distant buildings are very distracting when half drawn, should we draw all buildings for a world? " * 2
    short = pygame.Surface((1280, 800), pygame.SRCALPHA)
    one = draw_pause(short, [("Note", "a wide turn"), ("Seed", "123456")], title="Mark 3")
    surf = pygame.Surface((1280, 800), pygame.SRCALPHA)
    rows = draw_pause(surf, [("Note", long.strip()), ("Seed", "123456")], title="Mark 3")
    # The row is on the screen, with room either side, and taller for its extra lines.
    assert 0 < rows["Note"].left and rows["Note"].right < 1280
    assert rows["Note"].height > 2 * one["Note"].height
    assert rows["Seed"].top >= rows["Note"].bottom
    # One unbroken word longer than a line is cut too.
    rows = draw_pause(surf, [("Note", "x" * 200)], title="Mark 3")
    assert rows["Note"].right < 1280 and rows["Note"].height > one["Note"].height



def test_a_note_being_typed_wraps_without_the_card_growing_and_stops_at_four_lines():
    import pygame

    from src.sim.pause import NOTE_LINES, draw_pause, note_fits

    pygame.font.init()
    size = (1280, 800)
    surf = pygame.Surface(size, pygame.SRCALPHA)
    rows = {"Seed": "123456", "Time": "1:47", "Distance": "0.84 mi"}
    widths, heights, text = set(), [], ""
    words = "taillights flicker on traffic cars and they are not emissive either so hard to see ".split() * 6
    for word in words:
        trial = (text + " " + word).strip()
        if not note_fits(size, trial + "_"):
            break
        text = trial
        drawn = draw_pause(surf, [("Note", text + "_"), *rows.items()], title="Mark 1", typed="Note")
        widths.add(drawn["Seed"].width)
        heights.append(drawn["Note"].height)
    assert len(widths) == 1                                  # the card never stretched
    assert heights[-1] > 3 * heights[0]                      # it gained lines instead
    assert 150 < len(text) and not note_fits(size, text + " " + "x" * 60)
    assert note_fits(size, "x") and NOTE_LINES == 4
