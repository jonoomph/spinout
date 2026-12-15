"""Simple regression tests for vehicle acceleration and braking."""

import json
import os
import sys

import numpy as np
import pytest

# Allow running tests directly from repository root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.sim.environment import Environment
from tests.helpers import configure_flat_drive_line

# Target speeds and tolerances for the 0-60/60-0 tests
TARGET_SPEED_MPS = 60 * 0.44704  # 60 mph to m/s
SUCCESS_DIFF = 0.75
VISUALIZE = bool(int(os.environ.get("VISUALIZE", "0")))
TEST_SUN_TIME_HOURS = 12.0


def simulate(env: Environment, accel: bool = True) -> float:
    """Run a simple acceleration or braking simulation and return elapsed time."""

    car = env.car
    dt = env.dt
    substeps = env.substeps
    time = 0.0

    if accel:
        car.accel = 1
        car.brake = 0
        target_speed = TARGET_SPEED_MPS
        speed_fn = lambda: np.linalg.norm(car.body.vel)
    else:
        car.accel = 0
        car.brake = 1
        fwd_vector = car.body.rot.rotate(np.array([0, 0, 1]))
        target_speed = 0.0
        speed_fn = lambda: np.dot(car.body.vel, fwd_vector)

        decel_threshold = 0.5
        consec_limit = 5
        small_count = 0

    prev_speed = speed_fn()

    while time < 60:
        for _ in range(substeps):
            car.update(dt / substeps)

        curr_speed = speed_fn()
        time += dt

        if accel:
            # interpolate the final accel step
            if prev_speed < target_speed <= curr_speed:
                span = (curr_speed - prev_speed) + 1e-8
                ratio = (target_speed - prev_speed) / span
                time -= dt * (1 - ratio)
                break

        else:
            # compute full‑step acceleration
            acc = (curr_speed - prev_speed) / dt

            # count tiny decelerations
            if abs(acc) < decel_threshold:
                small_count += 1
            else:
                small_count = 0

            # break when we've truly stopped
            if curr_speed <= 0 or small_count >= consec_limit:
                break

        prev_speed = curr_speed

    return time


def coast_with_wind(env: Environment, wind_vec, seconds: float = 3.0, speed: float = 20.0):
    """Reset ``env`` and coast at ``speed`` under a fixed ``wind_vec``."""

    env.reset()
    configure_flat_drive_line(env)
    env.wind_system = None
    env.wind_sample = None

    car = env.car
    car.accel = 0
    car.brake = 0
    car.steer = 0

    forward = car.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    car.body.vel[:] = forward * speed
    car.body.angvel[:] = 0.0
    start_pos = car.body.pos.copy()
    car.set_wind(np.array(wind_vec, dtype=float))

    sub_dt = env.dt / env.substeps
    steps = int(seconds / sub_dt)
    for _ in range(steps):
        car.update(sub_dt)

    final_vel = car.body.vel.copy()
    delta_pos = car.body.pos - start_pos
    return final_vel, delta_pos, forward


def run_test(car_data, visualize: int = VISUALIZE):
    """Return measured 0→60 and 60→0 times for ``car_data``."""

    idx = CARS.index(car_data)
    cfg = {
        "flat": True,
        "car_index": idx,
        "sun_time_hours": TEST_SUN_TIME_HOURS,
        "dt": 0.01,
    }
    if visualize:
        cfg["realtime"] = False
    mode = "eval" if visualize else "train"
    env = Environment(cfg, mode=mode)
    env.reset()
    configure_flat_drive_line(env)

    if visualize:
        return run_test_visual(
            env,
            car_data["tests"]["0_60_mph_accel_s"],
            car_data["tests"]["60_0_mph_brake_s"],
        )

    car = env.car
    car.accel = 0
    car.brake = 1
    for _ in range(200):  # settle suspension
        car.update(env.dt / env.substeps)

    accel_time = simulate(env, accel=True)

    car.accel = 0
    for _ in range(5):  # short coast before braking
        car.update(env.dt / env.substeps)

    brake_time = simulate(env, accel=False)
    return accel_time, brake_time


@pytest.mark.slow
class TestWindEffects:
    def test_affects_longitudinal_speed(self):
        env = Environment({"flat": True, "sun_time_hours": TEST_SUN_TIME_HOURS}, mode="train")

        base_vel, _delta, base_forward = coast_with_wind(
            env, [0.0, 0.0, 0.0], seconds=3.0
        )
        head_vel, _delta, head_forward = coast_with_wind(
            env, [0.0, 0.0, -12.0], seconds=3.0
        )
        tail_vel, _delta, tail_forward = coast_with_wind(
            env, [0.0, 0.0, 12.0], seconds=3.0
        )

        base_speed = float(np.dot(base_vel, base_forward))
        head_speed = float(np.dot(head_vel, head_forward))
        tail_speed = float(np.dot(tail_vel, tail_forward))

        assert head_speed < base_speed - 0.1
        assert tail_speed > base_speed + 0.05

    def test_crosswind_deflects_vehicle(self):
        env = Environment({"flat": True, "sun_time_hours": TEST_SUN_TIME_HOURS}, mode="train")

        pos_west = coast_with_wind(env, [20.0, 0.0, 0.0], seconds=5.0)[1]
        pos_east = coast_with_wind(env, [-20.0, 0.0, 0.0], seconds=5.0)[1]

        assert pos_west[0] < -0.1
        assert pos_east[0] > 0.1


def run_test_visual(env: Environment, accel_expected, brake_expected):
    """Interactive visualisation for manual inspection of test runs."""

    import pygame

    from src.sim.car import collect_car_vertices
    from src.sim.render import RenderContext
    from src.sim.terrain import build_terrain_triangles
    from src.sim.utils import compute_mvp
    from src.sim.roads.build import build_road_vertices

    pygame.init()
    width, height = 800, 600
    pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
    clock = pygame.time.Clock()
    frame_rate = max(1, int(round(1.0 / env.dt)))
    render_ctx = RenderContext(width, height)
    render_ctx.set_sun_time_hours(float(env.cfg.get("sun_time_hours", TEST_SUN_TIME_HOURS)))
    render_ctx.regenerate_sky_for_sun()
    render_ctx.set_mode(1)
    render_ctx.setup_weather("dry", env.terrain.terrain_type, "asphalt")
    t_basic, _ = build_terrain_triangles(env.terrain)
    t_vbo = render_ctx.ctx.buffer(t_basic.tobytes())
    t_vao = render_ctx.ctx.vertex_array(render_ctx.prog, t_vbo, "in_vert", "in_color")
    wheel_spin = [0.0] * 4
    font = pygame.font.SysFont(None, 24)
    hud_surf = pygame.Surface((width, height), pygame.SRCALPHA)
    accel_elapsed = 0.0
    brake_elapsed = 0.0
    diff_surf_accel = None
    diff_surf_brake = None
    driveline_vao = None
    driveline_vbo = None
    if getattr(env, "rp", None) and getattr(env, "plan", None):
        try:
            road_layers = build_road_vertices(env.terrain, env.rp, **env.plan)
            driveline = road_layers.get("driveline")
            if driveline is not None and driveline.size:
                driveline_vbo = render_ctx.ctx.buffer(driveline.tobytes())
                driveline_vao = render_ctx.ctx.vertex_array(
                    render_ctx.prog, driveline_vbo, "in_vert", "in_color"
                )
        except TypeError:
            driveline_vao = None

    def draw(dt):
        """Render terrain, car and text overlays for the current frame."""

        car = env.car
        car_dir = car.body.rot.rotate(np.array([0, 0, 1]))
        car_up = car.body.rot.rotate(np.array([0, 1, 0]))
        cam_pos = car.body.pos - car_dir * 10 + np.array([0, 3, 0])
        cam_fwd = car.body.pos - cam_pos
        cam_fwd /= np.linalg.norm(cam_fwd) + 1e-8
        world_up = np.array([0, 1, 0])
        cam_right = np.cross(world_up, cam_fwd)
        cam_right /= np.linalg.norm(cam_right) + 1e-8
        cam_up = np.cross(cam_fwd, cam_right)
        cam_up /= np.linalg.norm(cam_up) + 1e-8
        mvp = compute_mvp(width, height, cam_pos, cam_right, cam_fwd, cam_up)
        render_ctx.set_camera(cam_pos)
        render_ctx.clear()
        render_ctx.render_terrain(t_vao, mvp, render_ctx.road_noise)
        if driveline_vao is not None:
            render_ctx.render_terrain(driveline_vao, mvp, 0.0)
        verts = collect_car_vertices(car, car_up, car_dir, dt, wheel_spin)
        render_ctx.render_car(verts, mvp)
        hud_surf.fill((0, 0, 0, 0))
        speed_mph = np.linalg.norm(car.body.vel) * 2.23694
        text_speed = font.render(
            f"Speed: {speed_mph:.1f} mph", True, (255, 255, 255, 255)
        )
        accel_label = f"Accel: {accel_elapsed:.2f}s"
        brake_label = f"Brake: {brake_elapsed:.2f}s"
        surf_accel = font.render(accel_label, True, (255, 255, 255, 255))
        surf_brake = font.render(brake_label, True, (255, 255, 255, 255))
        x_accel = 10
        x_brake = x_accel + surf_accel.get_width() + 20
        hud_surf.blit(text_speed, (10, 10))
        hud_surf.blit(surf_accel, (x_accel, 40))
        hud_surf.blit(surf_brake, (x_brake, 40))
        if diff_surf_accel is not None:
            x_accel_diff = x_accel + (
                surf_accel.get_width() - diff_surf_accel.get_width()
            ) / 2
            hud_surf.blit(diff_surf_accel, (x_accel_diff, 60))
        if diff_surf_brake is not None:
            x_brake_diff = x_brake + (
                surf_brake.get_width() - diff_surf_brake.get_width()
            ) / 2
            hud_surf.blit(diff_surf_brake, (x_brake_diff, 60))
        render_ctx.render_hud(hud_surf)
        pygame.display.set_caption(
            f"{speed_mph:.1f} mph | ACCEL: {accel_elapsed:.2f}s BRAKE: {brake_elapsed:.2f}s"
        )
        pygame.display.flip()

    time_elapsed = 0.0
    accel_cmd = {"steer": 0.0, "throttle": 1.0, "brake": 0.0}
    prev_speed = np.linalg.norm(env.car.body.vel)
    while np.linalg.norm(env.car.body.vel) < TARGET_SPEED_MPS and time_elapsed < 60:
        clock.tick(frame_rate)
        frame_events = []
        for event in pygame.event.get():
            frame_events.append(event)
            if event.type == pygame.QUIT:
                pygame.quit()
                return 0.0, 0.0
        _obs, _reward, _terminated, _truncated, info = env.step(
            accel_cmd, events=frame_events
        )
        sim_dt = info.get("step_cost", env.dt)
        curr_speed = np.linalg.norm(env.car.body.vel)
        time_elapsed += sim_dt
        if prev_speed < TARGET_SPEED_MPS <= curr_speed:
            span = (curr_speed - prev_speed) + 1e-8
            ratio = (TARGET_SPEED_MPS - prev_speed) / span
            time_elapsed -= sim_dt * (1 - ratio)
            accel_elapsed = time_elapsed
            draw(sim_dt)
            break
        draw(sim_dt)
        accel_elapsed = time_elapsed
        prev_speed = curr_speed
    accel_time = time_elapsed

    diff_a = accel_time - accel_expected
    color_a = (0, 200, 0) if abs(diff_a) <= SUCCESS_DIFF else (200, 0, 0)
    diff_surf_accel = font.render(f"{diff_a:+.2f}s", True, color_a)

    for _ in range(5):
        env.step({"steer": 0.0, "throttle": 0.0, "brake": 0.0})
        draw(env.dt)

    time_elapsed = 0.0
    brake_cmd = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
    fwd = env.car.body.rot.rotate(np.array([0, 0, 1]))
    prev_fwd = np.dot(env.car.body.vel, fwd)
    while prev_fwd > 0 and time_elapsed < 60:
        clock.tick(frame_rate)
        frame_events = []
        for event in pygame.event.get():
            frame_events.append(event)
            if event.type == pygame.QUIT:
                pygame.quit()
                return accel_time, time_elapsed
        _obs, _reward, _terminated, _truncated, info = env.step(
            brake_cmd, events=frame_events
        )
        sim_dt = info.get("step_cost", env.dt)
        curr_fwd = np.dot(env.car.body.vel, fwd)
        draw(sim_dt)
        time_elapsed += sim_dt
        brake_elapsed = time_elapsed
        if prev_fwd > 0 and curr_fwd <= 0:
            span = abs(curr_fwd - prev_fwd) + 1e-8
            ratio = abs(prev_fwd) / span
            time_elapsed -= sim_dt * (1 - ratio)
            brake_elapsed = time_elapsed
            draw(0)
            break
        prev_fwd = curr_fwd
    brake_time = time_elapsed
    diff_b = brake_time - brake_expected
    color_b = (0, 200, 0) if abs(diff_b) <= SUCCESS_DIFF else (200, 0, 0)
    diff_surf_brake = font.render(f"{diff_b:+.2f}s", True, color_b)

    end = pygame.time.get_ticks() + 1500
    while pygame.time.get_ticks() < end:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return accel_time, brake_time
        draw(0)
        clock.tick(frame_rate)
    pygame.quit()
    return accel_time, brake_time


with open(os.path.join(os.path.dirname(__file__), "../../data/cars.json")) as f:
    CARS = json.load(f)


def _coastdown(car_data, lockup_speed, trans_type="auto"):
    idx = CARS.index(car_data)
    env = Environment(
        {"flat": True, "car_index": idx, "sun_time_hours": TEST_SUN_TIME_HOURS}
    )
    env.reset()
    configure_flat_drive_line(env)
    car = env.car
    car.trans_type = trans_type
    car.lockup_speed = lockup_speed
    target = 30 * 0.44704
    while np.linalg.norm(car.body.vel) < target:
        car.accel = 1
        for _ in range(env.substeps):
            car.update(env.dt / env.substeps)
    car.accel = 0
    car.brake = 0
    end_speed = 20 * 0.44704
    t = 0.0
    while np.linalg.norm(car.body.vel) > end_speed and t < 60:
        for _ in range(env.substeps):
            car.update(env.dt / env.substeps)
        t += env.dt
    return t


def _downhill_accel(car_data, grade=0.03, duration=10.0):
    idx = CARS.index(car_data)
    env = Environment(
        {"flat": True, "car_index": idx, "sun_time_hours": TEST_SUN_TIME_HOURS}
    )
    env.reset()
    configure_flat_drive_line(env)
    car = env.car
    car.trans_type = "manual"
    target = 30 * 0.44704
    while np.linalg.norm(car.body.vel) < target:
        car.accel = 1
        for _ in range(env.substeps):
            car.update(env.dt / env.substeps)
    car.accel = 0
    car.brake = 0
    v0 = np.linalg.norm(car.body.vel)
    t = 0.0
    while t < duration:
        for _ in range(env.substeps):
            fwd = car.body.rot.rotate(np.array([0, 0, 1]))
            car.body.apply_force(fwd * car.body.mass * 9.81 * grade, car.body.pos)
            car.update(env.dt / env.substeps)
        t += env.dt
    v1 = np.linalg.norm(car.body.vel)
    return (v1 - v0) / duration


def test_coastdown_locked():
    t = _coastdown(CARS[1], lockup_speed=5.0, trans_type="auto")
    assert 10 <= t <= 16


@pytest.mark.slow
def test_coastdown_unlocked():
    t = _coastdown(CARS[1], lockup_speed=100.0, trans_type="auto")
    assert 12 <= t <= 22


def test_downhill_neutral():
    a = _downhill_accel(CARS[1], grade=0.05)
    assert 0.15 <= a <= 0.25


def _make_class(car_data, name):
    """Create a ``pytest`` class for ``car_data``."""

    class CarTest:
        @classmethod
        def setup_class(cls):
            cls.accel_expected = car_data["tests"]["0_60_mph_accel_s"]
            cls.brake_expected = car_data["tests"]["60_0_mph_brake_s"]
            cls.accel_time, cls.brake_time = run_test(car_data, visualize=VISUALIZE)

        def test_accel(self):
            assert abs(self.accel_time - self.accel_expected) <= SUCCESS_DIFF

        def test_brake(self):
            assert abs(self.brake_time - self.brake_expected) <= SUCCESS_DIFF

    CarTest.__name__ = f"Test_{name}"
    return CarTest


# Dynamically generate a test class for each car configuration
for car in CARS:
    name = f"{car['make']}_{car['model']}".replace(" ", "_").replace("-", "_")
    globals()[f"Test_{name}"] = _make_class(car, name)
