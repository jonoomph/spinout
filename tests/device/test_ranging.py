"""Radar and lidar: distances to the world from the car."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from src.controllers.pid import PIDDriveController
from src.sim.device import Device
from src.sim.environment import Environment
from src.sim.ranging import GROUND, Lidar, LidarConfig, Radar, RadarConfig, RangeRenderer


def _renderer(cfg: dict, seed: int = 4):
    if os.environ.get("VISUALIZE", "0") in ("", "0"):
        os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    try:
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment({"seed": seed, "weather": "dry", "dt": 0.01, "substeps": 3, "realtime": False,
                           "sun_time_hours": 12.0, **cfg},
                          mode="eval")
        env.reset(seed=seed)
        env.init_renderer()
    except Exception as error:  # no display or no OpenGL here
        pytest.skip(f"no renderer: {error}")
    return env


@pytest.fixture(scope="module")
def flat_env():
    """A car at rest on a flat plain."""
    import pygame

    env = _renderer({"flat": True})
    for _ in range(200):
        env.step(None, [])
    yield env
    pygame.display.quit()


@pytest.fixture(scope="module")
def town_env():
    """A car driving itself through a town."""
    import pygame

    env = _renderer({"world": "test_city"})
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    for _ in range(600):
        env.step(None, [])
    yield env
    pygame.display.quit()


# -- pure parts ----------------------------------------------------------------


def test_returns_close_together_are_one_object():
    points = np.array([
        [20.0, 0.0, 0.0, 3], [20.5, 0.4, 0.0, 3], [21.0, -0.3, 0.0, 3],      # one object
        [20.2, 5.0, 0.0, 2],                                                  # beside it
        [40.0, 0.1, 0.0, 1], [43.0, 0.1, 0.0, 1],                             # behind it
    ])
    objects = Radar.cluster(points, (4.0, 1.5))
    assert len(objects) == 3
    assert np.allclose(objects[:, 0], [20.0, 20.2, 40.0])       # each at its nearest return
    assert np.allclose(objects[:, 2], [3, 2, 1])
    assert Radar.cluster(np.zeros((0, 4)), (4.0, 1.5)).shape == (0, 3)


def test_lidar_scan_points_are_forward_right_down():
    from src.sim.ranging import LidarScan

    ranges = np.full((2, 4), np.nan, dtype="f4")
    ranges[0, 0], ranges[0, 1], ranges[1, 2] = 10.0, 5.0, 2.0
    scan = LidarScan(0.0, ranges, np.zeros((2, 4), np.uint8), np.array([0.0, 90.0, 180.0, 270.0]), np.array([0.0, -30.0]))
    points = scan.points()
    assert np.allclose(points[0], [10.0, 0.0, 0.0], atol=1e-5)          # ahead
    assert np.allclose(points[1], [0.0, 5.0, 0.0], atol=1e-5)           # to the right
    assert np.allclose(points[2], [-2.0 * math.cos(math.radians(30)), 0.0, 1.0], atol=1e-5)    # behind and below


def test_sensors_need_the_renderer():
    env = Environment({"seed": 4, "flat": True, "dt": 0.01, "substeps": 3}, mode="train")
    env.reset(seed=4)
    with pytest.raises(RuntimeError, match="init_renderer"):
        Lidar(env).read()


# -- against a flat plain --------------------------------------------------------


def test_lidar_measures_flat_ground_exactly(flat_env):
    lidar = Lidar(flat_env)
    scan = lidar.read()
    assert scan.ranges.shape == (16, 360) and scan.kinds.shape == (16, 360)
    position, _, _, up = lidar.pose()
    height = position[1] - flat_env.terrain.get_height(position[0], position[2])
    assert up[1] > 0.999
    for channel, elevation in enumerate(scan.elevation_deg):
        if elevation < -2.5:
            # Each downward beam draws a ring on the ground.
            assert np.allclose(scan.ranges[channel], height / math.sin(math.radians(-elevation)), rtol=0.01)
        elif elevation > 0.0:
            assert np.isnan(scan.ranges[channel]).all()          # nothing but sky
    points = scan.points()
    assert np.allclose(points[:, 2], height, atol=0.05)          # all of it on the ground, below
    assert (scan.kinds[np.isfinite(scan.ranges)] == GROUND).all()
    assert "lidar" in flat_env.fitted_sensors


def test_lidar_can_be_made_finer_or_noisy(flat_env):
    fine = Lidar(flat_env, LidarConfig(channels=32, azimuths=720, elevation_deg=(-25.0, 5.0), max_range=40.0)).read()
    assert fine.ranges.shape == (32, 720)
    assert np.nanmax(fine.ranges) <= 40.0
    exact = Lidar(flat_env).read().ranges
    noisy = Lidar(flat_env, LidarConfig(range_noise=0.05), seed=1).read().ranges
    error = (noisy - exact)[np.isfinite(exact)]
    assert 0.03 < error.std() < 0.07 and abs(error.mean()) < 0.01


def test_radar_sees_nothing_on_an_empty_plain(flat_env):
    scan = Radar(flat_env).read()
    assert len(scan.points) == 0
    assert len(scan.tracks) == 16 and not any(track.valid for track in scan.tracks)
    assert scan.array().shape == (16, 6)


# -- in a town -------------------------------------------------------------------


def test_lidar_finds_the_town_around_the_car(town_env):
    scan = Lidar(town_env).read()
    hit = np.isfinite(scan.ranges)
    assert hit.mean() > 0.5
    kinds = set(np.unique(scan.kinds[hit]).tolist())
    assert GROUND in kinds and len(kinds) >= 3                  # the road, and things standing on it
    # Things that are not ground stand above the road.
    points, kind = scan.points(), scan.kinds[hit]
    lidar_height = Lidar(town_env).pose()[0][1] - town_env.car.body.pos[1] + town_env.car.cg_height_m
    assert np.median(points[kind != GROUND, 2]) < lidar_height - 0.3


def test_radar_reports_what_stands_ahead(town_env):
    env = town_env
    radar = Radar(env)
    scan = radar.read()
    tracks = [t for t in scan.tracks if t.valid]
    assert tracks and all(t.new for t in tracks)
    position, forward, right, up = radar.pose()
    speed = float(np.dot(env.car.body.vel, forward))
    assert speed > 2.0
    half_view = math.radians(radar.config.fov_deg / 2.0)
    for track in tracks:
        assert 0.0 < track.long_dist <= radar.config.max_range
        assert abs(math.atan2(track.lat_dist, track.long_dist)) <= half_view + 0.01
        assert track.rel_speed == pytest.approx(-speed)         # standing things close at the car's speed
        assert track.kind != GROUND
    # Each track is at a return, and no return is on the road itself.
    for track in tracks:
        gap = np.hypot(scan.points[:, 0] - track.long_dist, scan.points[:, 1] - track.lat_dist)
        assert gap.min() < 1e-6
    ground = np.array([env.terrain.get_height(*(position + p[0] * forward + p[1] * right)[[0, 2]])
                       for p in scan.points[::5]])
    heights = (position[1] - scan.points[::5, 2]) - ground
    assert np.median(heights) > 0.3


def test_radar_keeps_an_object_in_its_slot(town_env):
    env = town_env
    radar = Radar(env)
    first = {t.slot: t for t in radar.read().tracks if t.valid}
    for _ in range(5):                                   # one radar period
        env.step(None, [])
    second = {t.slot: t for t in radar.read().tracks if t.valid}
    kept = [slot for slot in first if slot in second and second[slot].uid == first[slot].uid]
    assert len(kept) >= len(first) // 2
    travelled = -first[kept[0]].rel_speed * 0.05
    for slot in kept:
        assert not second[slot].new
        # Each has come closer by about as far as the car has gone.
        assert second[slot].long_dist == pytest.approx(first[slot].long_dist - travelled, abs=radar.config.gate[0])


def test_device_reads_radar_and_lidar_with_the_rest(town_env):
    device = Device(town_env, radar=RadarConfig(tracks=8), lidar=True)
    frame = device.read(images=False)
    assert len(frame.radar.tracks) == 8 and frame.lidar.ranges.shape == (16, 360)
    arrays = frame.arrays()
    assert arrays["radar_tracks"].shape == (8, 6) and arrays["lidar_ranges"].shape == (16, 360)
    plain = Device(town_env).read(images=False)
    assert plain.radar is None and "lidar_ranges" not in plain.arrays()


def test_ranging_leaves_the_cameras_alone(town_env):
    device = Device(town_env)
    before = device.read(image_scale=0.25).road_image
    Lidar(town_env).read()
    Radar(town_env).read()
    after = device.read(image_scale=0.25).road_image
    assert np.array_equal(before, after)
    assert RangeRenderer.of(town_env).vertex_count > 100_000

