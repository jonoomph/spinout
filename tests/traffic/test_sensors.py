"""Radar and lidar see traffic, and the radar knows how fast it is moving."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from src.sim.environment import Environment
from src.sim.physics import Quaternion
from src.sim.ranging import CYCLIST, PERSON, VEHICLE, Lidar, Radar


@pytest.fixture(scope="module")
def env():
    if os.environ.get("VISUALIZE", "0") in ("", "0"):
        os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    try:
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment({"seed": 6, "world": "crossroad", "weather": "dry", "dt": 1.0 / 60.0, "physics_hz": 300,
                           "realtime": False, "sun_time_hours": 12.0, "collisions": False,
                           "traffic": {"vehicles": 14, "walkers": 0, "mix": "calm"}}, mode="eval")
        env.reset(seed=6)
        env.init_renderer()
    except Exception as error:  # no display or no OpenGL here
        pytest.skip(f"no renderer: {error}")
    for _ in range(120):
        env.step(None, [])
    yield env
    pygame.display.quit()


def _behind(env, i: int, back: float) -> float:
    """Put the car ``back`` metres behind vehicle ``i`` on its own line, facing the same way."""
    traffic = env.traffic
    x, z, y, yaw = (float(v[0]) for v in traffic.paths.sample(traffic.route[[i]], traffic.s[[i]] - back))
    env.car.body.pos = np.array([x, y + env.car.cg_height_m, z])
    env.car.body.vel = np.zeros(3)
    rot = Quaternion()
    rot.from_axis_angle(np.array([0.0, 1.0, 0.0]), yaw)
    env.car.body.rot = rot
    return yaw


def _leader(traffic) -> int:
    """A car moving along a straight stretch with room behind it."""
    for i in np.where(traffic.active & (traffic.v > 6.0) & (traffic.s > 60.0))[0]:
        if traffic.models[traffic.model[i]].kind in ("bicycle", "motorcycle"):
            continue
        k, _ = traffic.paths.index(traffic.route[[i]], traffic.s[[i]])
        if traffic.paths.bend[k[0] - 30:k[0] + 5].max() < 0.004:
            return int(i)
    pytest.skip("no vehicle on a straight in this traffic")


def test_radar_tracks_a_vehicle_ahead_and_its_speed(env):
    traffic = env.traffic
    i = _leader(traffic)
    yaw = _behind(env, i, 22.0 + traffic.half_len[i])
    env.step(None, [])
    radar = Radar(env)
    scan = radar.read()
    # A gentle bend puts it a little to one side of straight ahead.
    dx, dz = traffic.x[i] - env.car.body.pos[0], traffic.z[i] - env.car.body.pos[2]
    aside = abs(dx * np.cos(yaw) - dz * np.sin(yaw))
    ahead = [t for t in scan.tracks if t.valid and t.kind == VEHICLE and abs(abs(t.lat_dist) - aside) < 1.0]
    assert ahead, [(t.long_dist, t.lat_dist, t.kind) for t in scan.tracks if t.valid]
    track = min(ahead, key=lambda t: t.long_dist)
    # The radar sits on the hood, so it is nearer than the cars' middles are apart.
    assert 14.0 < track.long_dist < 22.5
    own = float(np.linalg.norm(env.car.body.vel))
    assert track.rel_speed == pytest.approx(traffic.v[i] - own, abs=1.0)      # drawing away at its own speed
    # Anything standing still closes at the car's own speed, as before.
    still = [t for t in scan.tracks if t.valid and t.kind < VEHICLE]
    assert all(abs(t.rel_speed + own) < 0.5 for t in still)


def test_lidar_returns_come_off_traffic(env):
    traffic = env.traffic
    i = _leader(traffic)
    _behind(env, i, 10.0 + traffic.half_len[i])
    env.step(None, [])
    scan = Lidar(env).read()
    seen = scan.kinds[np.isfinite(scan.ranges)]
    assert (seen == VEHICLE).sum() > 20
    # They are where the vehicle is: straight ahead, about ten metres off.
    forward = np.isfinite(scan.ranges) & (scan.kinds == VEHICLE) & (np.abs(((scan.azimuth_deg + 180.0) % 360.0) - 180.0) < 6.0)[None, :]
    assert forward.any()
    assert 6.0 < np.nanmin(np.where(forward, scan.ranges, np.nan)) < 12.5


def test_kinds_are_named():
    from src.sim.ranging import KIND_NAMES

    assert KIND_NAMES[VEHICLE] == "vehicle" and KIND_NAMES[PERSON] == "person" and KIND_NAMES[CYCLIST] == "cyclist"


def test_moving_returns_are_kept_apart_from_still_ones():
    points = np.array([[20.0, 0.0, 0.0, 4], [20.6, 0.3, 0.0, 3], [21.0, 0.2, 0.0, 4]])
    objects = Radar.cluster(points, (4.0, 1.5), np.array([12.0, 0.0, 12.0]))
    assert objects.shape == (2, 4)
    assert np.allclose(objects[:, 3], [12.0, 0.0])
    assert Radar.cluster(points, (4.0, 1.5)).shape == (1, 3)                  # without speeds, as before
