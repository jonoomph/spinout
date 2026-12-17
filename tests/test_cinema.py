"""The cameras that film the car, and the water on the road they see."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.sim.cinema import SHOTS, boxes_between, ease, look


def _env(**cfg):
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from src.controllers.pid import PIDDriveController
    from src.game import DEFAULT_GAME_ENV_CFG
    from src.sim.environment import Environment

    try:
        pygame.init()
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment({**DEFAULT_GAME_ENV_CFG, "seed": 7, "world": "country", "realtime": False, **cfg}, mode="eval")
        env.reset(seed=env.cfg["seed"])
        env.init_renderer()
    except Exception as error:
        pytest.skip(f"no OpenGL here: {error}")
    driver = PIDDriveController()
    driver.attach(env)
    env.attach_controller(driver)
    driver.enable()
    return env


def test_a_box_between_is_seen():
    box = np.array([[0.0, 10.0, 0.0, 2.0, 1.0, 0.0, 5.0]])
    a, b = np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 20.0])
    assert boxes_between(a, b, box)
    assert not boxes_between(a, np.array([0.0, 1.0, 7.0]), box)           # short of it
    assert not boxes_between(a + [0, 8, 0], b + [0, 8, 0], box)           # over it
    assert not boxes_between(a + [3, 0, 0], b + [3, 0, 0], box)           # past it
    assert not boxes_between(a, b, np.zeros((0, 7)))


def test_easing_does_not_depend_on_the_frame_rate():
    once, often = ease(0.0, 1.0, 0.5, 0.7), 0.0
    for _ in range(50):
        often = ease(often, 1.0, 0.01, 0.7)
    assert once == pytest.approx(often)


def test_c_goes_round_every_camera_and_f_is_apart():
    from src.sim.environment import CAMERA_NAMES

    env = _env()
    seen = []
    for _ in range(8):
        seen.append(CAMERA_NAMES[env.camera_mode])
        env._cycle_camera_mode()
    assert seen == ["Follow far", "Follow near", "Windscreen", "Roadside", "Drone", "Wheel", "Top down", "Follow far"]
    env._set_camera_mode(5)
    env._toggle_free_camera()
    assert env.camera_mode == 3
    env._toggle_free_camera()
    assert env.camera_mode == 5


@pytest.mark.parametrize("shot", SHOTS)
def test_each_keeps_the_car_in_the_picture_and_out_of_its_way(shot):
    from src.sim.cinema import Shots

    paths = []
    for film in (False, True):
        env = _env()
        env.skip_render = True
        shots, cuts, path = Shots(env), 0, []
        for _ in range(900):
            env.step(None, [])
            path.append(env.car.body.pos.tobytes())
            if not film:
                continue
            view = shots.view(shot, env.dt)
            cuts += view.cut
            axes = np.stack([view.right, view.up, view.forward])
            assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-6)
            assert view.position[1] > env.terrain.get_height(view.position[0], view.position[2], include_features=False)
            x, y, z = axes @ (env.car.body.pos - view.position)
            tall = np.tan(np.radians(view.fov_deg) / 2.0)
            if shot != "wheel":                     # (it looks past the car, at the wheel)
                assert z > 0.0 and abs(y / z) < tall and abs(x / z) < tall * 1.6
        paths.append(path)
        if film:
            assert cuts >= (2 if shot == "roadside" else 1)
            assert shot == "roadside" or cuts == 1
    assert paths[0] == paths[1]


def test_flat_ground_is_lit_as_flat_on_any_card():
    # What a mesh leaves out is read from the card's own slot of that number, and the first
    # few are not always empty: on NVIDIA slot 2 is (0, 0, 1), and the ground stood on end.
    env = _env()
    assert env.render_ctx.prog["in_normal"].location > 8


def test_water_on_the_road_mirrors_the_sky_and_a_dry_road_does_not():
    from src.sim.device import Device

    # (On snow the water is in the tracks only: see the snow tests.)
    env = _env(weather="wet", precipitation="rain", precipitation_strength=0.8, traffic=0.0, terrain="grass")
    env.skip_render = True
    scene = env.render_ctx
    scene.set_sun_time_hours(12.0, snap_to_hour=False, keep_atmos=True)
    scene.regenerate_sky_for_sun()
    for _ in range(240):
        env.step(None, [])
    device = Device(env)
    camera = device.config.wide_camera.scaled(0.25)
    wet = device.image(camera).astype(float)
    assert np.array_equal(wet, device.image(camera))
    scene.wet_road.draw = lambda *a, **k: None
    bare = device.image(camera).astype(float)
    h, w = wet.shape[:2]
    further = (slice(int(0.56 * h), int(0.66 * h)), slice(int(0.42 * w), int(0.58 * w)))     # road, seen along it
    assert wet[further].mean() > bare[further].mean() + 5.0
    assert np.array_equal(wet[: h // 4], bare[: h // 4])                                     # the sky is as it was
    scene.wetness = scene.rain_intensity = 0.0
    del scene.wet_road
    device.image(camera)
    assert "wet_road" not in scene.__dict__


@pytest.mark.parametrize("seed, world", [(9000, "crossroad"), (4, "town")])
def test_the_drone_never_flies_into_a_building(seed, world):
    from src.sim.cinema import Shots

    env = _env(seed=seed, world=world, traffic=0.0)
    env.skip_render = True
    shots, box = Shots(env), env.obstacles.box
    assert len(box)
    for _ in range(2400):
        env.step(None, [])
        eye = shots.view("drone", env.dt).position
        assert not boxes_between(eye, eye + [0.0, 0.01, 0.0], box)


def test_flying_the_free_camera_with_w_does_not_turn_on_the_wind_arrows():
    import pygame

    env = _env()
    down = lambda key: pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode="", scancode=0)  # noqa: E731
    env._toggle_free_camera()
    assert env.flying
    env.step(None, [down(pygame.K_w)])
    assert not env.wind_vectors_enabled
    env._toggle_free_camera()
    assert not env.flying
    env.step(None, [down(pygame.K_w)])
    assert env.wind_vectors_enabled
