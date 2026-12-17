"""The same seed is the same drive: every time, window or no window, however many at once."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.sim import fast


def test_the_quick_calls_give_numpys_own_answers():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 3.0, 500)
    lo, hi = np.minimum(x[::-1], 0.5), np.maximum(x[::-1], 0.5)
    assert np.array_equal(fast.clip(x, lo, hi), np.clip(x, lo, hi))
    assert np.array_equal(fast.clip(x, -1.0, 1.0), np.clip(x, -1.0, 1.0))
    kinds = rng.integers(0, 6, 500)
    assert np.array_equal(fast.isin(kinds, (1, 4)), np.isin(kinds, (1, 4)))
    at, values = np.cumsum(rng.random(40)), rng.normal(size=40)
    for s in rng.uniform(-2.0, 25.0, 200):
        assert fast.interp(s, at, values) == np.interp(s, at, values)
    for a, b in rng.normal(size=(200, 2, 3)):
        assert np.array_equal(fast.cross(a, b), np.cross(a, b))


def _moves(env) -> bytes:
    body = env.car.body
    return b"".join(np.asarray(v, dtype=float).tobytes() for v in (body.pos, body.vel, body.rot.arr, body.angvel))


def _drive(window: bool, seconds: float = 4.0):
    """A rainy drive with the game's settings: the car at every step, and the cameras' pictures."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from src.controllers.pid import PIDDriveController
    from src.game import DEFAULT_GAME_ENV_CFG
    from src.sim.device import Device
    from src.sim.environment import Environment

    try:
        pygame.init()
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment({**DEFAULT_GAME_ENV_CFG, "seed": 5, "world": "country", "realtime": False, "weather": "wet",
                           "precipitation": "rain", "precipitation_strength": 1.0}, mode="eval")
        env.reset(seed=5)
        env.init_renderer()
    except Exception as error:
        pytest.skip(f"no OpenGL here: {error}")
    env.skip_render = not window
    driver = PIDDriveController()
    driver.attach(env)
    env.attach_controller(driver)
    driver.enable()
    device, moves, pictures = Device(env), [], []
    for i in range(int(seconds * 60)):
        env.step(None, [])
        moves.append(_moves(env))
        if i % 12 == 11:
            frame = device.read(image_scale=0.25)
            pictures.append(np.stack([frame.road_image, frame.wide_image]))
    return env, device, moves, np.stack(pictures)


def test_a_drive_and_its_pictures_do_not_depend_on_the_window():
    _, _, moves, pictures = _drive(window=False)
    _, _, moves_again, pictures_again = _drive(window=True)
    assert moves == moves_again
    assert np.array_equal(pictures, pictures_again)


def test_rain_falls_in_the_cameras_pictures_with_no_window():
    env, device, _, _ = _drive(window=False, seconds=1.0)
    scene = env.render_ctx
    before = scene._weathers["car"]["state"]["rain_positions"].copy()
    one = device.read(image_scale=0.25).road_image
    assert np.array_equal(one, device.read(image_scale=0.25).road_image)      # one moment, one picture
    for _ in range(3):
        env.step(None, [])
    device.read(image_scale=0.25)
    after = scene._weathers["car"]["state"]["rain_positions"]
    n = scene.rain_count
    assert n > 100
    assert np.mean(after[:n, 1] < before[:n, 1]) > 0.5


def test_many_drives_at_once_are_the_drives_one_at_a_time(tmp_path):
    from tools.record_many import record_many, seeds_of

    assert seeds_of("0-3,8") == [0, 1, 2, 3, 8]
    options = ["--world", "country", "--seconds", "2", "--scale", "0.1"]
    alone = record_many([1, 2], tmp_path / "alone", 1, options)
    if any("error" in meta for meta in alone.values()):
        pytest.skip("no OpenGL here: " + str(alone))
    together = record_many([2, 1], tmp_path / "together", 2, options)
    assert {s: m["fingerprint"] for s, m in alone.items()} == {s: m["fingerprint"] for s, m in together.items()}
    assert alone[1]["fingerprint"] != alone[2]["fingerprint"]
    assert all(m["same"] for m in record_many([1], tmp_path / "alone", 1, options, check=True).values())
