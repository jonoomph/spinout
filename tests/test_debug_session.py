"""A recorded drive replays exactly: as the game drives it (uneven frames, S, R, a mark), and again."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from src.controllers.pid import PIDDriveController  # noqa: E402
from src.sim import debug_session as ds  # noqa: E402
from src.sim.control_api import DriverCommand  # noqa: E402
from src.sim.environment import Environment  # noqa: E402
from tools.replay import Replayer, find_mark  # noqa: E402

CFG = {"render_fps": 60, "physics_hz": 300, "traffic": "random"}


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "SESSIONS", tmp_path / "sessions")
    pygame.init()
    return tmp_path / "sessions"


def _drive(env, drive, frames, rng, actions_at=None, controller=None):
    """As the game's loop: frames of uneven length (as a real clock gives), the driver's inputs, keys."""
    actions_at = actions_at or {}
    for i in range(frames):
        actions = []
        if i in actions_at:
            actions.append("s")
            controller.toggle()
        steps = int(rng.choice([1, 1, 1, 2, 3]))
        command = DriverCommand(steer=float(rng.uniform(-0.05, 0.05)) if i < 40 else 0.0,
                                throttle=0.4 if i < 40 else 0.0, brake=0.0)
        _, _, _, _, info = env.step(command, [], steps=steps)
        drive.frame(env, info, command, [], actions)


@pytest.mark.slow
def test_a_recorded_drive_replays_exactly(sessions):
    rng = np.random.default_rng(3)
    session = ds.Session()
    cfg = dict(CFG, seed=900062)
    env = Environment(dict(cfg), mode="eval")
    env.reset()
    controller = PIDDriveController()
    env.attach_controller(controller)
    drive = session.new_drive(env, 900062)
    drive.info["start"] = "first"
    _drive(env, drive, 400, rng, actions_at={60: True}, controller=controller)
    mark = drive.mark(env, "a test mark")
    pos_at_mark = np.asarray(env.car.body.pos, dtype=float).copy()
    _drive(env, drive, 60, rng)
    drive.end(env, "restart")

    # R with auto-steer on: the world rebuilt under the controller.
    env.cfg["seed"] = 4242
    env.reset(seed=4242)
    controller.attach(env)
    env.attach_controller(controller)
    controller.reset()
    drive2 = session.new_drive(env, 4242, autosteer=True)
    drive2.info["start"] = "restart"
    _drive(env, drive2, 300, rng)
    drive2.end(env, "quit")
    summary = session.summary()
    assert "seed 900062" in summary and '"a test mark"' in summary

    for d in (drive, drive2):
        rp = Replayer(d.dir)
        rp.start()
        while rp.frame < rp.frames:
            rp.step()
        assert rp.diverged_at is None, rp.matched()
        assert rp.worst <= 1e-9
        end_pos = json.loads((d.dir / "drive.json").read_text())["end_pos"]
        np.testing.assert_allclose(np.asarray(rp.env.car.body.pos, dtype=float), end_pos, atol=1e-3)

    # To the mark: the car stands where it stood.
    drive_dir, saved = find_mark(session.dir, mark["mark"])
    rp = Replayer(drive_dir)
    rp.start()
    while rp.frame < saved["frame"]:
        rp.step()
    np.testing.assert_allclose(np.asarray(rp.env.car.body.pos, dtype=float), pos_at_mark, atol=1e-12)
    assert saved["note"] == "a test mark" and saved["history"] and "planner" in saved


def test_old_sessions_are_pruned(sessions):
    made = []
    for i in range(3):
        path = sessions / f"2026-01-0{i + 1}_00-00-00"
        path.mkdir(parents=True)
        (path / "session.json").write_text("{}")
        made.append(path)
    gone = ds.prune(1)
    assert gone == made[:2] and ds.sessions() == made[2:]


def test_a_stop_is_traced_with_its_own_kind():
    """Arriving at a stop line is an event that says what kind of stop it was."""
    from types import SimpleNamespace

    trace = ds.DriveTrace()
    env = SimpleNamespace(time=1.0, distance_m=2.0, _planner=SimpleNamespace(_last_projection=(3.0, 0.0)))
    event = trace._emit(env, "stop", what="arrived", kind="stop_sign", signal="")
    assert event["type"] == "stop" and event["kind"] == "stop_sign"
