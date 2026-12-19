"""Jump to an object, repeat it and reproduce the approach from a recorded drive."""
from types import SimpleNamespace

import numpy as np
import pygame
import pytest

from src.sim.approach import Approach, Target, targets


def test_one_target_per_junction_even_with_repeated_straight_station():
    route = SimpleNamespace(stops=[dict(s=30., kind="signal", ref=("junction", 0, 1, 1)),
                                   dict(s=119., kind="stop_sign", ref=("junction", 2, 1, 1)),
                                   dict(s=140., kind="end")],
                            maneuvers=[dict(s=30., junction=i, kind="straight") for i in range(3)],
                            points=np.array([[0, 0], [0, 70], [0, 140]]), s=[0, 70, 140])
    net = SimpleNamespace(junctions={1: SimpleNamespace(major=1, major_s=71.)},
                          edges={1: SimpleNamespace(point_at=lambda s: np.array([0., s]))})
    objects = targets(SimpleNamespace(route=route, network=net))
    assert [t.station for t in objects] == [30., 70., 119.]
    assert [t.kind for t in objects] == ["signal", "junction", "stop_sign"]
    assert Approach(objects[0]).station == 0.


def test_choose_approach_and_cancel(monkeypatch):
    from src.game import choose_approach

    route = SimpleNamespace(stops=[dict(s=65., kind="stop_sign"), dict(s=250., kind="signal")], maneuvers=[])
    env = SimpleNamespace(world=SimpleNamespace(route=route), scenario=None,
                          _planner=SimpleNamespace(_last_projection=(0,)), show_paused=lambda **kw: None)
    def keys(*codes):
        return [pygame.event.Event(pygame.KEYDOWN, key=code) for code in codes]
    events = iter([keys(pygame.K_RIGHT, pygame.K_UP, pygame.K_w, pygame.K_d),
                   keys(pygame.K_RETURN), keys(pygame.K_ESCAPE)])
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    selection, quit_now = choose_approach(env)
    assert not quit_now and selection == Approach(Target("signal", 250., ""), 45, 1, 1)
    assert choose_approach(env, selection) == (None, False)


@pytest.mark.slow
def test_repeat_resets_driver_and_replay(tmp_path, monkeypatch):
    from src.controllers.pid import PIDDriveController
    from src.sim import debug_session as ds
    from src.sim.control_api import DriverCommand
    from src.sim.environment import Environment
    from tools.replay import Replayer

    pygame.init()
    monkeypatch.setattr(ds, "SESSIONS", tmp_path / "sessions")
    cfg = dict(seed=62001, world="town", stay_in_lane=True, traffic=None, animals="none", debris="none",
               parked="none", weather="dry", precipitation="none", sun_time_hours=12., realtime=False)
    env = Environment(cfg, mode="eval")
    env.reset(seed=cfg["seed"])
    driver = PIDDriveController()
    env.attach_controller(driver)
    driver.enable()
    pick = Approach([t for t in targets(env.world) if t.kind == "signal"][-1], 35, 7, 12)
    session = ds.Session()
    runs = []
    for _ in range(2):
        pick.start(env)
        assert env._planner._last_projection[0] == pytest.approx(pick.station, abs=.01)
        assert env._telemetry.state.v_ego == pytest.approx(7)
        assert env.time == 12 and not env.violations and env.step_count == 0 and driver.enabled
        drive = session.new_drive(env, cfg["seed"], autosteer=True)
        drive.info.update(start="restart", approach=dict(station=pick.station, speed=7, phase=12))
        trace = []
        for i in range(60):
            cmd = DriverCommand()
            _, _, _, _, info = env.step(cmd, [], steps=1)
            drive.frame(env, info, cmd, [], [])
            trace.append(env.car.body.pos.copy())
        drive.end(env, "jump")
        runs.append(trace)
    np.testing.assert_array_equal(*runs)
    rp = Replayer(drive.dir)
    rp.start()
    while rp.frame < rp.frames:
        rp.step()
    assert rp.diverged_at is None, rp.matched()
    np.testing.assert_allclose(rp.env.car.body.pos, runs[-1][-1], atol=1e-9)
