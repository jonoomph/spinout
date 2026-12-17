"""The truth, played fair: only what is in view, a reaction time late, kept in mind a moment."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import src.sim.truth as truth
from src.sim.truth import FairPlay, TruthView

PERSON, VEHICLE = 5, 4


class _Traffic:
    """Boxes on the ground, moved by hand.  The car sits at the origin heading +z."""

    def __init__(self):
        self.rows = {}

    def put(self, uid, x, z, kind=PERSON, vx=0.0, vz=0.0, yaw=0.0, half_len=0.3, half_wid=0.3):
        self.rows[uid] = (x, z, vx, vz, yaw, half_len, half_wid, kind)

    def drop(self, uid):
        self.rows.pop(uid, None)

    def boxes(self):
        uids = list(self.rows)
        a = np.array([self.rows[u] for u in uids], dtype=float).reshape(-1, 8)
        return {"x": a[:, 0], "z": a[:, 1], "y": np.zeros(len(a)), "yaw": a[:, 4], "half_len": a[:, 5],
                "half_wid": a[:, 6], "vx": a[:, 2], "vz": a[:, 3], "klass": a[:, 7].astype(int),
                "uid": np.array(uids, dtype=int)}


@pytest.fixture
def world(monkeypatch):
    # Camera and front of the car both at the origin, facing +z; right is -x (left is +x).
    pose = (np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    monkeypatch.setattr(truth, "mount_pose", lambda car, name: pose)
    return SimpleNamespace(car=object(), time=0.0, traffic=_Traffic())


def _look_until(view, env, until, dt=0.1):
    while env.time < until - 1e-9:
        env.time = round(env.time + dt, 6)
        known = view.look(env)
    return known


def test_something_in_view_is_known_a_reaction_time_late(world):
    view = TruthView(FairPlay(reaction_s=0.5))
    world.traffic.put(1, x=0.0, z=20.0)
    assert len(_look_until(view, world, 0.3)) == 0          # not yet: still reacting
    known = _look_until(view, world, 0.7)
    assert list(known.uid) == [1]
    assert known.centre_ahead[0] == pytest.approx(20.0)
    assert known.ahead[0] == pytest.approx(19.7)             # its nearest part
    assert known.kind[0] == PERSON


def test_a_change_of_motion_is_seen_late_too(world):
    view = TruthView(FairPlay(reaction_s=0.5))
    world.traffic.put(1, x=-3.0, z=20.0)                     # at the kerb, standing
    _look_until(view, world, 1.0)
    world.traffic.put(1, x=-3.0, z=20.0, vx=1.5)             # steps out
    for _ in range(3):
        world.time = round(world.time + 0.1, 6)
        x = world.traffic.rows[1][0] + 0.15
        world.traffic.put(1, x=x, z=20.0, vx=1.5)
        known = view.look(world)
    # 0.3 s on, the driver still sees them standing at the kerb.
    assert known.centre_left[0] == pytest.approx(-3.0)
    known = _look_until(view, world, 1.8)
    assert known.centre_left[0] > -2.0 and known.cross[0] == pytest.approx(1.5)


def test_out_of_the_cameras_view_is_unknown(world):
    view = TruthView()
    world.traffic.put(1, x=-30.0, z=5.0)                     # well off to the side
    world.traffic.put(2, x=0.0, z=-20.0)                     # behind
    assert len(_look_until(view, world, 1.0)) == 0


def test_hidden_behind_a_van_until_it_steps_out(world):
    view = TruthView(FairPlay(reaction_s=0.5))
    world.traffic.put(10, x=-3.0, z=15.0, kind=VEHICLE, half_len=2.5, half_wid=1.0)   # parked van
    world.traffic.put(1, x=-3.5, z=19.0)                     # person behind it
    known = _look_until(view, world, 1.0)
    assert list(known.uid) == [10]
    world.traffic.put(1, x=-0.5, z=19.0)                     # steps out past it
    known = _look_until(view, world, 1.3)
    assert 1 not in known.uid                                # still reacting
    known = _look_until(view, world, 1.7)
    assert 1 in known.uid


def test_out_of_view_is_kept_in_mind_a_moment_from_where_it_was_seen(world):
    view = TruthView(FairPlay(reaction_s=0.5, memory_s=1.0))
    world.traffic.put(1, x=0.0, z=30.0, kind=VEHICLE, vz=-5.0, half_len=2.0, half_wid=0.9)
    _look_until(view, world, 1.0)
    world.traffic.drop(1)                                    # gone from view
    known = _look_until(view, world, 1.8)
    assert list(known.uid) == [1]
    assert known.centre_ahead[0] == pytest.approx(30.0 - 5.0 * 0.8, abs=0.6)
    assert len(_look_until(view, world, 3.0)) == 0


def test_a_car_spanning_the_axis_is_at_zero_sideways(world):
    view = TruthView(FairPlay(reaction_s=0.0))
    world.traffic.put(1, x=0.5, z=20.0, kind=VEHICLE, half_len=2.2, half_wid=0.9)
    known = _look_until(view, world, 0.2)
    assert known.left[0] == 0.0 and known.ahead[0] == pytest.approx(17.8)


def test_a_car_on_a_bend_is_taken_to_follow_the_bend_and_not_to_leave_it(world):
    """Seen late, a car coming round a bend is where the bend has taken it: in its lane, square to it."""
    radius, speed = 60.0, 11.0
    centre = np.array([-radius + 3.0, 80.0])               # the bend's centre, off to the right of the car

    def place(time, turning=True):
        angle = speed * time / radius
        x, z = centre + radius * np.array([np.cos(angle), np.sin(angle)])
        heading = np.arctan2(-np.sin(angle), np.cos(angle))  # the way it moves round, as atan2(x, z)
        world.traffic.put(1, x, z, VEHICLE, vx=speed * np.sin(heading), vz=speed * np.cos(heading), yaw=heading,
                          half_len=2.3, half_wid=0.9)
        world.traffic.boxes = lambda: {**_Traffic.boxes(world.traffic),
                                       "turn": np.array([-speed / radius if turning else 0.0])}
        return np.array([x, z]), heading

    def known_at(turning):
        world.time, world.traffic.rows = 0.0, {}
        view = TruthView(FairPlay(reaction_s=0.5, occlude=False))
        for step in range(1, 16):
            world.time = round(0.1 * step, 6)
            where, heading = place(world.time, turning)
            known = view.look(world)
        return known, where, heading

    known, where, heading = known_at(turning=True)
    assert known.centre_left[0] == pytest.approx(where[0], abs=0.05)
    assert known.centre_ahead[0] == pytest.approx(where[1], abs=0.05)
    assert known.heading[0] == pytest.approx(heading, abs=0.01)
    # Carried straight on instead, it would be put the best part of a foot off, towards the inside.
    straight, where, _ = known_at(turning=False)
    assert abs(straight.centre_left[0] - where[0]) + abs(straight.centre_ahead[0] - where[1]) > 0.2


def test_something_slowing_is_known_to_be_slowing_and_carried_on_slowing(world):
    view = TruthView(FairPlay(reaction_s=0.5))
    speed, z = 10.0, 40.0
    for _ in range(12):
        world.time = round(world.time + 0.1, 6)
        speed -= 0.3                                        # braking at 3 m/s^2
        z -= speed * 0.1
        world.traffic.put(1, x=0.0, z=z, vz=-speed)
        known = view.look(world)
    assert known.accel[0] == pytest.approx(-3.0, abs=0.05)
    # As it was half a second ago (7.9 m/s), less what it has lost since: not the speed it was last seen doing.
    assert -known.speed[0] == pytest.approx(speed, abs=0.1)


def test_something_setting_off_is_not_taken_to_be_going_any_faster_than_it_was_seen_to(world):
    view = TruthView(FairPlay(reaction_s=0.5))
    world.traffic.put(1, x=-3.0, z=20.0)
    _look_until(view, world, 1.0)
    world.traffic.put(1, x=-3.0, z=20.0, vx=1.5)             # sets off, all at once
    known = _look_until(view, world, 1.7)
    assert known.cross[0] == pytest.approx(1.5)


# -- the dark (see ``truth.sight_in``) ------------------------------------------


def test_at_night_people_are_known_only_in_the_headlights_and_vehicles_by_their_lamps():
    from tests.scenes import make
    from src.sim.scenario import Parked, Start, Walker
    from src.sim.truth import sight_in

    def seen(hour, ahead):
        env = make("test_flat", start=Start(6.0), drive=False, cfg={"sun_time_hours": hour},
                   walkers=[Walker(6.0 + ahead, 1.5, to=1.5, go=-1.0)], parked=[Parked(6.0 + ahead, -4.5)])
        kinds = TruthView(FairPlay(reaction_s=0.0)).look(env).kind
        return 5 in kinds, 4 in kinds

    assert seen(12.0, 100.0) == seen(18.0, 100.0) == (True, True)      # by day, and with the sun just down
    assert seen(21.0, 100.0) == (False, True)
    assert seen(21.0, 30.0) == (True, True)
    env = make("test_flat", drive=False, cfg={"sun_time_hours": 21.0})
    assert 35.0 < sight_in(env, 160.0, dark=True) < 45.0 and sight_in(env, 160.0) == 160.0
    env.sun_hour = 18.6                                                  # dusk: in between
    assert 45.0 < sight_in(env, 160.0, dark=True) < 150.0


def test_the_driver_stops_in_the_dark_for_someone_stood_in_the_road():
    """It goes no faster than it can stop in what the headlights show, and so does not hit them."""
    from tests.scenes import play
    from src.sim.scenario import Start, Walker

    run = play("test_wide_shoulder", 14.0, start=Start(20.0, speed=17.0), cfg={"sun_time_hours": 21.0},      # (45 mph)
               walkers=[Walker(170.0, 0.0, to=0.0, go=-1.0)])
    assert run.crash is None and max(run.v) < 17.5
    assert run.s[-1] > 120.0


def test_night_and_heavy_rain_cap_the_speed_and_a_clear_day_does_not():
    from tests.scenes import make

    caps = {}
    for name, cfg in (("day", {"sun_time_hours": 12.0}), ("night", {"sun_time_hours": 21.0}),
                      ("downpour", {"sun_time_hours": 12.0, "weather": "wet", "precipitation": "rain", "precipitation_strength": 1.0})):
        caps[name] = make("test_flat", drive=False, cfg=cfg)._planner.see_speed
    assert caps["day"] is None and 13.0 < caps["night"] < 17.0 < caps["downpour"] < 35.0


def test_thicker_fog_of_any_kind_is_thicker_for_the_driver_too(monkeypatch):
    from tests.scenes import make
    from src.sim import sky
    from src.sim.truth import sight_in

    env = make("test_flat", drive=False, cfg={"weather": "wet", "precipitation": "none"})
    assert sight_in(env, 160.0) == 160.0
    monkeypatch.setattr(sky, "MIST_FOG", 0.03)
    env._air = None
    assert sight_in(env, 160.0) < 50.0 and sight_in(env, 160.0, lit=True) < 80.0
