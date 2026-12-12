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
