"""The blind-spot monitor (src/sim/blindspot.py), on a car heading +z at 10 m/s with left = +x."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.sim import blindspot
from src.sim.blindspot import blind_spot
from src.sim.traffic.sim import PERSON, VEHICLE


def _env(monkeypatch, *others):
    """``others``: (x, z, vz, klass) of vehicles heading +z, 4.6 m by 1.8 m."""
    monkeypatch.setattr(blindspot, "mount_pose", lambda car, name: (None, (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), None))
    a = np.array(others, dtype=float).reshape(-1, 4)
    n = len(a)
    boxes = {"x": a[:, 0], "z": a[:, 1], "y": np.zeros(n), "yaw": np.zeros(n), "half_len": np.full(n, 2.3),
             "half_wid": np.full(n, 0.9), "vx": np.zeros(n), "vz": a[:, 2], "klass": a[:, 3].astype(int),
             "uid": np.arange(n)}
    return SimpleNamespace(traffic=SimpleNamespace(boxes=lambda: boxes), car=object(),
                           _ego_box=lambda: (np.zeros(3), np.array([0.0, 0.0, 10.0]), 0.0, 4.6, 1.8, 1.4))


def test_nothing_about(monkeypatch):
    assert blind_spot(_env(monkeypatch)) == blindspot.BlindSpot()


@pytest.mark.parametrize("other, flags", [
    ((3.5, -2.0, 10.0, VEHICLE), (True, False, False, False)),      # beside, on the left
    ((-3.5, 0.0, 10.0, VEHICLE), (False, False, True, False)),      # beside, on the right
    ((3.5, -25.0, 20.0, VEHICLE), (False, True, False, False)),     # coming up fast in the lane to the left
    ((3.5, -25.0, 10.0, VEHICLE), (False, False, False, False)),    # back there, keeping pace
    ((0.0, -8.0, 12.0, VEHICLE), (False, False, False, False)),     # behind in the car's own lane
    ((7.2, -1.0, 10.0, VEHICLE), (False, False, False, False)),     # two lanes over
    ((3.5, 6.0, 10.0, VEHICLE), (False, False, False, False)),      # ahead, in sight
    ((3.5, -2.0, 1.0, PERSON), (False, False, False, False)),       # people are not looked for
])
def test_flags(monkeypatch, other, flags):
    assert tuple(blind_spot(_env(monkeypatch, other))) == flags
