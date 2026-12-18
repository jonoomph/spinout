import math
from types import SimpleNamespace

import numpy as np

from training.recovery import KINDS, recovered, spot_for


def test_gate_requires_sustained_alignment_and_forward_motion():
    good = [(.25, math.radians(3), 5.)] * 10
    assert recovered([(2., .3, 3.)] + good, False)
    assert not recovered(good, True)
    assert not recovered(good[1:], False)
    for point in ((.5, 0., 5.), (0., .15, 5.), (0., 0., 0.)):
        assert not recovered([point] + good[1:], False)


def test_both_road_sides_and_heading_directions(monkeypatch):
    from src.sim import place

    route = SimpleNamespace(s=[0, 50], kerb_room=[3., 3.], far_room=[5., 5.])
    env = SimpleNamespace(world=SimpleNamespace(route=route, convention=SimpleNamespace(side_sign=-1.)),
                          _planner=SimpleNamespace(_last_projection=[5.], lane_move=None),
                          _telemetry=SimpleNamespace(state=SimpleNamespace(v_ego=10.)))
    monkeypatch.setattr(place, "way_back", lambda env, spot: "")
    for kind in KINDS:
        s = spot_for(env, kind, np.random.default_rng(44))
        assert s == spot_for(env, kind, np.random.default_rng(44))
        if kind.startswith("shoulder"):
            assert -3 < s.left < -2
        elif kind.startswith("across"):
            assert s.left > 1
        if kind.endswith("_out"):
            assert s.left * s.turn > 0
        if kind.endswith("_in"):
            assert s.left * s.turn < 0
    monkeypatch.setattr(place, "way_back", lambda env, spot: "a stop too near")
    assert spot_for(env, "shoulder_out", np.random.default_rng(44)) is None
