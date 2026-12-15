"""Potholes as the driver knows them, and what a wheel dropping into one costs (``src.sim.holes``)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.sim.holes import DROP_LEAST, DROP_MOST, UID_BASE, Holes, drop_cost
from src.sim.traffic.collide import CRASH_PENALTIES
from src.sim.truth import THING


class _Edge:
    """A straight road along +z."""

    def offset_point(self, s, off):
        return off, s

    def direction_at(self, s):
        return 0.0, 1.0


def _world(*features):
    return SimpleNamespace(built=SimpleNamespace(edges={0: SimpleNamespace(edge=_Edge(), features=list(features))}))


def _hole(s, offset, depth, length=1.2, width=0.8):
    return {"kind": "pothole", "s": s, "offset": offset, "height": -depth, "length": length, "width": width}


def test_only_the_holes_deep_enough_to_matter_are_kept():
    holes = Holes.of(_world(_hole(10.0, 0.5, 0.06), _hole(20.0, 0.0, 0.01), {"kind": "bump", "s": 5.0, "offset": 0.0,
                                                                              "height": 0.05, "length": 1.0, "width": 1.0}))
    assert len(holes) == 1
    assert (holes.x[0], holes.z[0], holes.depth[0]) == (0.5, 10.0, 0.06)
    assert len(Holes.of(SimpleNamespace())) == 0


def test_the_driver_knows_each_as_a_thing_lower_than_the_road():
    boxes = Holes.of(_world(_hole(10.0, 0.5, 0.06))).boxes()
    assert boxes["klass"][0] == THING and boxes["uid"][0] == UID_BASE
    assert boxes["height"][0] == -0.06
    assert (boxes["half_len"][0], boxes["half_wid"][0]) == (0.6, 0.4)


def test_a_wheel_is_in_a_hole_only_inside_its_rim():
    holes = Holes.of(_world(_hole(10.0, 0.5, 0.06)))
    inside = holes.under(np.array([[0.5, 10.0], [0.5, 10.55], [0.85, 10.0], [0.5, 10.65], [0.95, 10.0], [0.85, 10.5]]))
    assert inside.tolist() == [0, 0, 0, -1, -1, -1]         # (the last is in its box but past the rounded rim)


def test_a_deep_hole_taken_fast_costs_most_and_none_come_near_a_crash():
    assert drop_cost(0.02, 0.0) < drop_cost(0.02, 15.0) < drop_cost(0.08, 15.0)
    assert drop_cost(0.08, 2.0) < drop_cost(0.08, 15.0)
    assert DROP_LEAST <= drop_cost(0.02, 0.0) and drop_cost(0.5, 40.0) == DROP_MOST
    assert DROP_MOST < min(CRASH_PENALTIES.values())
