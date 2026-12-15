"""Vehicles left at the side of the road (``src.sim.traffic.parked``), and what the driver makes of them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.roads.world import build_world
from src.sim.traffic import Traffic, TrafficConfig
from src.sim.traffic.parked import GAP, HAZARD_TAKES, LEVELS, START_CLEAR, UID_BASE, level_of
from src.sim.traffic.sim import VEHICLE


@pytest.fixture(scope="module")
def town():
    return build_world(np.random.default_rng(4), template="test_city")


def _traffic(world, level, vehicles=0):
    return Traffic(world, TrafficConfig(vehicles=vehicles, walkers=0), seed=4, parked=level)


def test_half_of_drives_have_none_and_few_have_a_great_many():
    rng = np.random.default_rng(0)
    drawn = [level_of("random", rng) for _ in range(4000)]
    share = {name: drawn.count(name) / len(drawn) for name in LEVELS}
    assert share["none"] == pytest.approx(0.5, abs=0.03)
    assert share["few"] > share["some"] > share["lots"] > 0.04
    assert level_of(None, rng) == level_of(0, rng) == level_of(False, rng) == "none"
    assert level_of("some", rng) == "some"
    with pytest.raises(ValueError):
        level_of("plenty", rng)


def test_none_unless_asked_for(town):
    assert len(Traffic(town, TrafficConfig(vehicles=0, walkers=0), seed=4).parked) == 0
    assert len(_traffic(town, "none").parked) == 0


def test_how_many_goes_by_the_level_and_the_car_meets_the_few_there_are(town):
    few, some, lots = (_traffic(town, level).parked for level in ("few", "some", "lots"))
    assert 1 <= len(few) <= 4 and few.on_route.all() and len(np.unique(few.row)) == 1
    assert len(few) < len(some) < len(lots)
    assert some.on_route.all() and 3 <= len(np.unique(some.row)) <= 6
    assert len(np.unique(lots.row)) >= 10 and not lots.on_route.all()


def test_they_stand_in_rows_nose_to_tail_at_the_kerb_taking_little_of_the_lane(town):
    p = _traffic(town, "lots").parked
    start = np.asarray(town.route.points[0])
    assert (np.hypot(p.x - start[0], p.z - start[1]) >= START_CLEAR).all()
    assert (p.takes <= HAZARD_TAKES[1] + 0.2).all()
    sizes = np.bincount(p.row)
    assert sizes.max() >= 3 and (sizes[sizes > 0] <= 8).all()
    for row in np.flatnonzero(sizes > 1):
        who = np.flatnonzero(p.row == row)
        assert not p.hazard[who].any()                      # one stopped a moment is on its own
        for a, b in zip(who[:-1], who[1:]):
            # One behind the other, pointing the same way, a little apart.
            gap = math.hypot(p.x[b] - p.x[a], p.z[b] - p.z[a]) - p.half_len[a] - p.half_len[b]
            assert GAP[0] - 0.3 < gap < GAP[1] + 0.3
            assert abs(math.remainder(p.yaw[b] - p.yaw[a], 2.0 * math.pi)) < 0.2
    # None on top of another.
    for i in range(len(p)):
        d = np.hypot(p.x - p.x[i], p.z - p.z[i])
        d[i] = np.inf
        assert d.min() > 2.0 * p.half_wid[i]


def test_the_same_drive_has_the_same_ones_and_the_same_traffic_about_them(town):
    a, b = _traffic(town, "lots", vehicles=12), _traffic(town, "lots", vehicles=12)
    assert np.array_equal(a.parked.x, b.parked.x) and np.array_equal(a.parked.model, b.parked.model)
    for k in range(40):
        a.step(0.05, 0.05 * k)
        b.step(0.05, 0.05 * k)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.z, b.z)
    # Nothing sets off beside one.
    c = _traffic(town, "lots", vehicles=12)
    c.step(0.05, 0.0)
    on = np.flatnonzero(c.active)
    assert (np.hypot(c.parked.x[None, :] - c.x[on, None], c.parked.z[None, :] - c.z[on, None]) > 10.0).all()


def test_the_driver_is_told_which_vehicles_are_parked_and_which_have_their_hazard_lights_on(town):
    t = _traffic(town, "lots", vehicles=6)
    t.step(0.05, 0.0)
    boxes = t.boxes()
    p = t.parked
    mine = boxes["uid"] >= UID_BASE
    assert mine.sum() == len(p) and (boxes["klass"][mine] == VEHICLE).all()
    assert (boxes["parked"][~mine] == 0).all()
    assert np.array_equal(boxes["parked"][mine] == 2, p.hazard) and (boxes["parked"][mine] >= 1).all()
    assert (boxes["vx"][mine] == 0).all()
    # Hazard lights blink; nothing else of what is parked is lit.
    assert p.hazard.any()
    lit = []
    for k in range(20):
        t.time = 0.1 * k
        lit.append(t.hazard_lamps())
    lit = np.array(lit)
    assert not lit[:, ~p.hazard].any()
    assert lit[:, p.hazard].any(axis=0).all() and not lit[:, p.hazard].all(axis=0).any()


def test_traffic_eases_over_to_pass_what_is_parked_in_the_edge_of_its_lane(town):
    t = _traffic(town, "lots", vehicles=24)
    p = t.parked
    closest = np.inf
    for k in range(1200):
        t.step(0.05, 0.05 * k)
        on = np.flatnonzero(t.active & (t.half_wid > 0.7) & (t.half_wid < 1.0))
        if not on.size:
            continue
        fx, fz = np.sin(t.yaw[on])[:, None], np.cos(t.yaw[on])[:, None]
        dx, dz = p.x[None, :] - t.x[on, None], p.z[None, :] - t.z[on, None]
        ahead, across = np.abs(dx * fx + dz * fz), np.abs(-dx * fz + dz * fx)
        # (Going along the same street as it stands on, not turning a corner near it.)
        along = np.abs(np.sin(t.yaw[on, None] - p.yaw[None, :])) < 0.1
        beside = along & (ahead < t.half_len[on, None] + p.half_len[None, :])
        air = np.where(beside, across - t.half_wid[on, None] - p.half_wid[None, :], np.inf)
        if air.min() < closest:
            closest = float(air.min())
            i, j = np.unravel_index(int(np.argmin(air)), air.shape)
            worst = (k, int(on[i]), int(j), float(t.v[on[i]]), float(t.lat[on[i]]), float(p.takes[j]), bool(p.hazard[j]),
                     t.models[t.model[on[i]]].kind)
    assert closest > 0.05, worst
