"""Potholes of many kinds, manhole covers, the cones round a few, and what hides them."""

import math

import numpy as np
import pytest

from src.controllers.hazards import Gains, for_grip
from src.sim.environment import road_grip
from src.sim.holes import SHALLOW, Holes, drop, puddle
from src.sim.roads import plan as road_cfg
from src.sim.roads import snow as snowmod
from src.sim.roads.plan import generate_surface_features
from src.sim.roads.world import build_world

from .test_surface import _straight_road

_worlds = {}


def world(seed, template="country", ground="grass"):
    key = (seed, template, ground)
    if key not in _worlds:
        _worlds[key] = build_world(np.random.default_rng(seed), template, terrain_type=ground, buildings=False)
    return _worlds[key]


def _features(n=40):
    path = [(0.0, float(z)) for z in np.arange(0.0, 3000.0, 2.0)]
    out = []
    for k in range(n):
        bent = [(x + 0.001 * k, z) for x, z in path]      # a road of its own each time
        out += generate_surface_features(bent, 2, 3.5, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX, "street")
    return out


def test_about_half_are_the_minor_kind_and_the_driver_leaves_those_alone():
    holes = [f for f in _features() if f["kind"] in ("pothole", "patch")]
    sorts = np.array([f["sort"] for f in holes])
    minor = np.isin(sorts, ("dip", "pit", "patch"))
    assert 0.4 < minor.mean() < 0.6
    # None of the minor kind is one to steer for; every other one is.
    for f in holes:
        assert (f["kind"] == "pothole" and drop(f) >= SHALLOW) == (f["sort"] not in ("dip", "pit", "patch")), f
    # Too wide to straddle (gone round, over the middle if need be) is rare: the crater, a long cut turned across.
    steered = [f for f in holes if f["kind"] == "pothole" and drop(f) >= SHALLOW]
    wide = [f for f in steered if abs(f["length"] * math.sin(f["yaw"])) + abs(f["width"] * math.cos(f["yaw"]))
            >= Gains().huge_width or -f["height"] >= Gains().huge_depth]
    assert 0 < len(wide) < 0.05 * (~minor).sum()


def test_manhole_covers_lie_in_the_lanes_of_streets_a_slight_dip_and_never_steered_for():
    covers = [f for f in _features(10) if f["kind"] == "manhole" and f.get("pattern")]
    assert len(covers) > 50
    assert all(-0.021 < f["height"] < 0 and abs(f["offset"]) < 3.5 for f in covers)
    path = [(0.0, float(z)) for z in np.arange(0.0, 3000.0, 2.0)]
    assert not [f for f in generate_surface_features(path, 4, 3.6, "asphalt", 0.0, 0.0, "highway") if f["kind"] == "manhole"]


def test_shapes_square_cornered_and_turned():
    """A saw cut is a square hole with sheer sides; a hole turned on the road reaches across it."""
    cut = {"kind": "pothole", "s": 100.0, "offset": 1.0, "length": 1.2, "width": 0.8, "height": -0.08,
           "edge": 0.03, "shape": 12.0, "rough": 0.0, "yaw": 0.0}
    terrain, x = _straight_road([cut])
    surface = terrain.road_surface
    corner = surface.feature_heights(np.array([100.0 + 0.55]), np.array([1.0 + 0.36]))[0][0]
    assert corner == pytest.approx(-0.08, abs=1e-3)            # an ellipse would be nought there
    # Just inside the wall is the full depth; just outside, the road.
    assert surface.feature_heights(np.array([100.0 + 0.57]), np.array([1.0]))[0][0] < -0.07
    assert surface.feature_heights(np.array([100.0 + 0.62]), np.array([1.0]))[0][0] == 0.0
    turned = dict(cut, yaw=math.pi / 2.0, shape=2.0, edge=0.3)
    surface.set_features([turned])
    assert surface.feature_heights(np.array([100.0]), np.array([1.0 + 0.5]))[0][0] < -0.01      # long across now
    assert surface.feature_heights(np.array([100.0 + 0.5]), np.array([1.0]))[0][0] == 0.0


def test_a_tyre_rolls_over_a_hole_smaller_than_it_and_drops_into_a_bigger_one():
    pit = {"kind": "pothole", "s": 100.0, "offset": 1.0, "length": 0.18, "width": 0.16, "height": -0.035, "edge": 0.3}
    hole = dict(pit, length=0.7, width=0.6, height=-0.05)
    for f, least, most in ((pit, 0.0, SHALLOW), (hole, 0.04, 0.06)):
        terrain, x = _straight_road([f])
        surface = terrain.road_surface
        z = 100.0 + 20.0
        before = surface.contact_height(x - 1.0, z - 3.0, 0.0, 10.0, 0.32)
        low = min(surface.contact_height(x - 1.0, z + d, 0.0, 10.0, 0.32) for d in np.arange(-0.4, 0.4, 0.02))
        assert least <= before - low <= most
        assert drop(f) == pytest.approx(min(before - low, -f["height"]), abs=0.01)


def test_where_a_hole_is_goes_by_its_shape_and_turn():
    w = world(3)
    holes = Holes.of(w)
    assert len(holes) and len(holes.shape) == len(holes)
    for k in range(min(len(holes), 20)):
        fx, fz = math.sin(holes.yaw[k]), math.cos(holes.yaw[k])
        along = np.array([holes.x[k], holes.z[k]]) + 0.8 * holes.half_len[k] * np.array([fx, fz])
        across = np.array([holes.x[k], holes.z[k]]) + 0.8 * holes.half_wid[k] * np.array([fz, -fx])
        beyond = np.array([holes.x[k], holes.z[k]]) + 1.2 * holes.half_len[k] * np.array([fx, fz])
        found = holes.under(np.array([along, across, beyond]))
        assert found[0] == k and found[1] == k and found[2] != k


def test_cones_stand_round_a_few_holes_and_hitting_one_costs():
    from src.sim.debris import scatter, strike_cost

    for seed in range(1, 12):
        w = world(seed)
        coned = [(b, f) for b in w.built.edges.values() for f in b.features if f.get("cones")]
        if coned:
            break
    assert coned, "no coned hole in eleven worlds"
    debris = scatter(w, 1, "none")
    cones = [i for i in debris.items if i.where == "hole"]
    assert len(cones) == sum(len(f["cones"]) for _, f in coned)
    assert all(c.kind == "cone" and 0.6 < c.height < 0.8 for c in cones)     # standing, not lying
    assert all(strike_cost(c, 10.0) > 0 for c in cones)
    for b, f in coned:
        assert 1 <= len(f["cones"]) <= 3 and f["sort"] in road_cfg.CONED


def test_snow_fills_the_holes_it_covers_and_they_come_back_without_it():
    w = world(3, "crossroad", "snow")
    assert w.snow
    every = [f for b in w.built.edges.values() for f in getattr(b, "all_features", b.features) if f["kind"] == "pothole"]
    left = [f for b in w.built.edges.values() for f in b.features if f["kind"] == "pothole"]
    assert len(left) < len(every)                                  # some filled...
    from src.sim.holes import under_snow

    for b in w.built.edges.values():
        for f in b.features:
            if f["kind"] == "pothole":
                assert not under_snow(b, w.snow[b.edge.id], f)       # ...the rest show, at least in part
        assert len(b.surface.features) == len(b.features)
    snowmod.fill_holes(w.built, None)
    try:
        assert len([f for b in w.built.edges.values() for f in b.features if f["kind"] == "pothole"]) == len(every)
    finally:
        snowmod.fill_holes(w.built, w.snow)


def test_a_puddle_hides_the_hole_under_it_from_the_driver_but_it_is_still_there():
    w = world(7)
    holes = Holes.of(w)
    assert holes.see(w, 0.0, 0.0).all()                            # dry: every one shows
    seen = holes.see(w, 1.0, 1.0)
    assert 0 < (~seen).sum() < len(holes)
    uids = set(holes.boxes()["uid"].tolist())
    assert len(uids) == seen.sum()
    k = int(np.flatnonzero(~seen)[0])
    assert puddle(np.array([[holes.x[k], holes.z[k]]]), 1.0, 1.0)[0] > 0.5
    assert holes.under(np.array([[holes.x[k], holes.z[k]]]))[0] == k     # a wheel still drops in


def test_moves_round_things_are_gentler_on_poor_grip():
    dry = for_grip(Gains(), 9.81 * 1.2 * road_grip("asphalt", "dry"))
    assert dry == Gains()
    wet = for_grip(Gains(), 9.81 * 1.2 * road_grip("asphalt", "wet"))
    snow = for_grip(Gains(), 9.81 * 1.2 * 0.3)
    for name in ("lat_accel", "thing_lat_accel", "weave_lat_most", "swerve_lat_accel"):
        assert getattr(snow, name) < getattr(wet, name) <= getattr(dry, name)
    assert snow.swerve_lat_accel < 0.75 * 9.81 * 1.2 * 0.3


def test_a_trail_has_no_hole_it_cannot_be_driven_over():
    """A trail is one lane, with no way round: a hole too wide to straddle stopped the car for good."""
    path = [(0.0, float(z)) for z in np.arange(0.0, 3000.0, 2.0)]
    for k in range(30):
        bent = [(x + 0.001 * k, z) for x, z in path]
        for f in generate_surface_features(bent, 1, 3.4, "dirt_trail", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX, "rural"):
            if f["kind"] != "pothole":
                continue
            assert f["sort"] in road_cfg.TRAIL_HOLE_KINDS and not f.get("cones")
            if drop(f) < SHALLOW:
                continue                                    # (a dip or a pit: driven over as if not there)
            across = abs(f["length"] * math.sin(f["yaw"])) + abs(f["width"] * math.cos(f["yaw"]))
            assert across < Gains().huge_width and -f["height"] < Gains().huge_depth
