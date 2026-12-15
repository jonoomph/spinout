"""What stands round the roads outside a town: ponds, shrubs, sidewalks and the people at home."""

from __future__ import annotations

import pytest

import math

import numpy as np
from scipy.spatial import cKDTree

from src.sim.plants import INSTANCE_FLOATS, SHAPES, make_shapes, random_plant
from src.sim.roads.scenery import autumn_share
from src.sim.roads.streetscape import sidewalk_stretches
from src.sim.traffic import Traffic, TrafficConfig
from src.sim.traffic.paths import build_sidewalks
from src.sim.water import FREEBOARD, pond_vertices

from src.sim.roads.world import build_world

_cache = {}


def world_for(template: str, seed: int = 3):
    """A furnished world: buildings, shrubs and ponds included."""
    if (template, seed) not in _cache:
        _cache[template, seed] = build_world(np.random.default_rng(seed), template)
    return _cache[template, seed]


def _road_distance(world, points):
    centres = np.vstack([b.centers for b in world.built.edges.values()])
    half = np.concatenate([np.full(len(b.centers), b.edge.spec.half_width) for b in world.built.edges.values()])
    dist, idx = cKDTree(centres).query(np.asarray(points, dtype=float))
    return dist - half[idx]


def _worlds(template="country", seeds=range(1, 5)):
    return [world_for(template, seed) for seed in seeds]


@pytest.mark.slow
def test_a_town_has_no_ponds():
    assert world_for("town").ponds == []


@pytest.mark.slow
def test_ponds_lie_clear_of_roads_and_buildings_with_ground_round_them():
    worlds = [w for w in _worlds() if w.ponds]
    assert worlds, "no country world with a pond"
    for world in worlds:
        terrain = world.terrain
        for pond in world.ponds:
            rim = pond.outline
            assert (_road_distance(world, rim) > 12.0).all()
            for b in world.buildings["instances"]:
                gap = np.hypot(rim[:, 0] - b.center[0], rim[:, 1] - b.center[1]).min()
                assert gap > 0.5 * math.hypot(b.width, b.depth) + 8.0
            # Water lies in the middle and the ground stands above it all the way round,
            # at the rim and a little beyond it: nowhere does it end in open air.
            assert terrain._height_from_grid(pond.x, pond.z) < pond.level - 0.2
            for reach in (1.0, 1.15):
                ring = np.column_stack([pond.x + (rim[:, 0] - pond.x) * reach, pond.z + (rim[:, 1] - pond.z) * reach])
                ground = np.array([terrain._height_from_grid(float(x), float(z)) for x, z in ring])
                assert (ground > pond.level + 0.3 * FREEBOARD).all()
        water = pond_vertices(world.ponds)
        assert water.shape[1] == 4 and len(water) % 3 == 0 and np.isfinite(water).all()


@pytest.mark.slow
def test_no_tree_stands_in_a_pond():
    for world in [w for w in _worlds() if w.ponds]:
        trees = np.array([(x, z) for kind, x, _, z in world.sites if kind == "tree"])
        for pond in world.ponds:
            assert (np.hypot(trees[:, 0] - pond.x, trees[:, 1] - pond.z) > pond.radius).all()


def test_shrubs_stand_by_homes_and_off_the_road():
    world = world_for("country")
    plants = world.plants
    assert set(plants) == set(SHAPES)
    rows = np.vstack([plants[name] for name in SHAPES])
    assert rows.shape[1] == INSTANCE_FLOATS and len(rows) > 20 and np.isfinite(rows).all()
    assert (_road_distance(world, rows[:, [0, 2]]) > 0.5).all()
    homes = np.array([b.center for b in world.buildings["instances"]])
    assert (cKDTree(homes).query(rows[:, [0, 2]])[0] < 40.0).all()
    # They are not all alike.
    assert len(np.unique(np.round(rows[:, 4:7], 2), axis=0)) > 15
    assert (rows[:, 13] > 0.0).any() and (rows[:, 13] == 0.0).any()         # some in flower, some not


def test_plant_shapes_are_few_triangles():
    for name, shape in make_shapes().items():
        assert shape.shape[1] == 3 and len(shape) % 3 == 0 and len(shape) // 3 <= 36, name
    rng = np.random.default_rng(1)
    sizes = [random_plant(rng)["size"] for _ in range(200)]
    assert min(s[1] for s in sizes) > 0.2 and max(s[1] for s in sizes) < 3.5


def test_autumn_is_a_share_and_the_same_for_a_seed():
    shares = {autumn_share(seed) for seed in range(40)}
    assert all(0.0 <= s <= 1.0 for s in shares) and len(shares) > 1
    assert autumn_share(7) == autumn_share(7)


@pytest.mark.slow
def test_some_country_roads_have_a_sidewalk_and_it_keeps_off_bridges():
    found = 0
    for template in ("country", "crossroad", "interchange"):
        for world in _worlds(template, range(1, 4)):
            for b in world.built.edges.values():
                spec = b.edge.spec
                stretches = sidewalk_stretches(world.built, b)
                if spec.sidewalk <= 0.0:
                    assert stretches == []
                    continue
                assert spec.lanes <= 3 and spec.road_class not in ("highway", "ramp")
                for side, lo, hi, width in stretches:
                    found += 1
                    assert side in (-1.0, 1.0) and hi - lo > 25.0 and width == spec.sidewalk
                    assert spec.sidewalk_side in (0, int(side))
                    for span in b.edge.spans:
                        assert hi <= span.start_s or lo >= span.end_s
    assert found > 0


def test_people_live_outside_towns():
    world = world_for("country")
    walks = build_sidewalks(world, seed=1)
    assert walks is not None and walks.yard.any()
    # A path round a home keeps off the road.
    k = np.where(walks.yard)[0]
    x, z, _, _ = walks.point(walks.spot_stretch, walks.spot_s, np.zeros(len(walks.spot_s)))
    yard_spots = walks.yard[walks.spot_stretch]
    assert (_road_distance(world, np.column_stack([x, z])[yard_spots]) > 1.0).all()
    assert (walks.other[k] == -1).all()
    traffic = Traffic(world, TrafficConfig(density=0.6), seed=1)
    assert traffic.wn >= 4
    assert Traffic(world, TrafficConfig(density=0.0), seed=1).wn == 0


def test_people_gather_round_the_player_and_those_nearby_are_left_alone():
    from src.sim.traffic import Ego

    world = world_for("country")
    traffic = Traffic(world, TrafficConfig(density=0.8, vehicles=0), seed=3)
    b = world.built.edges[min(world.built.edges)]
    centre = b.centers[len(b.centers) // 2]
    ego = Ego(np.array([centre[0], 0.0, centre[1]]), np.zeros(3), 0.0, 4.5, 1.8)

    def near(limit):
        return np.hypot(traffic.wx - centre[0], traffic.wz - centre[1]) < limit

    # The first step puts everyone round the player, some of them close by.
    traffic.step(1.0 / 60.0, 0.0, ego)
    assert int(near(90.0).sum()) >= 1
    before = int(near(230.0).sum())
    kept = np.where(near(200.0))[0]
    where = traffic.wstretch[kept].copy()
    for step in range(900):
        traffic.step(1.0 / 60.0, step / 60.0, ego)
    assert int(near(230.0).sum()) >= before
    assert int(near(230.0).sum()) >= min(traffic.wn, 6) // 2
    # Nobody who was close by has been taken away.
    assert np.array_equal(traffic.wstretch[kept], where)
