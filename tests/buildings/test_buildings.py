"""Building models, the buildings stood from them, and where they stand."""

import numpy as np
import pytest

from src.sim.buildings import KINDS, baked, make_models, sample
from src.sim.buildings.models import VERTEX_FLOATS
from src.sim.buildings.render import INSTANCE_FLOATS, instance_rows
from src.sim.roads.world import build_world


@pytest.fixture(scope="module")
def models():
    return make_models(np.random.default_rng(7))


def test_a_scene_has_every_kind_in_few_triangles(models):
    assert {m.kind for m in models} == set(KINDS)
    for m in models:
        assert m.vertices.shape[1] == VERTEX_FLOATS and len(m.vertices) % 3 == 0
        assert np.isfinite(m.vertices).all()
        assert 8 <= m.triangles <= 120, (m.kind, m.triangles)
    assert sum(m.triangles for m in models) < 1500


def test_models_are_the_same_for_the_same_seed():
    a, b = make_models(np.random.default_rng(3)), make_models(np.random.default_rng(3))
    assert all(np.array_equal(x.vertices, y.vertices) for x, y in zip(a, b))
    c = make_models(np.random.default_rng(4))
    assert any(x.vertices.shape != y.vertices.shape or not np.array_equal(x.vertices, y.vertices) for x, y in zip(a, c))


@pytest.mark.parametrize("kind", KINDS)
def test_buildings_of_a_kind_differ_and_fit_their_model(models, kind):
    rng = np.random.default_rng(11)
    made = [sample(models, kind, rng) for _ in range(40)]
    for b in made:
        model = models[b.model]
        assert model.kind == kind
        assert model.depth[0] <= b.depth <= model.depth[1]
        assert b.height >= b.ground_height > 2.0
        assert all(0.0 <= c <= 1.0 for colour in (b.wall, b.trim, b.roof, b.accent) for c in colour)
    assert len({round(b.width, 1) for b in made}) > 10
    assert len({b.wall for b in made}) > 10
    assert instance_rows(made).shape == (40, INSTANCE_FLOATS)


def test_stood_buildings_reach_into_the_ground_and_up_to_their_top(models):
    rng = np.random.default_rng(5)
    for kind in KINDS:
        b = sample(models, kind, rng)
        b.center, b.rotation, b.base_height = (100.0, 50.0), 0.7, 12.0
        tris = baked(models, [b])
        assert tris.shape[1] == 10 and len(tris) == len(models[b.model].vertices)
        assert np.isfinite(tris).all()
        assert tris[:, 1].min() < 12.0 - 2.0                       # footings, for sloping ground
        assert abs(tris[:, 1].max() - b.top) < 0.75, kind
        reach = np.hypot(tris[:, 0] - 100.0, tris[:, 2] - 50.0).max()
        assert reach < 0.5 * np.hypot(b.width, b.depth) + 5.0      # eaves, a porch, a lean-to


@pytest.mark.slow
def test_a_town_is_built_up_cheaply_and_the_country_has_farms():
    town = build_world(np.random.default_rng(5), "town").buildings
    kinds = [b.kind for b in town["instances"]]
    assert len(kinds) > 150 and {"store", "small", "apartment"} <= set(kinds)
    assert len(town["vertices"]) // 3 < 25_000                     # the whole town
    assert len(town["models"]) < 40
    country = build_world(np.random.default_rng(5), "country").buildings
    kinds = {b.kind for b in country["instances"]}
    assert "skyscraper" not in kinds and kinds & {"farmhouse", "barn", "shack"}


def test_a_wide_building_is_not_stood_across_a_street():
    """A street narrower than a building must not slip between the points the building is checked at."""
    from types import SimpleNamespace

    from src.sim.buildings.place import _road_clearance

    spec = SimpleNamespace(half_width=3.8, sidewalk=0.0)
    street = SimpleNamespace(centers=np.column_stack([np.arange(0.0, 200.0, 1.0), np.full(200, 50.0)]),
                             edge=SimpleNamespace(spec=spec))
    clear = _road_clearance(SimpleNamespace(edges={1: street}, along_step=1.0))
    block = SimpleNamespace(width=29.0, depth=16.8)
    for rotation in (0.0, 0.4, 1.55, 3.0):
        # Wherever the street crosses it: through the middle, a quarter of the way in, by the wall.
        for off in (0.0, 4.0, 7.0, -7.2, 11.0):
            assert not clear(block, (100.0, 50.0 + off), rotation), (rotation, off)
    # And it may stand beside the street.
    assert clear(block, (100.0, 50.0 + 0.5 * 16.8 + 3.8 + 3.5), 0.0)
    assert clear(block, (100.0, 50.0 - 0.5 * 29.0 - 3.8 - 3.5), 1.5708)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [911800, 3])
def test_no_building_stands_on_a_town_street(seed):
    import math

    world = build_world(np.random.default_rng(seed), "town")
    for b in world.buildings["instances"]:
        cos, sin = math.cos(b.rotation), math.sin(b.rotation)
        for e in world.built.edges.values():
            dx, dz = e.centers[:, 0] - b.center[0], e.centers[:, 1] - b.center[1]
            across = np.maximum(np.abs(dx * cos - dz * sin) - 0.5 * b.width, 0.0)
            along = np.maximum(np.abs(dx * sin + dz * cos) - 0.5 * b.depth, 0.0)
            assert np.hypot(across, along).min() > e.edge.spec.half_width, (b.kind, b.center, e.edge.id)
