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


def test_a_town_is_built_up_cheaply_and_the_country_has_farms():
    town = build_world(np.random.default_rng(5), "town").buildings
    kinds = [b.kind for b in town["instances"]]
    assert len(kinds) > 150 and {"store", "small", "apartment"} <= set(kinds)
    assert len(town["vertices"]) // 3 < 25_000                     # the whole town
    assert len(town["models"]) < 40
    country = build_world(np.random.default_rng(5), "country").buildings
    kinds = {b.kind for b in country["instances"]}
    assert "skyscraper" not in kinds and kinds & {"farmhouse", "barn", "shack"}
