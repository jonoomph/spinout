"""How roads are painted and edged (see ``src/sim/roads/paint.py``)."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from src.sim.roads import paint
from src.sim.roads.mesh import _EdgeGrid, build_network_vertices
from src.sim.roads.world import build_world

_cache = {}


def world(template: str, seed: int = 3):
    key = (template, seed)
    if key not in _cache:
        _cache[key] = build_world(np.random.default_rng(seed), template, buildings=False)
    return _cache[key]


def meshes(w, look=None, **kw):
    paint.OVERRIDE = look
    try:
        return {k: v.reshape(-1, 10 if k in ("relief", "structures") else 7) if v.size else v.reshape(0, 7)
                for k, v in build_network_vertices(w.terrain, w.built, skirt_color=w.terrain.color, **kw).items()}
    finally:
        paint.OVERRIDE = None


def offsets(b, points, most: int = 400):
    """Station and offset on ``b`` of (some of) ``points``."""
    rng = np.random.default_rng(0)
    take = points if len(points) <= most else points[rng.choice(len(points), most, replace=False)]
    return np.array([b.edge.locate((float(p[0]), float(p[2]))) for p in take])


def rural(w):
    return max((b for b in w.built.edges.values() if b.edge.spec.road_class == "rural" and b.edge.spec.lanes == 2),
               key=lambda b: b.edge.length)


def test_the_same_roads_get_the_same_looks():
    w = world("crossroad")
    assert paint.looks(w.built) == paint.looks(w.built)
    a, b = meshes(w), meshes(w)
    for name in ("lines", "edging"):
        assert np.array_equal(a[name], b[name])


def test_test_worlds_keep_plain_new_lines_and_clean_edges():
    w = build_world(np.random.default_rng(0), "test_flat", buildings=False)
    looks = paint.looks(w.built)
    assert all(look.plain and look.layout == "full" for look in looks.values())
    m = meshes(w)
    assert len(m["lines"]) and np.allclose(m["lines"][:, 6], 1.0)
    assert len(m["edging"]) == 0


def test_every_kind_of_road_turns_up_and_highways_are_always_painted():
    layouts, centres, shoulders, conditions = Counter(), Counter(), Counter(), []
    for seed in range(400):
        for road_class in ("rural", "street", "arterial", "highway"):
            b = type("B", (), {})()
            b.edge = type("E", (), {"id": seed, "length": 900.0,
                                    "spec": type("S", (), {"road_class": road_class, "lanes": 2, "one_way": False})()})()
            look = paint.choose_look(b, 12345)
            if road_class == "highway":
                assert look.layout == "full"
            layouts[look.layout] += 1
            centres[look.centre] += 1
            shoulders[look.shoulder] += 1
            conditions.append(look.condition)
    assert set(layouts) == set(paint.LAYOUTS)
    assert {"double", "solid", "dashed"} <= set(centres)
    assert set(shoulders) == set(paint.SHOULDERS)
    # From new to nearly gone.
    assert min(conditions) < 0.35 and max(conditions) > 0.97


def test_which_lines_are_painted_follows_the_layout():
    w = world("crossroad")
    b = rural(w)
    spec = b.edge.spec
    base = replace(paint.Look(), condition=1.0, ragged=0.3, shoulder="gravel")
    seen = {}
    for layout in paint.LAYOUTS:
        lines = paint.line_mesh(b, _EdgeGrid(b), replace(base, layout=layout), 1)
        seen[layout] = np.abs(offsets(b, lines[:, :3])[:, 1]) if len(lines) else np.zeros(0)
    assert len(seen["none"]) == 0
    assert (seen["edges"] > spec.half_road - 0.3).all()
    assert (seen["centre"] < 0.5).all()
    assert (seen["full"] < 0.5).any() and (seen["full"] > spec.half_road - 0.3).any()


def test_a_double_yellow_is_two_lines_either_side_of_the_centre():
    w = world("crossroad")
    b = rural(w)
    look = replace(paint.Look(), layout="centre", centre="double", width=0.12)
    lines = paint.line_mesh(b, _EdgeGrid(b), look, 1)
    across = offsets(b, lines[:, :3])[:, 1]
    gap = paint.DOUBLE_GAP
    assert (np.abs(across) > 0.5 * gap - 0.02).all()
    assert (np.abs(across) < 0.5 * gap + 0.12 + 0.02).all()
    assert (across > 0).any() and (across < 0).any()
    # Yellow: more red than blue.
    assert (lines[:, 3] > lines[:, 5] + 0.3).all()


def test_passing_zones_keep_off_the_ends_and_are_long_enough_to_pass_in():
    w = world("crossroad")
    b = rural(w)
    look = replace(paint.Look(), zoned=True)
    s = np.arange(0.0, b.edge.length, 1.0)
    styles = paint._centre_zones(b, look, np.random.default_rng(1), s)
    assert (styles[(s < 60.0) | (s > b.edge.length - 60.0)] == "double").all()
    passing = np.where(styles != "double")[0]
    for run in np.split(passing, np.where(np.diff(passing) > 1)[0] + 1) if len(passing) else ():
        assert s[run[-1]] - s[run[0]] >= paint.MIN_PASSING


def test_worn_paint_wears_along_the_road_and_restriped_paint_is_new():
    w = world("crossroad")
    b = rural(w)
    look = replace(paint.Look(), condition=0.45, spread=0.12, restripe=(200.0, 400.0))
    s = np.arange(0.0, b.edge.length, 1.0)
    c = paint.condition_along(look, np.random.default_rng(2), s)
    assert ((c >= 0.05) & (c <= 1.0)).all()
    assert np.ptp(c[(s < 190.0)]) > 0.05                  # it wanders
    assert (c[(s > 210.0) & (s < 390.0)] > 0.95).all()     # new paint
    assert (c[s < 190.0] < 0.8).all()
    lines = paint.line_mesh(b, _EdgeGrid(b), replace(look, layout="full"), 1)
    assert ((lines[:, 6] >= 0.05) & (lines[:, 6] <= 1.0)).all()
    # Old paint is duller than new.
    old = paint.paint_colour(False, np.array([0.3]))[0]
    new = paint.paint_colour(False, np.array([1.0]))[0]
    assert old.sum() < new.sum()


def test_gravel_roads_are_not_painted():
    """Nobody paints a lane or two of gravel; a road wider than that is striped all the same."""
    w = world("crossroad")
    narrow = all(b.edge.spec.lanes <= paint.UNPAINTED_LANES for b in w.built.edges.values())
    m = meshes(w, painted=False)
    assert (len(m["lines"]) == 0) == narrow
    looks = paint.looks(w.built, unpainted=True)
    for edge_id, b in w.built.edges.items():
        if b.edge.spec.lanes <= paint.UNPAINTED_LANES:
            assert looks[edge_id].layout == "none"


@pytest.mark.parametrize("template", ["crossroad", "interchange"])
def test_ragged_edges_stay_at_the_edges(template):
    w = world(template)
    edging = meshes(w)["edging"]
    assert len(edging)
    alpha = edging[:, 6]
    assert (((alpha >= 0.0) & (alpha <= 1.0)) | ((alpha >= 2.0) & (alpha <= 3.0))).all()
    for b in w.built.edges.values():
        mine = paint.edge_mesh(w.built, b, _EdgeGrid(b), paint.looks(w.built)[b.edge.id], [0.5] * 4, w.terrain.color, 1)
        if not len(mine):
            continue
        so = offsets(b, mine[:, :3])
        inside = (so[:, 0] > 10.0) & (so[:, 0] < b.edge.length - 10.0)
        across = np.abs(so[inside, 1])
        # Never further into the lanes than a crumbling edge reaches, nor far onto the verge.
        assert (across > b.edge.spec.half_road - 0.6).all()
        assert (across < b.edge.spec.half_width + 3.0).all()
        # Not on a bridge or in a tunnel.
        for span in b.edge.spans:
            assert not ((so[:, 0] > span.start_s + 2.0) & (so[:, 0] < span.end_s - 2.0)).any()


def test_town_streets_have_kerbs_not_ragged_edges():
    assert len(meshes(world("town"))["edging"]) == 0
