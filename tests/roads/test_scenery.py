"""Things beside and on the road: sidewalks, street furniture, tunnel lights,
trees, lane closures and exit signs."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from src.sim.planner import PlannerPreviewer
from src.sim.roads.roadworks import CLOSURE_TAPER, build_roadworks, closure_markers, plan_closures
from src.sim.roads.route import build_route, travel_lanes
from src.sim.roads.scenery import TREE_BUDGET, build_trees, tree_sites
from src.sim.roads.streetscape import build_streetscape
from src.sim.roads.world import build_world

from .test_world import world_for


def _with_closure(template="country", seeds=range(1, 30)):
    for seed in seeds:
        world = world_for(template, seed)
        for c in world.network.closures:
            for edge, d, a, b in world.route.legs:
                if edge == c.edge and d == c.direction and min(a, b) < min(c.start_s, c.end_s) and max(a, b) > max(c.start_s, c.end_s):
                    return world, c
    raise AssertionError("no world whose route passes a lane closure")


# -- streetscape ------------------------------------------------------------

@pytest.mark.slow
def test_streetscape_is_the_same_every_time_and_sound():
    world = world_for("town")
    lit, glow = build_streetscape(world.terrain, world.built, world.look_seed)
    again, glow_again = build_streetscape(world.terrain, world.built, world.look_seed)
    assert np.array_equal(lit, again) and np.array_equal(glow, glow_again)
    assert lit.shape[1] == 10 and len(lit) % 3 == 0 and len(lit) > 3000
    assert glow.shape[1] == 7 and len(glow) % 3 == 0 and len(glow) > 0
    assert np.isfinite(lit).all() and np.isfinite(glow).all()
    assert np.allclose(np.linalg.norm(lit[:, 3:6], axis=1), 1.0, atol=1e-3)


@pytest.mark.slow
def test_only_towns_get_street_furniture_and_paving_goes_only_where_a_road_has_a_sidewalk():
    for template in ("country", "crossroad", "interchange"):
        world = world_for(template)
        lit, glow = build_streetscape(world.terrain, world.built, world.look_seed)
        tunnels = [sp for b in world.built.edges.values() for sp in b.edge.spans if sp.kind == "tunnel"]
        paved = any(b.edge.spec.sidewalk > 0.0 for b in world.built.edges.values())
        if not tunnels:
            assert len(glow) == 0                       # no lamps out of town
            assert (len(lit) > 0) == paved              # plain paving, and only beside those roads
            assert not any(kind in ("lamp", "bench", "bin") for kind, *_ in world.sites)


def test_tall_street_furniture_keeps_off_the_road():
    world = world_for("town")
    lit, _ = build_streetscape(world.terrain, world.built, world.look_seed)
    # Anything standing more than half a metre above the ground is a lamp,
    # tree, bench or bin: none of their bases may be on a carriageway.
    ground = np.array([world.terrain._height_from_grid(float(x), float(z)) for x, _, z in lit[::37, :3]])
    tall = lit[::37][lit[::37, 1] - ground > 0.6]
    assert len(tall) > 50
    surface = world.built.surface
    on_road = 0
    for x, y, z in tall[:, :3]:
        if y - float(world.terrain._height_from_grid(float(x), float(z))) > 4.5:
            continue  # lamp arms reach out over the kerb
        on_road += bool(surface.on_deck(float(x), float(z)))
    assert on_road == 0


@pytest.mark.slow
def test_some_tunnels_are_lit():
    lit_tunnels = 0
    for seed in (28, 3, 5, 9, 12, 17, 21):
        world = world_for("country", seed)
        tunnels = [sp for b in world.built.edges.values() for sp in b.edge.spans if sp.kind == "tunnel"]
        lit, glow = build_streetscape(world.terrain, world.built, world.look_seed)
        if not tunnels:
            assert len(glow) == 0
        elif len(glow):
            lit_tunnels += 1
            assert np.isfinite(glow).all()
    assert lit_tunnels >= 1


# -- trees ------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("template", ["country", "interchange", "town"])
def test_trees_stand_clear_of_roads_and_buildings(template):
    world = build_world(np.random.default_rng(3), template)
    rng = np.random.default_rng(world.look_seed + 4409)
    sites = tree_sites(world.terrain, world.built, world.buildings, rng)
    assert 40 < len(sites) <= TREE_BUDGET
    surface = world.built.surface
    for x, z in sites:
        for dx, dz in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
            assert not surface.on_deck(float(x + dx), float(z + dz))
    instances = (world.buildings or {}).get("instances") or []
    if instances:
        centres = np.array([i.center for i in instances], dtype=float)
        reach = np.array([0.5 * np.hypot(i.width, i.depth) for i in instances])
        dist, idx = cKDTree(centres).query(sites)
        assert (dist > reach[idx]).all()
    assert (sites > 0).all() and (sites[:, 0] < world.terrain.width).all() and (sites[:, 1] < world.terrain.height).all()


def test_tree_mesh_is_cheap_repeatable_and_part_of_the_world():
    world = build_world(np.random.default_rng(3), "country")
    trees = build_trees(world.terrain, world.built, world.buildings, world.look_seed)
    again = build_trees(world.terrain, world.built, world.buildings, world.look_seed)
    assert np.array_equal(trees, again)
    assert trees.shape[1] == 10 and len(trees) % 3 == 0 and np.isfinite(trees).all()
    # One static mesh, small enough to draw every frame on a weak GPU.
    assert len(trees) // 3 < 60_000
    assert len(world.road_vertices()["structures"]) >= len(trees)
    # Some variety: more than one height and colour of tree.
    assert len(np.unique(np.round(trees[:, 6:9], 2), axis=0)) > 6


def test_no_street_tree_stands_over_a_sign_or_between_it_and_the_road():
    from src.sim.roads.streetscape import SIGN_BESIDE, SIGN_SIGHT, sign_faces

    world = world_for("town")
    faces = sign_faces(world.furniture.signs)
    assert len(faces) > 20
    trees = np.array([site[1:] for site in world.sites if site[0] == "tree"])
    assert len(trees) > 50                                   # the streets still have their trees
    dx, dz = trees[:, None, 0] - faces[None, :, 0], trees[:, None, 2] - faces[None, :, 1]
    along = np.abs(dx * faces[None, :, 2] + dz * faces[None, :, 3])
    beside = np.abs(dx * faces[None, :, 3] - dz * faces[None, :, 2])
    assert not ((along < SIGN_SIGHT) & (beside < SIGN_BESIDE)).any()
    # Planted without regard to the signs, a good many would be.
    sites = []
    build_streetscape(world.terrain, world.built, world.look_seed, sites)
    blind = np.array([site[1:] for site in sites if site[0] == "tree"])
    dx, dz = blind[:, None, 0] - faces[None, :, 0], blind[:, None, 2] - faces[None, :, 1]
    hid = (np.abs(dx * faces[None, :, 2] + dz * faces[None, :, 3]) < SIGN_SIGHT) & \
          (np.abs(dx * faces[None, :, 3] - dz * faces[None, :, 2]) < SIGN_BESIDE)
    assert hid.any(axis=1).sum() >= 5


@pytest.mark.slow
def test_no_skyscrapers_outside_town():
    for template in ("country", "crossroad", "interchange"):
        world = build_world(np.random.default_rng(5), template)
        kinds = {i.kind for i in (world.buildings or {}).get("instances") or []}
        assert "skyscraper" not in kinds


# -- lane closures ----------------------------------------------------------

@pytest.mark.slow
def test_closures_are_repeatable_and_only_on_roads_with_a_spare_lane():
    found = 0
    for seed in range(1, 21):
        world = world_for("country", seed)
        assert plan_closures(world.network, world.convention) == world.network.closures
        for c in world.network.closures:
            found += 1
            edge = world.network.edges[c.edge]
            lanes = travel_lanes(edge.spec, c.direction, world.convention)
            assert len(lanes) >= 2 and any(abs(c.lane - o) < 1e-6 for o in lanes)
            lo, hi = sorted((c.start_s, c.end_s))
            assert lo - CLOSURE_TAPER > 100.0 and hi < edge.length - 100.0
            for j in world.network.junctions_on(c.edge):
                assert not lo - 150.0 < j.major_s < hi + 150.0
    assert found >= 3


@pytest.mark.slow
def test_towns_and_narrow_roads_have_no_closures():
    for seed in (2, 3, 4):
        assert world_for("town", seed).network.closures == []


def test_route_keeps_out_of_a_closed_lane():
    world, c = _with_closure()
    edge = world.network.edges[c.edge]
    lane_width = edge.spec.lane_width
    lo, hi = sorted((c.start_s - c.direction * CLOSURE_TAPER, c.end_s))
    inside = 0
    for p in world.route.points:
        s, off = edge.locate(p)
        if not lo <= s <= hi or np.hypot(*(np.array(edge.offset_point(s, off)) - p)) > 0.3:
            continue
        inside += 1
        assert abs(off * c.direction - c.lane) > 0.5 * lane_width + 0.5
    assert inside > 20


def test_route_starting_in_the_lane_that_closes_moves_over_in_time():
    # Whatever lane a drive begins in, the closure is cleared.
    world, c = _with_closure()
    edge = world.network.edges[c.edge]
    for seed in range(6):
        route = build_route(world.built, np.random.default_rng(seed), world.terrain, convention=world.convention)
        lo, hi = sorted((c.start_s - c.direction * CLOSURE_TAPER, c.end_s))
        for p in route.points:
            s, off = edge.locate(p)
            if lo <= s <= hi and np.hypot(*(np.array(edge.offset_point(s, off)) - p)) < 0.3:
                on_this_side = (off * c.direction < 0) == (c.lane < 0)
                if on_this_side:
                    assert abs(off * c.direction - c.lane) > 0.5 * edge.spec.lane_width + 0.5


def test_cones_and_barrels_stand_in_the_closed_lane_not_in_the_route():
    world, c = _with_closure()
    edge = world.network.edges[c.edge]
    marks = closure_markers(world.built, c, world.convention)
    assert {k for _, _, k in marks} == {"cone", "barrel"}
    half = 0.5 * edge.spec.lane_width
    for s, off, _ in marks:
        assert abs(off * c.direction - c.lane) <= half + 1e-6
    points = np.array([edge.offset_point(s, off) for s, off, _ in marks])
    dist, _ = cKDTree(world.route.points).query(points)
    # A car is under a metre from its centre line to its side.
    assert dist.min() > 1.3
    mesh = build_roadworks(world.built, world.convention)
    assert mesh.shape[1] == 10 and len(mesh) % 3 == 0 and np.isfinite(mesh).all()
    assert len(mesh) // 3 < 12_000


# -- exit signs -------------------------------------------------------------

def test_an_exit_is_signed_ahead_on_the_highway_and_at_the_ramp():
    world = world_for("interchange", 2)
    exits = [j for j in world.network.junctions.values() if j.kind == "ramp" and j.legs[0].end == "start"]
    assert exits
    signs = np.array([s.position for s in world.furniture.signs if s.kind == "exit"])
    for j in exits:
        highway = world.network.edges[j.major]
        d = int(j.legs[0].side * world.convention.side_sign)
        ahead = []
        for x, _, z in signs:
            s, off = highway.locate((x, z))
            if abs(off) < highway.spec.half_width + 8.0:
                ahead.append((j.major_s - s) * d)
        # One well before the exit, on the highway's own verge.
        assert any(100.0 < a < 230.0 for a in ahead)
        assert len(signs) >= 2 * len(exits)


# -- the drawn line's fast paths ---------------------------------------------

def test_line_points_match_point_by_point_sampling():
    world = world_for("crossroad")
    planner = PlannerPreviewer()
    planner.set_plan(world.plan["drive_line"], world.plan["speed_limits"], world.plan)
    fast = planner.driving_line_points(40.0, 190.0, 1.0)
    slow = [planner._line_point(40.0 + i) for i in range(len(fast))]
    assert len(fast) == 151
    assert np.allclose(fast, slow, atol=1e-9)


# -- road edges at junctions --------------------------------------------------

def _mesh(world):
    from src.sim.roads.mesh import build_network_vertices

    return build_network_vertices(world.terrain, world.built, skirt_color=(0.1, 0.5, 0.1, 1.0))


@pytest.mark.slow
@pytest.mark.parametrize("template", ["crossroad", "interchange", "town"])
def test_corner_edges_run_unbroken_from_one_road_to_the_other(template):
    from src.sim.roads.mesh import _EdgeGrid, _corner_arcs, corner_rings

    world = world_for(template)
    built = world.built
    grids = {b.edge.id: _EdgeGrid(b) for b in built.edges.values()}
    seen = 0
    for b in built.edges.values():
        spec = b.edge.spec
        for arc in _corner_arcs(built, b):
            lane, curve, kerb, verge = corner_rings(world.terrain, built, b, grids, arc)
            major, m_side = arc["major"], arc["major_side"]
            mine = grids[b.edge.id].section(arc["s_back"], [arc["side"] * spec.half_road, arc["side"] * spec.half_width])
            theirs = grids[major.edge.id].section(
                arc["s_major"], [m_side * major.edge.spec.half_road, m_side * major.edge.spec.half_width]
            )
            flat = lambda p, q: float(np.hypot(p[0] - q[0], p[2] - q[2]))
            # The curve leaves this road's lane edge and lands on the other's...
            assert flat(curve[0], mine[0]) < 0.1 and flat(curve[-1], theirs[0]) < 0.35
            # ...and the shoulder outside it starts and ends as each road's own.
            assert flat(kerb[0], mine[1]) < 0.15 and flat(kerb[-1], theirs[1]) < 0.4
            assert np.isfinite(np.vstack([lane, curve, kerb, verge])).all()
            # The shoulder never stands proud of the pavement it borders.
            assert (kerb[:, 1] <= curve[:, 1] + 1e-6).all() and (verge[:, 1] <= kerb[:, 1] + 1e-6).all()
            seen += 1
    assert seen >= 4


@pytest.mark.slow
@pytest.mark.parametrize("template", ["crossroad", "interchange"])
def test_no_shoulder_or_verge_lies_on_another_roads_lanes(template):
    world = world_for(template)
    mesh = _mesh(world)
    deck = mesh["deck"].reshape(-1, 7)
    skirt = mesh["skirt"].reshape(-1, 7)
    road = np.asarray(world.plan["road_color"][:3], dtype=float)
    shoulder = deck[np.abs(deck[:, 3:6] - road).max(axis=1) > 0.02]
    assert len(shoulder) > 100
    # Triangle centres, so a triangle merely touching a lane edge is not counted.
    centres = np.vstack([shoulder[:, :3].reshape(-1, 3, 3).mean(axis=1), skirt[:, :3].reshape(-1, 3, 3).mean(axis=1)])
    on_lane = 0
    for b in world.built.edges.values():
        edge = b.edge
        dist, idx = cKDTree(b.centers).query(centres[:, [0, 2]], distance_upper_bound=edge.spec.half_road + 2.0)
        for n in np.where(np.isfinite(dist))[0]:
            s, off = edge.locate(centres[n, [0, 2]])
            inside = abs(off) < edge.spec.half_road - 0.25 and 0.5 < s < edge.length - 0.5
            on_lane += bool(inside and abs(centres[n, 1] - b.height_at(s)) < 1.0)
    assert on_lane == 0


@pytest.mark.parametrize("template", ["country", "interchange"])
def test_verges_end_where_they_reach_the_ground(template):
    from src.sim.roads.mesh import CORNER_VERGE, VERGE_MAX

    world = world_for(template)
    mesh = _mesh(world)
    skirt = mesh["skirt"].reshape(-1, 7)
    assert len(skirt)
    # From the paving itself, not the road's nominal width: where a ramp joins, the paving
    # runs out to the ramp (its nose), and the verge is beyond that.
    deck = mesh["deck"].reshape(-1, 7)
    reach, _ = cKDTree(deck[:, [0, 2]]).query(skirt[:, [0, 2]])
    # No strip of verge lying on the ground far beyond the foot of the embankment.
    assert reach.max() < VERGE_MAX + CORNER_VERGE + 2.5


def test_town_paving_stands_clear_of_the_ground():
    from src.sim.roads.streetscape import PAVING

    world = world_for("town")
    lit, _ = build_streetscape(world.terrain, world.built, world.look_seed)
    paving = lit[(np.abs(lit[:, 6:9] - np.asarray(PAVING[:3])).max(axis=1) < 1e-4) & (lit[:, 4] > 0.9)]
    assert len(paving) > 1000
    centres = paving[:, :3].reshape(-1, 3, 3).mean(axis=1)
    inside = (
        (centres[:, 0] > 2) & (centres[:, 0] < world.terrain.width - 2)
        & (centres[:, 2] > 2) & (centres[:, 2] < world.terrain.height - 2)
    )
    centres = centres[inside]
    ground = np.array([world.terrain._height_from_grid(float(x), float(z)) for x, _, z in centres])
    buried = centres[:, 1] < ground - 0.01
    assert buried.mean() < 0.01


def test_closure_has_no_barrels_standing_across_the_lane():
    world, c = _with_closure()
    edge = world.network.edges[c.edge]
    barrels = [(s, off) for s, off, kind in closure_markers(world.built, c, world.convention) if kind == "barrel"]
    assert len(barrels) > 4
    # Barrels follow the one edge of the closed lane, all in a line.
    assert np.ptp([off for _, off in barrels]) < 1e-6
    assert edge.spec.lane_width > 2.5


@pytest.mark.slow
def test_no_signal_pole_stands_in_the_road():
    from src.sim.roads import furniture as fm

    seen = []
    real = fm.signals.build_signal_mount

    def spy(spec, base, heads, span_to=None):
        seen.append(base)
        if span_to is not None:
            seen.append(span_to)
        return real(spec, base, heads, span_to=span_to)

    spans = 0
    try:
        fm.signals.build_signal_mount = spy
        for template, seed in (("town", 2), ("town", 3), ("town", 5), ("crossroad", 4), ("interchange", 2)):
            world = world_for(template, seed)
            seen.clear()
            placed = fm.place_furniture(world.terrain, world.built, world.convention)
            spans += sum(1 for h in placed.heads if h.spec.mount == "span_wire")
            for x, y, z in seen:
                assert not world.built.surface.on_deck(float(x), float(z), float(y) + 1.0), (template, seed)
    finally:
        fm.signals.build_signal_mount = real
    assert spans > 0, "no span-wire signals among these worlds"
