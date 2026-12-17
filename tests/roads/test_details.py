"""The road's details: worn pavement, leaning sign posts, concrete walls and overhead signs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.roads.barriers import WALL_BASE, build_walls
from src.sim.roads.furniture import LEAN_DEG, post_lean
from src.sim.roads.mesh import _EdgeGrid
from src.sim.roads.streetscape import sidewalk_stretches
from src.sim.roads.surface_marks import LONG_PATCH_MAX
from src.sim.roads.world import build_world
from src.sim.signs import build as signs
from src.sim.traffic.collide import CRASH_PENALTIES, Obstacles, find_hit

_cache = {}


def world_for(template: str, seed: int):
    if (template, seed) not in _cache:
        _cache[template, seed] = build_world(np.random.default_rng(seed), template)
    return _cache[template, seed]


INTERCHANGES = [("interchange", seed) for seed in (2, 5, 9)]
OPEN_ROADS = INTERCHANGES + [("country", 1), ("country", 28), ("crossroad", 4)]


# -- pavement -----------------------------------------------------------------


def _marks(world) -> np.ndarray:
    return world.road_vertices()["marks"].reshape(-1, 7)


@pytest.mark.slow
def test_most_worlds_have_marks_on_the_pavement():
    marked = [len(_marks(world_for(*key))) > 0 for key in OPEN_ROADS + [("town", 2)]]
    assert sum(marked) >= len(marked) - 1


@pytest.mark.slow
def test_the_same_roads_get_the_same_marks():
    first = _marks(build_world(np.random.default_rng(9), "interchange"))
    again = _marks(build_world(np.random.default_rng(9), "interchange"))
    assert np.array_equal(first, again)


@pytest.mark.slow
@pytest.mark.parametrize("key", OPEN_ROADS)
def test_marks_lie_on_the_pavement_under_the_painted_lines(key):
    world = world_for(*key)
    marks = _marks(world)
    assert np.isfinite(marks).all()
    for b in world.built.edges.values():
        grid = _EdgeGrid(b)
        mine = build_surface_marks_of(world, b, grid)
        if not len(mine):
            continue
        pts = mine[::7, :3]
        located = np.array([b.edge.locate((x, z)) for x, _, z in pts])
        # Never out past the shoulder.
        assert np.abs(located[:, 1]).max() <= b.edge.spec.half_width + 0.2
        # A few millimetres above the road: above its surface, below its lines.
        road = np.array([b.surface_height(s, o) for s, o in located])
        lift = (pts[:, 1] - road)[np.isfinite(road)]
        assert np.median(lift) == pytest.approx(0.012, abs=0.01)
        assert lift.max() < 0.12


def build_surface_marks_of(world, b, grid):
    from src.sim.roads.roadworks import network_seed
    from src.sim.roads.surface_marks import road_marks

    return road_marks(world.built, b, grid, world.plan["road_color"], network_seed(world.network))


@pytest.mark.slow
def test_a_patch_can_run_a_long_way_but_no_further_than_a_quarter_mile():
    longest = 0.0
    for seed in range(1, 9):
        world = world_for("country", seed)
        b = world.built.edges[min(world.built.edges)]
        marks = build_surface_marks_of(world, b, _EdgeGrid(b))
        if not len(marks):
            continue
        # Dark, wide quads are relaid lanes; how far does one colour run unbroken?  (Two marks far
        # apart can share a colour, as two clusters of sealed cracks did on seed 7: not one patch.)
        colours, inverse = np.unique(np.round(marks[:, 3:6], 4), axis=0, return_inverse=True)
        for k in range(len(colours)):
            pts = marks[inverse.ravel() == k][::3, :3]
            stations = np.sort([b.edge.locate((x, z))[0] for x, _, z in pts[:: max(1, len(pts) // 200)]])
            for run in np.split(stations, np.flatnonzero(np.diff(stations) > 20.0) + 1):
                longest = max(longest, float(np.ptp(run)))
    assert 40.0 < longest <= LONG_PATCH_MAX + 2.0


def test_a_gravel_road_has_no_marks():
    gravel = build_world(np.random.default_rng(1), "country", road_type="gravel", buildings=False)
    assert gravel.road_vertices()["marks"].size == 0


# -- sign posts ---------------------------------------------------------------


def _leans(world) -> np.ndarray:
    out = []
    for sign in world.furniture.signs:
        if sign.overhead:
            continue
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        up = quad[2] - quad[0]
        out.append(math.degrees(math.acos(float(np.clip(up[1] / np.linalg.norm(up), -1.0, 1.0)))))
    return np.array(out)


@pytest.mark.slow
def test_town_signs_stand_straighter_than_country_signs_but_never_perfectly():
    town = _leans(world_for("town", 2))
    country = np.concatenate([_leans(world_for("crossroad", seed)) for seed in (4, 6)])
    assert len(town) > 20 and len(country) > 10
    assert (town > 0.0).mean() > 0.95
    assert town.max() < 3.0
    assert np.median(country) > 2.0 * np.median(town)
    assert country.max() < 20.0


def test_a_post_leans_the_same_way_every_time_and_keeps_its_shape():
    turn = post_lean((120.5, 44.25), LEAN_DEG["rural"])
    assert np.allclose(turn, post_lean((120.5, 44.25), LEAN_DEG["rural"]))
    assert np.allclose(turn @ turn.T, np.eye(3), atol=1e-9)
    assert np.allclose(post_lean((1.0, 2.0), 0.0), np.eye(3))


def test_a_leaning_sign_is_still_a_flat_rectangle_on_its_post():
    world = world_for("crossroad", 4)
    for sign in world.furniture.signs:
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        a, b, c, d = quad[0], quad[1], quad[2], quad[4]
        assert np.linalg.norm(b - a) == pytest.approx(sign.size[0], abs=1e-3)
        assert np.linalg.norm(c - a) == pytest.approx(sign.size[1], abs=1e-3)
        assert float((b - a) @ (c - a)) == pytest.approx(0.0, abs=1e-3)
        assert np.allclose(a + (b - a) + (c - a), d, atol=1e-3)


# -- walls --------------------------------------------------------------------


@pytest.mark.slow
def test_some_exit_ramps_are_walled_on_both_sides_nearly_to_the_stop_line():
    from src.sim.roads.junctions import approaches

    corridors = 0
    for key in INTERCHANGES + [("interchange", seed) for seed in (1, 3, 4)]:
        world = world_for(*key)
        for edge_id in {w.edge for w in world.walls if w.kind == "ramp"}:
            edge = world.network.edges[edge_id]
            end = world.network.junctions.get(edge.end_junction)
            if end is None or end.kind != "cross":
                continue                   # an on-ramp
            sides = {w.side: w for w in world.walls if w.edge == edge_id}
            assert set(sides) == {1.0, -1.0}
            line = next(a.line_s for a in approaches(world.network, end) if a.edge == edge_id)
            for wall in sides.values():
                # Stops short of the line, but not by much; and covers most of the ramp.
                assert 5.0 < line - wall.end_s < 45.0
                assert wall.end_s - wall.start_s > 0.45 * edge.length
                # Narrow: the wall's face is within a shoulder's width of the lane.
                assert wall.offset - WALL_BASE <= edge.spec.half_width + 1e-6
            corridors += 1
    assert corridors >= 2


@pytest.mark.parametrize("key", OPEN_ROADS)
def test_walls_stand_clear_of_junctions_sidewalks_buildings_and_each_other(key):
    world = world_for(*key)
    homes = np.array([b.center for b in world.buildings["instances"]], dtype=float).reshape(-1, 2)
    for wall in world.walls:
        b = world.built.edges[wall.edge]
        assert 0.0 < wall.start_s < wall.end_s < b.edge.length
        stations = np.arange(wall.start_s, wall.end_s, 3.0)
        points = b.edge.points_at(stations, wall.side * wall.offset)
        # Never on another road's pavement.
        for other in world.built.edges.values():
            if other is b:
                continue
            located = np.array([other.edge.locate(p) for p in points[::4]])
            inside = (located[:, 0] > 0.5) & (located[:, 0] < other.edge.length - 0.5)
            assert not (inside & (np.abs(located[:, 1]) < other.edge.spec.half_road)).any()
        # Never beside a sidewalk, so nobody on foot meets one.
        for side, lo, hi, _ in sidewalk_stretches(world.built, b):
            assert side != wall.side or wall.end_s <= lo or wall.start_s >= hi
        if wall.kind != "ramp" and len(homes):
            gaps = np.linalg.norm(points[:, None, :] - homes[None, :, :], axis=2)
            assert gaps.min() > 20.0
    spans = sorted((w.edge, w.side, w.start_s, w.end_s) for w in world.walls)
    for (e0, s0, _, hi), (e1, s1, lo, _) in zip(spans, spans[1:]):
        assert (e0, s0) != (e1, s1) or lo >= hi


def test_a_town_has_no_walls():
    assert world_for("town", 2).walls == []


@pytest.mark.slow
def test_the_same_roads_get_the_same_walls():
    first = build_world(np.random.default_rng(2), "interchange").walls
    assert first and first == build_world(np.random.default_rng(2), "interchange").walls


def test_a_car_that_touches_a_wall_has_crashed_into_a_wall():
    world = world_for("interchange", 2)
    obstacles = Obstacles.of(world)
    assert "wall" in CRASH_PENALTIES and obstacles.box_kind.count("wall") == len(world.wall_boxes) + len(world.parapet_boxes) \
        and len(world.wall_boxes) > 0
    wall = next(w for w in world.walls if w.kind == "ramp")
    b = world.built.edges[wall.edge]
    s = 0.5 * (wall.start_s + wall.end_s)
    yaw = math.atan2(*b.edge.direction_at(s))

    def hit(offset):
        x, z = b.edge.offset_point(s, offset)
        y = b.height_at(s)
        return find_hit((x, y + 0.7, z), (10.0, 0.0, 0.0), yaw, 2.3, 0.95, y + 0.15, 1.45, obstacles)

    # In the lane: nothing.  Over at the wall: a crash, and into a wall.
    assert hit(0.0) is None
    struck = hit(wall.side * (wall.offset - 0.6))
    assert struck is not None and struck.kind == "wall"


def test_a_wall_is_a_solid_run_of_barrier_with_sloped_ends():
    world = world_for("interchange", 2)
    wall = next(w for w in world.walls if w.kind == "side")
    mesh, boxes = build_walls(world.built, [wall])
    assert np.isfinite(mesh).all() and len(mesh) % 3 == 0
    b = world.built.edges[wall.edge]
    tops = []
    for s in (wall.start_s + 0.2, 0.5 * (wall.start_s + wall.end_s), wall.end_s - 0.2):
        x, z = b.edge.offset_point(s, wall.side * wall.offset)
        near = np.hypot(mesh[:, 0] - x, mesh[:, 2] - z) < 1.6
        tops.append(float(mesh[near, 1].max() - b.surface_height(s, wall.side * b.edge.spec.half_width)))
    assert tops[1] == pytest.approx(wall.height, abs=0.25)
    assert tops[0] < 0.75 * tops[1] and tops[2] < 0.75 * tops[1]
    # The boxes cover it end to end.
    assert boxes[:, 3].sum() * 2.0 >= wall.end_s - wall.start_s - 1.0
    # Normals are unit length.
    assert np.allclose(np.linalg.norm(mesh[:, 3:6], axis=1), 1.0, atol=1e-4)


# -- overhead signs -----------------------------------------------------------


def _overhead(world):
    return [s for s in world.furniture.signs if s.overhead]


@pytest.mark.slow
@pytest.mark.parametrize("key", INTERCHANGES)
def test_a_freeway_has_overhead_signs_high_over_its_lanes(key):
    world = world_for(*key)
    highway = next(b for b in world.built.edges.values() if b.edge.spec.road_class == "highway")
    found = _overhead(world)
    assert found
    for sign in found:
        assert sign.kind.startswith("overhead_")
        s, offset = highway.edge.locate((sign.position[0], sign.position[2]))
        # Over the road, and high enough for a lorry to pass under.
        assert abs(offset) < highway.edge.spec.half_width
        bottom = sign.position[1] - 0.5 * sign.size[1]
        assert bottom - highway.height_at(s) > 5.0
        # Faces the traffic in the lanes it hangs over.
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        right = quad[1] - quad[0]
        travel = np.array([-right[2], right[0]])
        direction = 1.0 if float(travel @ highway.edge.direction_at(s)) > 0.0 else -1.0
        assert direction * offset * world.convention.side_sign > 0.0


@pytest.mark.slow
def test_an_exit_has_an_overhead_exit_sign_before_it_on_its_own_side():
    seen = 0
    for key in INTERCHANGES + [("interchange", seed) for seed in (1, 3, 4)]:
        world = world_for(*key)
        highway = next(b for b in world.built.edges.values() if b.edge.spec.road_class == "highway")
        exits = [s for s in _overhead(world) if s.kind == "overhead_exit"]
        for junction in world.network.junctions.values():
            if junction.kind != "ramp" or junction.legs[0].end != "start":
                continue
            d = int(junction.legs[0].side * world.convention.side_sign)
            ahead = [(junction.major_s - highway.edge.locate((s.position[0], s.position[2]))[0]) * d for s in exits]
            seen += any(150.0 < gap < 400.0 for gap in ahead)
    assert seen >= 4


@pytest.mark.slow
def test_gantries_come_in_more_than_one_shape_and_their_posts_are_solid_and_off_the_road():
    posts_per_gantry = set()
    for key in INTERCHANGES + [("country", 28), ("country", 1)]:
        world = world_for(*key)
        signs_here = _overhead(world)
        if not signs_here:
            continue
        highway = next(b for b in world.built.edges.values() if b.edge.spec.road_class == "highway")
        stations = sorted({round(highway.edge.locate((s.position[0], s.position[2]))[0] / 25.0) for s in signs_here})
        poles = np.array(world.furniture.poles, dtype=float).reshape(-1, 3)
        for station in stations:
            located = np.array([highway.edge.locate((x, z)) for x, _, z in poles])
            mine = located[np.abs(located[:, 0] - station * 25.0) < 30.0]
            mine = mine[np.abs(mine[:, 1]) > highway.edge.spec.half_width + 1.0]
            posts_per_gantry.add(len(mine))
            for _, offset in mine:
                assert abs(offset) < highway.edge.spec.half_width + 4.0
    # A cantilever stands on one post, a span on two.
    assert {1, 2} <= posts_per_gantry


def test_nothing_lies_flat_just_behind_the_face_of_an_overhead_sign():
    """Two flat things a few centimetres apart flicker through each other from a few hundred metres off."""
    checked = 0
    for key in INTERCHANGES:
        world = world_for(*key)
        steel = np.asarray(world.furniture.signal_static, dtype=float)[:, :3].reshape(-1, 3, 3)
        for sign in _overhead(world):
            corners = np.asarray(sign.verts, dtype=float).reshape(-1, 5)[:, :3]
            right, up = corners[1] - corners[0], corners[2] - corners[0]
            width, height = np.linalg.norm(right), np.linalg.norm(up)
            right, up = right / width, up / height
            normal = np.cross(right, up)
            rel = steel - np.asarray(sign.position, dtype=float)
            flat = np.abs(rel @ normal).max(axis=1) < 0.06
            near = flat & (np.abs(rel @ right).min(axis=1) < 0.5 * width) & (np.abs(rel @ up).min(axis=1) < 0.5 * height)
            # Points all over the face: none has such a triangle right behind (or in front of) it.
            u, v = np.meshgrid(np.linspace(-0.46, 0.46, 13) * width, np.linspace(-0.46, 0.46, 9) * height)
            points = np.column_stack([u.ravel(), v.ravel()])
            for tri in rel[near]:
                a, b, c = (np.array([p @ right, p @ up]) for p in tri)
                cross = lambda o, e: (e[0] - o[0]) * (points[:, 1] - o[1]) - (e[1] - o[1]) * (points[:, 0] - o[0])
                d0, d1, d2 = cross(a, b), cross(b, c), cross(c, a)
                inside = ((d0 >= 0) & (d1 >= 0) & (d2 >= 0)) | ((d0 <= 0) & (d1 <= 0) & (d2 <= 0))
                assert not inside.any(), f"{sign.kind} at {sign.position}: something lies flat against its face"
            checked += 1
    assert checked


def test_overhead_signs_are_not_posts_to_run_into():
    world = world_for("interchange", 2)
    obstacles = Obstacles.of(world)
    for sign in _overhead(world):
        gaps = np.hypot(obstacles.post[:, 0] - sign.position[0], obstacles.post[:, 1] - sign.position[2])
        assert not ((gaps < 0.5) & (np.array(obstacles.post_kind) == "sign")).any()


@pytest.mark.slow
def test_no_overhead_signs_in_town_or_on_small_roads():
    assert not _overhead(world_for("town", 2))
    assert not _overhead(world_for("crossroad", 4))


@pytest.mark.parametrize("kind", ["overhead_guide", "overhead_exit", "overhead_distance"])
def test_overhead_faces_draw_and_stay_clean(kind):
    for seed in range(6):
        text = signs.overhead_text(kind, seed, lanes=3, exit_only=bool(seed % 2))
        assert text == signs.overhead_text(kind, seed, lanes=3, exit_only=bool(seed % 2))
        image = signs.generate_sign(kind, seed=seed, text=text)
        width, height = signs.sign_size_m(kind, seed)
        assert image.size[0] / image.size[1] == pytest.approx(width / height, rel=1e-6)
        assert width > 3.0
        # Mostly green, and never sprayed.
        pixels = np.asarray(image.convert("RGB"), dtype=float)
        assert (pixels[..., 1] > pixels[..., 0] + 15).mean() > 0.35
        assert signs.sign_wear(kind, seed) <= 0.6


@pytest.mark.parametrize("template, seed", INTERCHANGES)
def test_a_highway_bends_no_tighter_than_its_speed_can_hold(template, seed):
    from src.sim.roads.templates import _min_radius

    world = world_for(template, seed)
    highway = next(b.edge for b in world.built.edges.values() if b.edge.spec.road_class == "highway")
    line = np.array([highway.point_at(float(s)) for s in np.arange(0.0, highway.length, 10.0)])
    # The limit, held round every bend at 2 m/s^2 sideways (what the car plans for).
    assert _min_radius(line) > 0.9 * (highway.spec.speed_mph * 0.44704) ** 2 / 2.0
