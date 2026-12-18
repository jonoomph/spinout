"""Whole worlds: every layout builds, joins up and can be driven."""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.sim.roads.assemble import CLEARANCE, NetworkSurface, _segment_crossing
from src.sim.roads.conventions import UK
from src.sim.roads.junctions import approaches
from src.sim.roads.route import build_route, travel_lanes
from src.sim.roads.templates import TEMPLATES
from src.sim.roads.world import build_world

SEEDS = {"country": 28, "crossroad": 4, "interchange": 6, "town": 2}
_cache: dict = {}


def world_for(template: str, seed: int | None = None):
    key = (template, SEEDS[template] if seed is None else seed)
    if key not in _cache:
        _cache[key] = build_world(np.random.default_rng(key[1]), template, buildings=False)
    return _cache[key]


def _surface_along(world, step: float = 0.25):
    route = world.route
    s = np.arange(0.0, route.length, step)
    x = np.interp(s, route.s, route.points[:, 0])
    z = np.interp(s, route.s, route.points[:, 1])
    hint = np.interp(s, route.s, route.height) + 1.0
    hits = [world.built.surface.query(a, b, False, None, c) for a, b, c in zip(x, z, hint)]
    return s, hits


@pytest.mark.slow
@pytest.mark.parametrize("template", TEMPLATES)
def test_same_seed_gives_the_same_world(template):
    a = build_world(np.random.default_rng(11), template, buildings=False)
    b = build_world(np.random.default_rng(11), template, buildings=False)
    assert np.array_equal(a.terrain.heights, b.terrain.heights)
    assert np.array_equal(a.route.points, b.route.points)
    assert [s["s"] for s in a.route.stops] == [s["s"] for s in b.route.stops]
    assert [(s.kind, s.seed, s.text) for s in a.furniture.signs] == [
        (s.kind, s.seed, s.text) for s in b.furniture.signs
    ]
    c = build_world(np.random.default_rng(12), template, buildings=False)
    assert not np.array_equal(a.terrain.heights, c.terrain.heights)


@pytest.mark.parametrize("template", TEMPLATES)
def test_route_stays_on_pavement_and_the_surface_is_continuous(template):
    world = world_for(template)
    s, hits = _surface_along(world)
    assert all(hit is not None and hit[1] for hit in hits), "the driving line left the pavement"
    height = np.array([hit[0] for hit in hits])
    # No kerb-like steps anywhere along the drive, junctions and ramps included.
    assert np.abs(np.diff(height)).max() < 0.07
    grade = np.diff(height) / np.diff(s)
    assert np.abs(grade).max() < 0.26


@pytest.mark.parametrize("template", TEMPLATES)
def test_route_can_be_steered(template):
    route = world_for(template).route
    d = np.diff(route.points, axis=0)
    seg = np.linalg.norm(d, axis=1)
    assert seg.min() > 0.04 and seg.max() < 1.6
    heading = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    # Averaged over a car length, no bend is tighter than a car can turn.
    window = 4
    turn = np.abs(heading[window:] - heading[:-window])
    length = np.convolve(seg, np.ones(window), mode="valid")[: len(turn)]
    assert (length / np.maximum(turn, 1e-9)).min() > 6.5


@pytest.mark.parametrize("template", ["crossroad", "interchange", "town"])
def test_stops_are_in_order_and_before_their_junction(template):
    world = world_for(template)
    route = world.route
    stops = route.stops
    assert stops[-1]["kind"] == "end"
    stations = [stop["s"] for stop in stops]
    assert stations == sorted(stations)
    assert all(0.0 < s <= route.length for s in stations)
    for stop in stops[:-1]:
        assert stop["kind"] in ("stop_sign", "signal")
        _, jid, edge_id, direction = stop["ref"]
        junction = world.network.junctions[jid]
        approach = next(
            a for a in approaches(world.network, junction) if a.edge == edge_id and a.direction == direction
        )
        # The route point at the stop lies on that approach's stop line.
        i = int(np.argmin(np.abs(route.s - stop["s"])))
        s_edge, _ = world.network.edges[edge_id].locate(route.points[i])
        assert s_edge == pytest.approx(approach.line_s, abs=1.0)
        if stop["kind"] == "signal":
            assert stop["state_fn"](0.0) in ("green", "yellow", "red")


def test_side_roads_meet_the_through_road_at_its_height():
    world = world_for("crossroad")
    checked = 0
    for junction in world.network.junctions.values():
        major = world.built.edges[junction.major]
        for leg in junction.legs:
            b = world.built.edges[leg.edge]
            tip = 0.0 if leg.end == "start" else b.edge.length
            for offset in (-b.edge.spec.half_road, 0.0, b.edge.spec.half_road):
                x, z = b.edge.offset_point(tip, offset)
                mine = b.surface.sample(x, z, False)[0]
                theirs = float(major.plane_heights([(x, z)])[0])
                assert mine == pytest.approx(theirs, abs=0.02)
                checked += 1
    assert checked >= 3


def test_bridge_clears_the_road_below_and_wheels_find_their_own_level():
    world = world_for("interchange")
    upper_id, lower_id = world.network.crossings[0]
    upper, lower = world.built.edges[upper_id], world.built.edges[lower_id]
    i, t, j, u = _segment_crossing(upper.centers, lower.centers)
    s_up = upper.s[i] + t * (upper.s[i + 1] - upper.s[i])
    s_lo = lower.s[j] + u * (lower.s[j + 1] - lower.s[j])
    gap = upper.height_at(s_up) - lower.height_at(s_lo)
    assert gap > CLEARANCE
    assert any(sp.kind == "bridge" and sp.start_s < s_up < sp.end_s for sp in upper.edge.spans)
    x, z = upper.edge.point_at(s_up)
    surface = world.built.surface
    top = surface.height_at(x, z, False, y=upper.height_at(s_up) + 0.4)
    bottom = surface.height_at(x, z, False, y=lower.height_at(s_lo) + 0.4)
    assert top - bottom == pytest.approx(gap, abs=0.3)
    # With no height given, the road on the ground answers.
    assert surface.height_at(x, z, False) == pytest.approx(bottom)
    # The terrain query passes the hint through.
    assert world.terrain.get_height(x, z, y=upper.height_at(s_up) + 0.4) == pytest.approx(top, abs=0.05)
    # Beside the bridge deck there is nothing to stand on at deck level.
    side = upper.edge.offset_point(s_up - 12.0, upper.edge.spec.half_width + 2.5)
    below = surface.query(side[0], side[1], False, None, upper.height_at(s_up) + 0.4)
    assert below is None or below[0] < upper.height_at(s_up) - 2.0


def test_ground_is_not_raised_onto_the_road_under_a_bridge():
    world = world_for("interchange")
    upper_id, lower_id = world.network.crossings[0]
    lower = world.built.edges[lower_id]
    terrain = world.terrain
    for k in range(0, len(lower.s), 5):
        x, z = lower.centers[k]
        if not (5.0 < x < terrain.width - 5.0 and 5.0 < z < terrain.height - 5.0) or lower.span_code[k]:
            continue
        assert terrain._height_from_grid(x, z) <= lower.surface_y[k] + 0.05


def test_tunnel_and_bridge_spans_in_a_ridge_world():
    world = world_for("country")
    kinds = [span.kind for edge in world.network.edges.values() for span in edge.spans]
    assert "tunnel" in kinds and "bridge" in kinds
    b = next(iter(world.built.edges.values()))
    tunnel = next(span for span in b.edge.spans if span.kind == "tunnel")
    mid = 0.5 * (tunnel.start_s + tunnel.end_s)
    x, z = b.edge.point_at(mid)
    # The hill is left standing over the tunnel, and the mouth is cut open.
    assert world.terrain._height_from_grid(x, z) > b.height_at(mid) + 5.0
    assert world.terrain.hole_mask is not None and world.terrain.hole_mask.any()
    cells = world.terrain.hole_mask.sum() * world.terrain.cell_size_x * world.terrain.cell_size_z
    assert cells < 4.0 * (tunnel.end_s - tunnel.start_s) * b.edge.spec.half_width
    # Inside, the floor runs wall to wall.
    wall = b.edge.offset_point(mid, b.edge.spec.half_width + 0.2)
    assert b.surface.sample(wall[0], wall[1], False) is not None


@pytest.mark.slow
@pytest.mark.parametrize("template", TEMPLATES)
def test_meshes_are_well_formed(template):
    world = world_for(template)
    meshes = world.road_vertices()
    for name, width in (("deck", 7), ("skirt", 7), ("lines", 7), ("relief", 10), ("structures", 10)):
        data = meshes[name]
        assert data.dtype == np.float32
        assert data.size % (3 * width) == 0, name
        assert np.isfinite(data).all(), name
    assert meshes["deck"].size > 0 and meshes["lines"].size > 0
    deck = meshes["deck"].reshape(-1, 7)
    assert deck[:, 0].min() > -30.0 and deck[:, 0].max() < world.terrain.width + 30.0


def test_junction_paint_matches_the_controls():
    world = world_for("town")
    from src.sim.roads.mesh import junction_paint

    paint = junction_paint(world.built).reshape(-1, 6, 7)
    stop_lines = sum(
        1 for j in world.network.junctions.values() for a in approaches(world.network, j) if a.control
    )
    assert stop_lines > 10
    # Every stop line is at least one quad; crosswalk bars add many more.
    assert len(paint) > stop_lines
    assert (paint[..., 3:6] > 0.9).all() and np.allclose(paint[..., 6], 1.0)   # new white paint


def test_signs_and_signals_follow_the_junction_controls():
    world = world_for("town")
    network, furniture = world.network, world.furniture
    stop_approaches = sum(
        1 for j in network.junctions.values() for a in approaches(network, j) if a.control == "stop_sign"
    )
    signal_approaches = sum(
        1 for j in network.junctions.values() for a in approaches(network, j) if a.control == "signal"
    )
    stops = [s for s in furniture.signs if s.kind in ("stop", "stop_all_way")]
    assert len(stops) == stop_approaches
    assert len(furniture.heads) == signal_approaches > 0
    # Signs stand beside the road, not on it.
    for sign in furniture.signs:
        x, _, z = sign.position
        assert not world.built.surface.on_deck(x, z)
    # At any moment the lamps lit at a junction agree with its program.
    for t in (0.0, 7.5, 19.0, 33.3):
        lit = furniture.lit_lamps(t)
        assert len(lit) == len(furniture.heads)
        for head in furniture.heads:
            state = furniture.programs[head.junction].state(head.group, t)
            names = {name for pos, name in lit if pos in {tuple(l["center"]) for l in head.lamps}}
            assert names == {state}
        verts = furniture.lamp_vertices(t)
        assert verts.shape[1] == 7 and len(verts) % 3 == 0


def test_interchange_offers_an_exit_and_a_way_back_on():
    world = world_for("interchange")
    seen = set()
    for seed in range(30):
        route = build_route(world.built, np.random.default_rng(seed), world.terrain, start=(0, 1))
        kinds = [m["kind"] for m in route.maneuvers]
        seen.update(kinds)
        if "exit" in kinds:
            # Leaving the highway always ends at the ramp's junction with the cross road.
            assert any(stop["kind"] in ("stop_sign", "signal") for stop in route.stops)
    assert {"exit", "merge"} <= seen


def test_left_hand_traffic_mirrors_the_driving_line():
    world = world_for("crossroad")
    edge = world.network.edges[0]
    right = build_route(world.built, np.random.default_rng(3), world.terrain, start=(0, 1))
    left = build_route(world.built, np.random.default_rng(3), world.terrain, start=(0, 1), convention=UK)
    _, off_right = edge.locate(right.points[20])
    _, off_left = edge.locate(left.points[20])
    assert off_right <= 1e-6 <= off_left or edge.spec.lanes == 1
    assert travel_lanes(edge.spec, 1, UK)[-1] >= 0.0


@pytest.mark.slow
@pytest.mark.parametrize("template", TEMPLATES)
def test_worlds_build_quickly(template):
    start = time.perf_counter()
    world = build_world(np.random.default_rng(5), template, buildings=False)
    world.road_vertices()
    # Generous for a loaded machine; a typical build is well under two seconds.
    assert time.perf_counter() - start < 12.0


def test_network_surface_prefers_pavement_over_a_neighbouring_verge():
    class Part:
        def __init__(self, height, deck, x0, x1):
            self.height, self.deck, self.x0, self.x1 = height, deck, x0, x1
            self._centers = np.array([[0.5 * (x0 + x1), 0.0]])
            self._outer_limit = 0.5 * (x1 - x0)

        def sample(self, x, z, include_features=True, tyre=None):
            return (self.height, self.deck) if self.x0 <= x <= self.x1 else None

    surface = NetworkSurface([Part(1.0, False, 0.0, 10.0), Part(1.2, True, 5.0, 15.0), Part(9.0, True, 0.0, 15.0)])
    assert surface.query(2.0, 0.0, y=1.5)[:2] == (1.0, False)
    assert surface.query(7.0, 0.0, y=1.5)[:2] == (1.2, True)       # deck beats verge
    assert surface.query(7.0, 0.0, y=9.4)[:2] == (9.0, True)       # the level the caller is on
    assert surface.query(7.0, 0.0)[0] == pytest.approx(1.2)        # no hint: the ground level
    assert surface.query(40.0, 0.0) is None


@pytest.mark.parametrize("template", ["country", "interchange"])
def test_route_turns_evenly_from_point_to_point(template):
    # A lane sampled from a polyline road turns in fits and starts; a
    # controller reading curvature from three points then sees noise.
    route = world_for(template).route
    d = np.diff(route.points, axis=0)
    seg = np.linalg.norm(d, axis=1)
    turn = np.diff(np.unwrap(np.arctan2(d[:, 0], d[:, 1]))) / seg[1:]
    mean = np.convolve(turn, np.ones(9) / 9.0, mode="same")
    open_road = (np.abs(mean) < 0.02)[1:]
    # Nearly everywhere, one point turns as much as the next.
    assert np.percentile(np.abs(np.diff(turn))[open_road], 95) < 0.001


@pytest.mark.slow
@pytest.mark.parametrize("template", ["crossroad", "interchange", "town"])
def test_lane_changes_only_happen_for_a_reason(template):
    for seed in range(6):
        route = world_for(template, seed).route
        for change in route.lane_changes:
            # Into the lane for a turn or an exit, or out of a lane shut ahead:
            # never a move a camera could not explain.
            assert change["reason"] in ("turn", "exit", "closure"), (seed, change)
            assert change["side"] in ("left", "right") and change["end_s"] > change["s"]


@pytest.mark.slow
@pytest.mark.parametrize("template", ["crossroad", "interchange", "town"])
def test_route_intent_names_the_maneuver_ahead(template):
    seen = set()
    for seed in range(4):
        route = world_for(template, seed).route
        for maneuver in route.maneuvers:
            if maneuver["kind"] not in ("left", "right"):
                continue
            assert maneuver["end_s"] > maneuver["s"]
            # Through the turn itself, the intent is that turn.
            name, distance = route.intent_at(0.5 * (maneuver["s"] + maneuver["end_s"]))
            assert name == "turn_" + maneuver["kind"] and distance == 0.0, (seed, maneuver)
            seen.add(name)
        for maneuver in route.maneuvers:
            if maneuver["kind"] in ("exit", "merge"):
                name, _ = route.intent_at(maneuver["s"] + 1.0)
                assert name == "keep_" + maneuver["side"]
                seen.add(name)
        # Past every maneuver there is nothing left to do.
        assert route.intent_at(route.length + 1.0)[0] == "none"
    assert seen


@pytest.mark.slow
def test_exits_keep_to_the_kerb_side_in_either_convention():
    for convention, kerb in ((None, "right"), (UK, "left")):
        found = False
        for seed in range(6):
            world = world_for("interchange", seed) if convention is None else build_world(
                np.random.default_rng(seed), "interchange", convention=convention, buildings=False)
            for maneuver in world.route.maneuvers:
                if maneuver["kind"] == "exit":
                    assert maneuver["side"] == kerb
                    found = True
        assert found, convention


@pytest.mark.slow
def test_passing_lane_is_known_along_the_route():
    seen_one = False
    for template in ("crossroad", "interchange", "country", "town"):
        for seed in range(3):
            route = world_for(template, seed).route
            assert route.pass_shift.shape == route.s.shape
            on = route.pass_shift != 0.0
            # Where traffic keeps right, the passing lane is a lane width to the left.
            assert np.all(route.pass_shift[on] > 2.4) and np.all(route.pass_shift[on] < 4.5)
            seen_one |= bool(on.any())
            # Never through a junction turn.
            for maneuver in route.maneuvers:
                if maneuver["kind"] in ("left", "right"):
                    inside = (route.s > maneuver["s"] + 1.0) & (route.s < maneuver["end_s"] - 1.0)
                    assert not on[inside].any(), (template, seed, maneuver)
    assert seen_one


def test_a_paved_corner_is_road_all_the_way_round():
    # The rounded corner of a junction is paved, and a wheel finds it so, right out to
    # where it meets the through road (further from the side road than its own verge).
    world = world_for("town")
    net, surface = world.network, world.built.surface
    checked = 0
    for junction in net.junctions.values():
        if junction.kind != "cross":
            continue
        major, r = net.edges[junction.major], junction.corner_radius
        for leg in junction.legs:
            edge = net.edges[leg.edge]
            tip = np.asarray(edge.point_at(0.0 if leg.end == "start" else edge.length))
            s_major, _ = major.locate(tip)
            centre = np.asarray(major.point_at(s_major))
            along = np.asarray(major.point_at(s_major + 1.0)) - centre
            along /= np.linalg.norm(along)
            out = (tip - centre) / np.linalg.norm(tip - centre)
            for sign in (1.0, -1.0):
                for x in np.arange(0.5, r - 0.5, 0.5):               # metres short of the side road's edge
                    wide = r - np.sqrt(r * r - (r - x) ** 2)             # the corner's width there
                    for beyond in np.arange(0.1, wide - 0.1, 0.2):
                        p = centre + sign * along * (edge.spec.half_road + x) + out * (major.spec.half_road + beyond)
                        hit = surface.query(float(p[0]), float(p[1]), False, None, None)
                        assert hit is not None and hit[1], (junction.id, x, beyond)
                        checked += 1
    assert checked > 200


def test_a_turn_is_one_steady_arc_inside_the_corner_of_its_lanes():
    from src.sim.roads.route import _eased_turn

    p0, d0 = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    for p1, d1 in ((np.array([9.0, 9.0]), np.array([1.0, 0.0])), (np.array([-13.0, 12.0]), np.array([-1.0, 0.0])),
                   (np.array([8.0, 12.0]), np.array([0.8, 0.6]))):
        line = _eased_turn(p0, d0, p1, d1)
        assert np.allclose(line[0], p0) and np.allclose(line[-1], p1, atol=1e-6)
        step = np.diff(line, axis=0)
        heading = np.unwrap(np.arctan2(step[:, 0], step[:, 1]))
        bend = np.diff(heading)
        assert (bend * np.sign(bend.sum()) > -1e-6).all()                          # always the one way: no swing out first
        assert abs(heading[0]) < 0.02 and abs(heading[-1] - np.arctan2(d1[0], d1[1])) < 0.02
        # Never outside either lane's line: not wide on the way in, nor on the way out.
        side = np.sign(d0[0] * d1[1] - d0[1] * d1[0])
        assert (side * (line[:, 0] * d0[1] - line[:, 1] * d0[0]) < 0.01).all()
        rel = line - p1
        assert (side * (rel[:, 0] * d1[1] - rel[:, 1] * d1[0]) < 0.01).all()
        radius = np.linalg.norm(step, axis=1)[1:] / np.maximum(np.abs(bend), 1e-9)
        assert radius.min() > 6.0


@pytest.mark.slow
def test_a_town_turn_keeps_to_its_lane_and_off_the_corner():
    # Round a town corner the line stays between its lanes' lines (it does not swing out
    # into the oncoming lane), and no nearer the corner's edge than a car needs.
    for seed in (2, 5):
        world = world_for("town", seed)
        route, net, surface = world.route, world.network, world.built.surface
        turns = [m for m in route.maneuvers if m["kind"] == "right"]
        assert turns
        for turn in turns:
            near = (route.s > turn["s"] - 12.0) & (route.s < turn.get("end_s", turn["s"] + 20.0) + 12.0)
            pts = route.points[near]
            step = np.gradient(pts, axis=0)
            step /= np.linalg.norm(step, axis=1, keepdims=True)
            for (x, z), (tx, tz) in zip(pts, step):
                # From the centre line of the road it is on, where it is on one.
                for edge in net.edges.values():
                    s, off = edge.locate((x, z))
                    if not 1.0 < s < edge.length - 1.0 or abs(off) > edge.spec.half_road:
                        continue
                    a, b = np.asarray(edge.point_at(s - 0.5)), np.asarray(edge.point_at(s + 0.5))
                    if abs((b - a) @ np.array([tx, tz])) > 0.97:
                        assert abs(off) > 0.92 + 0.3, (seed, turn["s"])             # the car's side clear of the centre line
                # Towards the corner: road for as far as the inside wheels reach.
                for reach in (0.7, 1.35):
                    hit = surface.query(float(x - tz * -reach), float(z + tx * -reach), False, None, None)
                    assert hit is not None and hit[1], (seed, turn["s"], reach)


@pytest.mark.parametrize("template", ["town", "country"])
def test_stay_in_lane_keeps_generated_road_and_straight_junctions(template):
    world = build_world(np.random.default_rng(2), template, stay_in_lane=True, buildings=False)
    assert world.route.length > 100
    assert not world.network.closures
    assert not world.route.lane_changes
    assert all(m["kind"] == "straight" for m in world.route.maneuvers)
    if template == "town":
        assert world.route.maneuvers
        assert world.route.stops
