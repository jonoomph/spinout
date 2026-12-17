"""Dirt and gravel trails, snow on the roads, and ice (``roads/trails.py``, ``roads/snow.py``)."""

import numpy as np
import pytest

from src.sim.environment import ROAD_TYPES, TERRAIN_TYPES, road_grip
from src.sim.roads import snow as snowmod
from src.sim.roads.mesh import build_network_vertices
from src.sim.roads.trails import TRACK_HALF, track_offsets
from src.sim.roads.world import build_world
from src.sim.speed_plan import ComfortLimits, solve_profile

_cache = {}


def world(road_type="asphalt", template=None, seed=3, ground="grass", frozen=None):
    key = (road_type, template, seed, ground, frozen)
    if key not in _cache:
        t = TERRAIN_TYPES[ground]
        _cache[key] = build_world(
            np.random.default_rng(seed), template, road_type=road_type, road_friction=road_grip(road_type, "dry"),
            road_color=ROAD_TYPES[road_type]["color"], skirt_color=t["color"], terrain_type=ground, color=t["color"],
            friction=t["friction"], buildings=False, frozen=frozen,
        )
    return _cache[key]


def layers(w):
    return {k: (v.reshape(-1, 10 if k in ("relief", "structures") else 7)) for k, v in w.road_vertices().items()}


# -- grip ------------------------------------------------------------------


def test_trails_have_less_grip_than_paved_roads_and_dirt_turns_to_mud_when_wet():
    for trail in ("dirt_trail", "gravel_trail"):
        for weather in ("dry", "wet"):
            assert road_grip(trail, weather) < road_grip("asphalt", weather) or weather == "wet"
        assert road_grip(trail, "dry") < road_grip("gravel", "dry")
    # Loose gravel is poor wet or dry; earth is better dry and worse wet.
    assert road_grip("dirt_trail", "dry") > road_grip("gravel_trail", "dry")
    assert road_grip("dirt_trail", "wet") < road_grip("gravel_trail", "wet")
    assert road_grip("gravel_trail", "wet") / road_grip("gravel_trail", "dry") > 0.85


# -- trails ----------------------------------------------------------------


@pytest.mark.parametrize("trail", ["dirt_trail", "gravel_trail"])
def test_a_trail_is_one_lane_down_a_country_road_with_no_paint(trail):
    w = world(trail)
    assert w.network.template == "country" and not w.network.junctions
    for e in w.network.edges.values():
        assert e.spec.lanes == 1 and e.spec.one_way and e.spec.sidewalk == 0.0
        assert e.spec.speed_mph <= 25
    m = layers(w)
    assert len(m["lines"]) == 0 and len(m["marks"]) == 0 and len(m["edging"]) == 0
    assert len(m["treads"])
    # Nothing is paved: the deck is the ground's own colour.
    assert np.allclose(m["deck"][:, 3:6], TERRAIN_TYPES["grass"]["color"][:3])
    assert w.walls == [] and w.network.closures == []
    assert np.allclose(w.terrain.road_friction[w.terrain.road_friction > 0], road_grip(trail, "dry"))


def test_a_trails_tracks_are_a_cars_track_apart_where_the_driving_line_runs():
    w = world("dirt_trail")
    b = w.built.edges[min(w.built.edges)]
    assert np.allclose(track_offsets(b.edge.spec), [-TRACK_HALF, TRACK_HALF])
    assert 1.5 < 2 * TRACK_HALF < 1.76                      # the cars' tracks: 1.53 to 1.75 m
    # The driving line runs down the middle, between the tracks.
    offs = np.array([b.edge.locate(p)[1] for p in w.route.points[100:-100:50]])
    assert np.abs(offs).max() < 0.15
    # The tracks (first noise pattern, whole in the middle) lie about those offsets.
    treads = layers(w)["treads"]
    solid = treads[(treads[:, 6] < 1.5) & (treads[:, 6] > 0.9)]
    picks = solid[np.random.default_rng(0).choice(len(solid), 300, replace=False)]
    across = np.array([b.edge.locate((p[0], p[2]))[1] for p in picks])
    assert np.all(np.abs(np.abs(across) - TRACK_HALF) < 0.4)
    # Worn ground (the second pattern) lies between and beside them.
    assert (treads[:, 6] >= 2.0).any()


def test_trails_are_drawn_only_some_of_the_time_and_never_through_a_town():
    from src.sim.environment import Environment

    picks = []
    for seed in range(60):
        env = Environment.__new__(Environment)
        env.cfg = {"seed": seed}
        picks.append(env._choose_trail("asphalt", None, None))
    share = np.mean([p != "asphalt" for p in picks])
    assert 0.03 < share < 0.25
    env.cfg = {"seed": 1, "road_type": "dirt_trail"}
    assert env._choose_trail("asphalt", "town", None) == "asphalt"
    assert env._choose_trail("asphalt", None, None) == "dirt_trail"
    env.cfg = {"seed": next(i for i, p in enumerate(picks) if p != "asphalt"), "trails": False}
    assert env._choose_trail("asphalt", None, None) == "asphalt"


# -- snow ------------------------------------------------------------------


def test_snowy_ground_puts_snow_on_every_road_and_none_elsewhere():
    assert world("asphalt", "crossroad").snow is None
    w = world("asphalt", "crossroad", ground="snow", frozen=False)
    assert set(w.snow) == set(w.built.edges)
    m = layers(w)
    assert len(m["snow"]) and len(m["ice"]) == 0
    assert (m["snow"][:, 6] >= 2.0).any()                      # the snow, on the second pattern


def test_snow_is_drawn_over_the_paint():
    from src.sim.environment import LINES_RANK, SNOW_RANK

    from src.sim.roads.plan import LINE_EPS

    assert SNOW_RANK > LINES_RANK and snowmod.SNOW_LIFT > LINE_EPS


@pytest.mark.parametrize("kind", ["plowed", "packed", "fresh", "bare"])
def test_tracks_are_worn_through_the_snow_where_the_wheels_run(kind):
    snowmod.OVERRIDE = kind
    try:
        w = build_world(np.random.default_rng(8), "country", terrain_type="snow", buildings=False, frozen=False)
    finally:
        snowmod.OVERRIDE = None
    road = w.snow[min(w.snow)]
    assert road.kind == kind
    b = w.built.edges[min(w.built.edges)]
    s = b.s[(b.s > 50) & (b.s < b.s[-1] - 50)]
    lane = -0.5 * b.edge.spec.lane_width                          # the right-hand lane's middle
    from src.sim.roads.mesh import _EdgeGrid

    grid = _EdgeGrid(b)
    mesh = snowmod.snow_mesh(b, grid, road, 1)
    snow = mesh[mesh[:, 6] >= 2.0]
    at = np.array([b.edge.locate((p[0], p[2])) for p in snow[::7][:4000]])
    cover = snow[::7][:4000, 6] - 2.0
    in_track = np.abs(np.abs(at[:, 1] - lane) - TRACK_HALF) < 0.12
    between = np.abs(at[:, 1] - lane) < 0.25
    assert cover[in_track].mean() < cover[between].mean()
    # Less snow where the wheels run, so more grip than on the snow itself.
    assert road.grip(s, 1.0).mean() > snowmod.GRIP[kind] - 1e-9


def test_snow_takes_grip_and_the_slipperiest_kinds_take_most():
    road_mu = road_grip("asphalt", "dry")
    grips = {}
    for kind in ("plowed", "packed", "fresh"):
        snowmod.OVERRIDE = kind
        try:
            w = build_world(np.random.default_rng(8), "country", terrain_type="snow", buildings=False, frozen=False)
        finally:
            snowmod.OVERRIDE = None
        mu = w.terrain.road_friction[w.terrain.road_friction > 0]
        assert mu.max() <= snowmod.SLUSH_GRIP + 1e-9 < road_mu
        grips[kind] = float(np.median(mu))
    assert grips["fresh"] < grips["packed"] < grips["plowed"]


def test_plowed_roads_have_banks_beside_them():
    snowmod.OVERRIDE = "plowed"
    try:
        w = build_world(np.random.default_rng(8), "crossroad", terrain_type="snow", buildings=False, frozen=False)
    finally:
        snowmod.OVERRIDE = None
    b = max(w.built.edges.values(), key=lambda b: b.edge.length)
    from dataclasses import replace

    from src.sim.roads.mesh import _EdgeGrid

    # Beside a sidewalk the snow is shovelled beyond it, and not drawn.
    walk = replace(b.edge.spec, sidewalk=2.0, sidewalk_side=0)
    plain = replace(b.edge.spec, sidewalk=0.0)
    b.edge.spec = walk
    assert len(snowmod.bank_mesh(b, _EdgeGrid(b), w.snow[b.edge.id], 1, w.terrain)) == 0
    b.edge.spec = plain
    from src.sim.roads.mesh import _EdgeGrid

    banks = snowmod.bank_mesh(b, _EdgeGrid(b), w.snow[b.edge.id], 1, w.terrain)
    assert len(banks)
    at = np.array([b.edge.locate((p[0], p[2])) for p in banks[::11][:2000]])
    assert np.all(np.abs(at[:, 1]) >= b.edge.spec.half_width - 0.05)  # off the pavement
    road = w.snow[b.edge.id]
    road.bank[:] = road.bank_left[:] = 0.0
    assert len(snowmod.bank_mesh(b, _EdgeGrid(b), road, 1, w.terrain)) == 0


def test_the_same_roads_get_the_same_snow():
    a = world("asphalt", "crossroad", ground="snow")
    b = build_world(np.random.default_rng(3), "crossroad", road_type="asphalt", road_friction=1.0,
                    terrain_type="snow", color=TERRAIN_TYPES["snow"]["color"], friction=0.5, buildings=False)
    assert {k: v.kind for k, v in a.snow.items()} == {k: v.kind for k, v in b.snow.items()}
    assert a.snow.frozen == b.snow.frozen


# -- ice -------------------------------------------------------------------


def test_only_some_snowy_worlds_are_frozen():
    frozen = []
    for seed in range(40):
        w = build_world(np.random.default_rng(seed), "country", terrain_type="snow", buildings=False)
        frozen.append(w.snow.frozen)
        assert w.snow.frozen or all(not r.sheets for r in w.snow.values())
    assert 0.05 <= np.mean(frozen) <= 0.4


def test_a_frozen_world_has_ice_on_its_bridges_and_ice_has_hardly_any_grip():
    w = None
    for seed in range(30):
        candidate = build_world(np.random.default_rng(seed), "interchange", terrain_type="snow", buildings=False,
                                frozen=True)
        if any(sp.kind == "bridge" for e in candidate.network.edges.values() for sp in e.spans):
            w = candidate
            break
    assert w is not None
    for edge_id, road in w.snow.items():
        b = w.built.edges[edge_id]
        for sp in b.edge.spans:
            if sp.kind != "bridge":
                continue
            middle = 0.5 * (sp.start_s + sp.end_s)
            assert road.iced(np.array([middle]), np.array([0.0]))[0]
            assert road.grip(np.array([middle]), 1.0, np.array([0.0]))[0] == pytest.approx(snowmod.ICE_GRIP)
            x, z = b.edge.point_at(middle)
            assert w.terrain.get_friction(x, z) == pytest.approx(snowmod.ICE_GRIP)
    assert len(layers(w)["ice"])


def test_not_frozen_means_no_ice_anywhere():
    w = world("asphalt", "interchange", ground="snow", frozen=False)
    assert not any(r.sheets for r in w.snow.values())
    assert w.terrain.road_friction[w.terrain.road_friction > 0].min() > snowmod.ICE_GRIP + 0.05


# -- the plan on ice -------------------------------------------------------


def test_the_plan_does_not_speed_up_on_ice_but_creeps_away_from_a_stop():
    s = np.arange(0.0, 600.0, 1.0)
    cap = np.full(len(s), 20.0)
    coast = (s > 200.0) & (s < 400.0)
    plain = solve_profile(s, cap, v0=8.0, limits=ComfortLimits())
    held = solve_profile(s, cap, v0=8.0, limits=ComfortLimits(), coast=coast)
    on_ice = (held.s > 215.0) & (held.s < 385.0)
    assert plain.speed_at(300.0) > 15.0
    # Arriving at 8 m/s or so (it may have sped up before), it does not speed up on the ice.
    entering = held.speed_at(205.0)
    assert held.v[on_ice].max() <= entering + 0.3
    assert held.speed_at(500.0) > 15.0                      # and does once off it
    still = solve_profile(s, cap, v0=0.0, limits=ComfortLimits(), coast=np.ones(len(s), dtype=bool))
    assert 2.0 < still.speed_at(150.0) <= 4.3                 # a creep, not a standstill


def test_the_planner_eases_off_before_ice_and_takes_it_slower():
    from src.sim.planner import PlannerPreviewer

    planner = PlannerPreviewer()
    line = [(0.0, float(z)) for z in np.arange(0.0, 800.0, 2.0)]
    limits = [{"start_s": 0.0, "end_s": 800.0, "speed_mph": 45}]
    planner.set_plan(line, limits, {})
    open_road = planner.speed_cap.copy()
    planner.grip_at = lambda x, z: 0.14 if 300.0 <= z <= 360.0 else 0.7
    planner.set_plan(line, limits, {})
    grid = planner.speed_grid
    on = (grid >= 300.0) & (grid <= 360.0)
    assert np.all(planner.speed_cap[on] < open_road[on])
    assert planner.speed_coast[on].all()
    assert planner.speed_coast[(grid > 290.0) & (grid < 300.0)].all()      # eased off before it
    assert not planner.speed_coast[grid < 280.0].any() and not planner.speed_coast[grid > 370.0].any()


def test_bare_paint_goes_by_lanes():
    """No paint, or paint all but gone: one road in ten of a lane or two, one in a hundred of
    three, none of four or more; a gravel world leaves bare only its narrow roads."""
    from types import SimpleNamespace as N

    from src.sim.roads import paint

    def share(lanes, **kw):
        bare = 0
        for i in range(4000):
            b = N(edge=N(spec=N(road_class="rural", lanes=lanes, one_way=False), id=i, length=500.0))
            look = paint.choose_look(b, 99, **kw)
            bare += look.layout == "none" or look.spread == 0.08      # (0.08: the ghost's spread)
        return bare / 4000

    assert 0.08 < share(1) < 0.12 and 0.08 < share(2) < 0.12
    assert 0.003 < share(3) < 0.02
    assert share(4) == 0.0 and share(6) == 0.0
    assert share(2, unpainted=True) == 1.0 and share(4, unpainted=True) == 0.0
