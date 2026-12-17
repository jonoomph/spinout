"""Things lying in the road (src/sim/debris.py): what they are, where they lie, who knows of them."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.sim.debris import KINDS, LEFT_ABOUT, LEFT_WHERE, LEVELS, STRIKE_LEAST, STRIKE_MOST, UID_BASE, level_of, make, scatter, strike_cost
from src.sim.roads.world import build_world
from src.sim.traffic.collide import CRASH_PENALTIES, Obstacles, find_hit
from src.sim.truth import THING, boxes_of


@pytest.fixture(scope="module")
def country():
    world = build_world(np.random.default_rng(4), template="country")
    return world, scatter(world, world.look_seed, "lots")


def test_every_kind_is_a_sensible_thing_lying_on_the_ground():
    rng = np.random.default_rng(1)
    for kind in KINDS:
        for _ in range(5):
            item = make(kind, rng, (10.0, 2.0, -5.0), float(rng.uniform(0.0, 6.3)))
            mesh = item.mesh
            assert len(mesh) and len(mesh) % 3 == 0 and np.isfinite(mesh).all(), kind.name
            assert abs(mesh[:, 1].min() - 2.0) < 0.02, kind.name                  # lying on the road, not in it
            assert 0.02 <= item.height <= 1.0, (kind.name, item.height)
            assert 0.15 <= 2.0 * max(item.half_len, item.half_wid) <= 3.8, kind.name
            assert np.allclose(np.linalg.norm(mesh[:, 3:6], axis=1), 1.0, atol=1e-3), kind.name
            assert ((mesh[:, 6:9] >= 0.0) & (mesh[:, 6:9] <= 1.0)).all(), kind.name


def test_each_comes_in_its_own_size_and_colour():
    rng = np.random.default_rng(2)
    for name in ("tyre", "plank", "bag", "drum", "cooler", "suitcase", "bumper"):
        kind = next(k for k in KINDS if k.name == name)
        items = [make(kind, rng, (0.0, 0.0, 0.0), 0.0) for _ in range(12)]
        sizes = {round(i.half_len, 2) for i in items} | {round(i.half_wid, 2) for i in items}
        colours = {tuple(np.round(i.mesh[0, 6:9], 2)) for i in items}
        assert len(sizes) > 3 and len(colours) > 3, name


def test_only_the_metal_and_heavy_ones_give_the_radar_a_return():
    rng = np.random.default_rng(3)
    seen = {k.name: make(k, rng, (0.0, 0.0, 0.0), 0.0).radar for k in KINDS}
    for name in ("tyre", "drum", "ladder", "muffler", "sheet"):
        assert seen[name], name
    for name in ("bag", "carton", "mattress", "plank", "tread", "tarp", "cooler", "suitcase", "branch"):
        assert not seen[name], name


def test_most_drives_have_none_and_a_few_a_great_deal():
    rng = np.random.default_rng(0)
    drawn = [level_of("random", rng) for _ in range(4000)]
    for level, share in LEVELS.items():
        assert abs(drawn.count(level) / len(drawn) - share) < 0.025, level
    assert level_of("few", rng) == "few" and level_of(0, rng) == "none" and level_of(4.0, rng) == "lots"
    with pytest.raises(ValueError):
        level_of("heaps", rng)


def test_how_many_lie_on_the_route_goes_by_the_level():
    world = build_world(np.random.default_rng(4), template="country")
    for seed in range(6):
        # (Leaving out the cones by a few potholes, and the scooters and skateboards left about off
        # the road: they are there whatever the level.)
        aside = ("hole",) + LEFT_WHERE
        assert not [i for i in scatter(world, seed, "none").items if i.where not in aside]
        for level, least, most in (("few", 1, 3), ("some", 4, 6), ("many", 7, 12)):
            got = [i for i in scatter(world, seed, level).items if i.where not in aside]
            assert least <= len(got) <= most and all(i.where in ("lane", "edge") for i in got), level


def test_they_lie_in_the_cars_own_lane_or_well_off_the_road_and_clear_of_the_start(country):
    world, debris = country
    from src.sim.debris import Debris

    debris = Debris([i for i in debris.items if i.where not in ("hole",) + LEFT_WHERE], debris.level)   # those always there aside
    where = [i.where for i in debris.items]
    assert where.count("lane") + where.count("edge") >= 5 and where.count("off") >= 10
    start = np.asarray(world.route.points[0])
    pts = np.asarray(world.route.points)
    middle = -float(world.convention.side_sign)
    for item in debris.items:
        hit = world.built.surface.query(item.x, item.z, False, None, item.y)
        assert math.hypot(item.x - start[0], item.z - start[1]) >= 100.0
        if item.where == "off":
            # Off the road: never in a lane anyone drives in (traffic does not go round them).
            assert hit is None or not hit[1], item.kind
            continue
        assert hit is not None and hit[1], item.kind                      # on the deck
        assert abs(hit[0] - item.y) < 0.05
        # In the car's own lane (or at its edge), not out in the next one.
        j = int(np.argmin(np.hypot(*(pts - [item.x, item.z]).T)))
        j = min(max(j, 1), len(pts) - 1)
        d = (pts[j] - pts[j - 1]) / np.linalg.norm(pts[j] - pts[j - 1])
        left = float(np.dot([item.x, item.z] - pts[j], [-d[1], d[0]]))
        assert middle * left < 1.5 and abs(left) < 2.0, (item.kind, left)
    xz = np.array([[i.x, i.z] for i in debris.items])
    gaps = np.hypot(*(xz[:, None, :] - xz[None, :, :]).transpose(2, 0, 1)) + np.eye(len(xz)) * 1e9
    assert gaps.min() >= 1.2                                             # none on top of another
    # The world takes them in: drawn with its structures, and the radar told which it sees.
    assert len(world.debris) == len(world.debris_radar) == sum(len(i.mesh) for i in country[1].items)
    structures = world.road_vertices()["structures"].reshape(-1, 10)
    assert np.allclose(structures[-len(world.debris):], world.debris)


def test_the_driver_knows_each_as_a_thing_in_the_road(country):
    world, debris = country
    boxes = boxes_of(SimpleNamespace(debris=debris))
    assert len(boxes["x"]) == len(debris)
    assert (boxes["klass"] == THING).all() and (boxes["uid"] >= UID_BASE).all()
    assert (boxes["vx"] == 0).all() and (boxes["signal"] == 0).all()


def test_running_into_one_is_no_crash_but_the_car_knows_it_touched_it_however_low(country):
    world, debris = country
    obstacles = Obstacles.of(world)
    low = min(debris.items, key=lambda i: i.height)
    hit = find_hit((low.x, low.y + 0.5, low.z), (8.0, 0.0, 0.0), low.yaw, 2.3, 0.9, low.y, 1.4, obstacles)
    assert hit is None or hit.kind != "debris"                           # not among what ends the drive
    i = debris.items.index(low)
    assert i in debris.struck(low.x, low.z, low.yaw, 2.3, 0.9, low.y, low.y + 1.4)
    assert i not in debris.struck(low.x + 15.0, low.z, 0.0, 2.3, 0.9, low.y, low.y + 1.4)


def test_what_a_strike_costs_goes_by_size_hardness_and_speed_and_is_far_short_of_a_crash():
    rng = np.random.default_rng(3)
    by_name = {k.name: k for k in KINDS}
    item = lambda name: make(by_name[name], rng, (0.0, 0.0, 0.0), 0.0)
    hubcap, tyre, drum, bag = item("hubcap"), item("tyre"), item("drum"), item("bag")
    assert strike_cost(hubcap, 20.0) < strike_cost(tyre, 20.0) < strike_cost(drum, 20.0)     # bigger, worse
    assert strike_cost(drum, 3.0) < strike_cost(drum, 10.0) < strike_cost(drum, 20.0)        # faster, worse
    assert strike_cost(bag, 20.0) < strike_cost(drum, 20.0)                                   # soft, less
    costs = [strike_cost(item(k.name), s) for k in KINDS for s in (0.0, 5.0, 30.0)]
    assert min(costs) >= STRIKE_LEAST and max(costs) <= STRIKE_MOST
    # The worst of them about as bad as knocking down a sign; nothing like a car or a person.
    assert STRIKE_MOST <= CRASH_PENALTIES["sign"] * 1.25
    assert STRIKE_MOST * 3 < CRASH_PENALTIES["vehicle"] and STRIKE_MOST * 8 < CRASH_PENALTIES["person"]


def test_a_drive_goes_on_after_hitting_one_and_each_costs_once():
    from src.sim.environment import Environment

    env = Environment({"seed": 4, "world": "country", "traffic": None, "debris": "few", "realtime": False},
                      mode="train")
    env.reset(seed=4)
    item = env.debris.items[0]
    env.car.body.pos = np.array([item.x, item.y + env.car.cg_height_m, item.z])
    env.car.body.vel = np.array([0.0, 0.0, 8.0])
    before = env.episode_cost
    _, _, terminated, _, info = env.step(None, [])
    assert not terminated and env.crash is None
    assert [s["kind"] for s in info["struck"]] == [item.kind] and len(env.struck) == 1
    assert env.episode_cost - before >= STRIKE_LEAST
    env.step(None, [])
    assert len(env.struck) == 1                                          # the same one, once
    assert any(label == "Junk hit" for label, _ in env.stats())


def test_radar_and_lidar_are_told_which_is_which(country):
    from src.sim.ranging import LITTER, STRUCTURE, THING as RADAR_THING, RangeRenderer

    world, debris = country
    env = SimpleNamespace(t_vertices=np.zeros((0, 7)), world=world, buildings=None)
    vertices = RangeRenderer.world_vertices(SimpleNamespace(env=env))
    kinds = vertices[:, 3]
    radar = world.debris_radar
    assert (kinds == RADAR_THING).sum() == radar.sum() and (kinds == LITTER).sum() == (~radar).sum()
    assert (kinds == STRUCTURE).sum() > 0


def test_none_in_a_scenario_and_none_when_turned_off():
    from src.sim.environment import Environment

    env = Environment({"seed": 3, "world": "country", "debris": 0, "traffic": None}, mode="train")
    env.reset(seed=3)
    # Nothing lying about: only the cones somebody stood round a few potholes, which are the road's,
    # and the scooters and skateboards left off the road.
    coned = [p for b in env.world.built.edges.values() for f in b.features for p in f.get("cones", ())]
    items = env.debris.items if env.debris is not None else []
    cones = [i for i in items if i.where == "hole"]
    assert len(cones) == len(coned) and all(i.kind == "cone" and i.height > 0.6 for i in cones)
    assert all(i.where in LEFT_WHERE and i.kind in ("scooter", "skateboard") for i in items if i.where != "hole")
    assert len(getattr(env.world, "debris_boxes", None) if env.debris is not None else ()) == len(items)
    env = Environment({"seed": 3, "scenario": "cones"}, mode="train")
    env.reset(seed=3)
    assert env.debris is None


@pytest.fixture(scope="module")
def seen():
    if os.environ.get("VISUALIZE", "0") in ("", "0"):
        os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from src.sim.environment import Environment

    pygame.init()
    try:
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
        env = Environment({"seed": 4, "world": "country", "weather": "dry", "dt": 1.0 / 60.0, "physics_hz": 300,
                           "realtime": False, "sun_time_hours": 12.0, "collisions": False, "traffic": None,
                           "debris": "lots"}, mode="eval")
        env.reset(seed=4)
        _lay(env, ("drum", "carton", "bag"))
        env.init_renderer()
    except Exception as error:  # no display or no OpenGL here
        pytest.skip(f"no renderer: {error}")
    env.step(None, [])
    yield env
    pygame.display.quit()


def _lay(env, kinds) -> None:
    """These, one each, in the car's lane along its route, in place of whatever lay there."""
    from src.sim.debris import Debris

    world, rng = env.world, np.random.default_rng(0)
    by_name = {k.name: k for k in KINDS}
    pts, s = np.asarray(world.route.points), np.asarray(world.route.s)
    items = []
    for n, name in enumerate(kinds):
        j = int(np.searchsorted(s, 200.0 + 60.0 * n))
        h = world.built.surface.height_at(pts[j, 0], pts[j, 1], False, float(world.route.height[j]))
        items.append(make(by_name[name], rng, (pts[j, 0], h + 0.005, pts[j, 1]), 0.4))
    env.debris = Debris(items, "few")
    world.debris, world.debris_radar, world.debris_boxes = env.debris.mesh(), env.debris.radar_vertices(), env.debris.solid()
    world._meshes = None


def _facing(env, item, back: float = 12.0) -> None:
    from src.sim.physics import Quaternion

    a = item.yaw + 1.3
    x, z = item.x - back * math.sin(a), item.z - back * math.cos(a)
    h = env.world.built.surface.height_at(x, z, False, item.y)
    y = (h if h is not None else env.terrain.get_height(x, z)) + env.car.cg_height_m
    env.car.body.pos, env.car.body.vel = np.array([x, y, z]), np.zeros(3)
    rot = Quaternion()
    rot.from_axis_angle(np.array([0.0, 1.0, 0.0]), a)
    env.car.body.rot = rot
    env.step(None, [])


def test_the_radar_sees_a_drum_but_not_a_carton_and_lidar_sees_both(seen):
    from src.sim.ranging import LITTER, THING as RADAR_THING, Lidar, Radar

    found = {}
    for item in seen.debris.items:
        if item.kind in ("drum", "ladder", "carton", "suitcase", "bag") and item.kind not in found and item.where != "off":
            _facing(seen, item)
            radar = Radar(seen).returns()
            lidar = Lidar(seen).read()
            lidar_kinds = lidar.kinds[np.isfinite(lidar.ranges)]
            found[item.kind] = (int((radar[:, 3] == RADAR_THING).sum()),
                                int(np.isin(lidar_kinds, [RADAR_THING, LITTER]).sum()), item.radar)
    hard = [v for v in found.values() if v[2]]
    soft = [v for v in found.values() if not v[2]]
    assert hard and soft, found
    assert all(r > 0 and l > 0 for r, l, _ in hard), found
    assert all(r == 0 and l > 0 for r, l, _ in soft), found


def test_scooters_and_skateboards_are_left_on_sidewalks_shoulders_and_in_yards_never_in_a_lane():
    town = build_world(np.random.default_rng(2), template="town")
    items = [i for i in scatter(town, 2, "none").items if i.where in LEFT_WHERE]
    assert len(items) >= 5 and {i.kind for i in items} == {"scooter", "skateboard"}
    assert "sidewalk" in {i.where for i in items}
    country = build_world(np.random.default_rng(3), template="country")
    got = [i for i in scatter(country, 3, "none").items if i.where in LEFT_WHERE]
    assert "shoulder" in {i.where for i in got}
    for world, them in ((town, items), (country, got)):
        start = np.asarray(world.route.points[0])
        for item in them:
            assert math.hypot(item.x - start[0], item.z - start[1]) >= 100.0
            if item.where != "sidewalk":
                hit = world.built.surface.query(item.x, item.z, False, None, item.y)
                assert hit is None or not hit[1], item.where                # not in anyone's lane
            assert 0.08 < item.height < 1.3 and item.half_len < 0.75


def test_a_scooter_lying_down_is_low_and_one_on_its_stand_stands_up():
    rng = np.random.default_rng(1)
    for _ in range(4):
        lying = make(LEFT_ABOUT["scooter_side"], rng, (0.0, 0.0, 0.0), 0.0)
        standing = make(LEFT_ABOUT["e_scooter_stand"], rng, (0.0, 0.0, 0.0), 0.0)
        flipped = make(LEFT_ABOUT["skateboard_flipped"], rng, (0.0, 0.0, 0.0), 0.0)
        assert lying.height < 0.6 and standing.height > 0.75 and flipped.height < 0.2
        assert lying.mesh[:, 1].min() >= -1e-4 and standing.mesh[:, 1].min() >= -1e-4
