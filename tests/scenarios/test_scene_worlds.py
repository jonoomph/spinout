"""The small worlds made by hand for tests, and the scenes set up in them (``tests/scenes.py``)."""

import numpy as np
import pytest

from src.sim.roads.testworlds import WORLDS
from tests.scenes import Driver, Hole, Junk, Parked, Start, Thing, Walker, make, play

# What the drive through each meets, in order: its turns, and what it must stop for.
DRIVES = {
    "test_flat": ([], []),
    "test_four_lane": ([], []),
    "test_wide_shoulder": ([], []),
    "test_hill": ([], []),
    "test_bends": ([], []),
    "test_country": ([], []),
    "test_stop": (["straight"], ["stop_sign"]),
    "test_stop_left": (["left"], ["stop_sign"]),
    "test_stop_right": (["right"], ["stop_sign"]),
    "test_stop_hill": (["straight"], ["stop_sign"]),
    "test_signal": (["straight"], ["signal"]),
    "test_side_road": (["left"], ["stop_sign"]),
    "test_city": (["straight", "right", "left"], ["stop_sign", "stop_sign"]),
    "test_highway": ([], []),
    "test_highway_exit": (["exit", "right"], ["stop_sign"]),
    "test_highway_on": (["exit", "straight", "merge"], ["stop_sign"]),
}


def test_every_world_is_listed_here():
    assert set(DRIVES) == set(WORLDS)


@pytest.mark.parametrize("world", sorted(WORLDS))
def test_each_world_is_the_road_it_says_and_nothing_else(world):
    env = make(world, drive=False)
    route = env.world.route
    turns, stops = DRIVES[world]
    assert [m["kind"] for m in route.maneuvers] == turns
    assert [s["kind"] for s in route.stops if s["kind"] != "end"] == stops
    assert 300.0 < route.length < 850.0
    # Nothing in it that a test did not put there.
    assert env.traffic is not None and env.traffic.n == 0 and env.traffic.wn == 0 and len(env.traffic.parked) == 0
    assert env.debris is None and len(env.holes) == 0
    assert env.weather == "dry" and not env.world.network.closures
    # The same road every time, whatever the seed.
    again = make(world, drive=False, seed=7).world.route
    assert np.array_equal(again.points, route.points)


def test_hills_are_where_they_were_put():
    route = make("test_hill", drive=False).world.route
    ground = route.height
    crest, dip = float(np.interp(150.0, route.s, ground)), float(np.interp(310.0, route.s, ground))
    assert crest - ground[0] > 4.5 and dip - ground[0] < -1.5
    climb = make("test_stop_hill", drive=False).world.route
    rise = np.interp([60.0, 160.0], climb.s, climb.height)
    assert 0.055 < (rise[1] - rise[0]) / 100.0 < 0.08


def test_the_car_starts_where_and_as_fast_as_the_scene_says():
    env = make("test_bends", start=Start(150.0, left=0.4, speed=9.0, turn=10.0), drive=False)
    position, velocity = env.car.body.pos, env.car.body.vel
    s, left = env.scenario.locate((position[0], position[2]))
    assert s == pytest.approx(150.0, abs=0.3) and left == pytest.approx(0.4, abs=0.05)
    assert float(np.hypot(velocity[0], velocity[2])) == pytest.approx(9.0)
    ahead, to_left = env.scenario.ahead(150.0)
    heading = np.array([velocity[0], velocity[2]]) / 9.0
    assert float(np.degrees(np.arctan2(heading @ to_left, heading @ ahead))) == pytest.approx(10.0, abs=0.5)
    # ...on the road, wheels turning: it drives on from there without a lurch.
    run = play(env=make("test_bends", start=Start(60.0, speed=9.0)), seconds=1.0)
    assert min(run.v) > 8.5 and run.widest < 0.15


def test_places_follow_the_cars_way_round_bends_and_turns():
    # Things put in the car's line stay in it wherever the road goes: here, in a bend and
    # beyond a left turn at a junction.
    for world, s in (("test_bends", 150.0), ("test_stop_left", 230.0)):
        env = make(world, drive=False, things=[Thing("cone", s, 0.0)], holes=[Hole(s + 10.0, -0.5)],
                   junk=[Junk("carton", s + 20.0, 0.5)], parked=[Parked(s + 30.0, -2.5)],
                   walkers=[Walker(s + 40.0, 1.0, 1.0)], drivers=[Driver(s + 50.0)])
        route, t = env.world.route, env.traffic
        surface = env.terrain.road_surface
        boxes = t.boxes()
        placed = [(env.scenario._things[0], s, 0.0), ((env.holes.x[0], env.holes.z[0]), s + 10.0, -0.5),
                  ((env.debris.items[0].x, env.debris.items[0].z), s + 20.0, 0.5),
                  ((t.parked.x[0], t.parked.z[0]), s + 30.0, -2.5), ((t.wx[0], t.wz[0]), s + 40.0, 1.0),
                  ((t.x[0], t.z[0]), s + 50.0, 0.0)]
        for (x, z), along, left in placed:
            found = env.scenario.locate((x, z))
            assert found[0] == pytest.approx(along, abs=1.5) and found[1] == pytest.approx(left, abs=0.2), (world, along)
            assert surface.on_deck(float(x), float(z)) or left < -2.0
        assert len(boxes["x"]) == 3 and int(boxes["parked"].sum()) == 1


def test_a_world_is_as_new_for_every_scene():
    # Built once and used again: what one scene stood in the road is gone for the next,
    # and the same scene goes the same way to the last digit, whatever came between.
    quiet = dict(start=Start(100.0, speed=13.0))
    first = play("test_flat", 3.0, **quiet)
    busy = play("test_flat", 3.0, start=Start(100.0, speed=13.0), things=[Thing("cone", 150.0, -0.3)],
                junk=[Junk("drum", 170.0, 0.4)], holes=[Hole(140.0, 0.7)], parked=[Parked(190.0, -2.6)])
    assert busy.reasons
    again = play("test_flat", 3.0, **quiet)
    assert again.env.world is first.env.world
    assert again.left == first.left and again.v == first.v and not again.reasons
    assert again.env.debris is None and len(again.env.holes) == 0 and len(again.env.traffic.parked) == 0
    assert not any(kind == "cone" for kind, *_ in again.env.world.sites)


def test_an_empty_road_is_driven_at_its_limit_in_its_lane():
    for world, start, limit in (("test_flat", Start(100.0, speed=13.0), 13.4), ("test_highway", Start(200.0, speed=26.0), 26.8),
                                ("test_hill", Start(60.0, speed=15.0), 15.6)):
        run = play(world, 6.0, start=start)
        assert run.crash is None and not run.reasons
        assert run.widest < 0.2 and limit - 1.2 < run.v[-1] < limit + 0.4, world


def test_bends_are_slowed_for_and_held_in_lane():
    run = play("test_bends", 14.0, start=Start(40.0, speed=13.0))
    t, s, left, v = run.arrays()
    in_bend = run.between(105.0, 165.0)
    # A 45 m bend at no more than about 2 m/s^2 sideways, eased down to without a hard brake.
    assert 8.0 < v[in_bend].max() < 10.6 and run.hardest_brake() < 3.0
    assert np.abs(left).max() < 0.35
    # The winding road: bends of 60 m and more, taken at what they allow.
    route = make("test_country", drive=False).world.route
    heading = np.unwrap(np.arctan2(np.gradient(route.points[:, 0]), np.gradient(route.points[:, 1])))
    assert 55.0 < 1.0 / np.abs(np.gradient(heading, route.s)).max() < 110.0
    run = play("test_country", 12.0, start=Start(100.0, speed=13.0))
    assert run.crash is None and run.widest < 0.4 and run.hardest_brake() < 3.5 and run.slowest > 9.5
