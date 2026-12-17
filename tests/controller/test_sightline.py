"""A stop sign or a light counts only once the windscreen camera could have seen it."""

import math

import numpy as np
import pytest

from src.sim import sightline
from src.sim.carmodel import mount_pose
from src.sim.rules import StopJudge, stop_sign_cost
from src.sim.sightline import Blockers
from src.sim.truth import sight_in
from tests.scenes import Parked, Start, make, play


def _stop(env, kind):
    return next(p for p in env._planner.stops if p.kind == kind)


def _sign(env, kind="stop_sign"):
    signs = env.road_signs
    return signs, signs.things[_stop(env, kind).ref]


def _van(x, z, y=0.0, top=2.6, half_len=3.0, half_wid=1.1):
    """One vehicle, as ``Traffic.boxes`` gives it."""
    one = lambda v: np.array([float(v)])
    return {"x": one(x), "z": one(z), "y": one(y), "yaw": one(0.0), "half_len": one(half_len), "half_wid": one(half_wid),
            "top": one(top), "klass": np.array([4])}


def _between(env, thing, share=0.15):
    eye = mount_pose(env.car, "camera")[0]
    at = eye + share * (thing.middle - eye)
    return float(at[0]), float(at[2])


def test_a_sign_ahead_is_seen_and_one_behind_a_van_is_not():
    env = make("test_stop", start=Start(100.0))
    signs, sign = _sign(env)
    assert signs.can_see(sign, 0.0)
    x, z = _between(env, sign)
    ground = env.terrain.get_height(x, z)
    assert not signs.can_see(sign, 0.0, _van(x, z, ground))
    # A low car in the same place does not reach up to it... nor does a van off to the side.
    far = _between(env, sign, 0.6)
    assert signs.can_see(sign, 0.0, _van(*far, env.terrain.get_height(*far), top=0.9))
    assert signs.can_see(sign, 0.0, _van(x + 8.0, z, ground))


def test_it_is_seen_from_the_camera_on_the_windscreen(monkeypatch):
    env = make("test_stop", start=Start(100.0))
    signs, sign = _sign(env)
    asked, real = [], sightline.mount_pose
    monkeypatch.setattr(sightline, "mount_pose", lambda car, name: asked.append(name) or real(car, name))
    assert signs.can_see(sign, 0.0)
    assert set(asked) == {"camera"}
    # The same place the pictures are taken from.
    from src.sim.device import Device

    assert np.allclose(Device(env).pose()[0], real(env.car, "camera")[0], atol=1e-6)


def test_out_of_the_picture_or_facing_away_is_not_seen():
    env = make("test_stop", start=Start(100.0))
    signs, sign = _sign(env)
    body, turn = env.car.body, type(env.car.body.rot)
    body.rot = turn(0.0, 0.0, 1.0, 0.0)                          # turned right round
    assert not signs.can_see(sign, 0.0)
    body.rot = turn(1.0, 0.0, 0.0, 0.0)
    body.pos = body.pos + np.array([0.0, 0.0, 95.0])             # past it
    assert not signs.can_see(sign, 0.0)
    # The sign for those coming the other way shows us its back: enough to know they must stop.
    env = make("test_stop", start=Start(120.0))
    ref = _stop(env, "stop_sign").ref
    other = env.road_signs.things[(*ref[:3], -ref[3])]
    assert not env.road_signs.can_see(other, 0.0)
    assert env.road_signs.can_see(other, 0.0, back=True)


def test_a_hill_hides_what_is_behind_it():
    env = make("test_hill")
    tall = Blockers(env.world, env.buildings)
    route = env.world.route
    top = int(np.argmax(route.height))
    place = lambda i, up: np.array([route.points[i][0], route.height[i] + up, route.points[i][1]])
    near, far = int(np.searchsorted(route.s, route.s[top] - 60.0)), int(np.searchsorted(route.s, route.s[top] + 60.0))
    assert route.height[top] - max(route.height[near], route.height[far]) > 0.8, "the hill is not much of one"
    assert tall.hides(place(near, 0.3), np.array([place(far, 0.3)]))[0]
    assert not tall.hides(place(near, 30.0), np.array([place(far, 30.0)]))[0]


def test_a_light_is_known_a_reaction_time_late_and_kept_in_mind_while_hidden():
    env = make("test_signal", start=Start(110.0), drive=False)
    signs, light = _sign(env, "signal")
    stop = _stop(env, "signal")
    state = stop.state_fn
    change = next(t for t in np.arange(1.0, 90.0, 0.1) if state(t) == "yellow" and state(t - 0.1) == "green")
    t = change - 2.0
    signs._next = -math.inf
    while t < change + 0.3:
        signs.look([stop], t)
        t += 0.1
    assert state(t) == "yellow" and stop.shows(t) == "green"                      # not yet taken in
    while t < change + 1.0:
        signs.look([stop], t)
        t += 0.1
    assert stop.shows(t) == "yellow"
    # A lorry pulls up in front: it goes by what it saw last, not by the truth.
    x, z = _between(env, light, 0.2)
    boxes = _van(x, z, env.terrain.get_height(x, z), top=8.0)
    env.traffic = type("Lorry", (), {"boxes": lambda self: boxes})()
    while t < change + 8.0:
        signs.look([stop], t)
        t += 0.1
    assert state(t) == "red" and stop.shows(t) == "yellow"


def test_the_lights_of_other_roads_are_worked_out_from_our_own():
    env = make("test_signal", start=Start(110.0), drive=False)
    signs, light = _sign(env, "signal")
    stop = _stop(env, "signal")
    theirs = next(ref for ref, thing in signs.things.items() if thing.group != light.group)
    time_of = lambda colour: next(t for t in np.arange(5.0, 90.0, 0.1) if stop.state_fn(t) == stop.state_fn(t - 1.0) == colour)
    light.seen.clear()
    assert not signs.must_stop(theirs, 5.0)                                       # ours not seen: no telling
    for colour, held in (("green", True), ("red", False)):
        light.seen.clear()
        light.seen.append((0.0, colour))
        assert signs.must_stop(theirs, time_of(colour)) is held


def test_a_stop_sign_not_yet_seen_is_not_braked_for():
    env = make("test_stop", start=Start(60.0, speed=12.0))
    signs, sign = _sign(env)
    signs.can_see = lambda *args, **kw: False
    sign.seen.clear()
    run = play(env=env, seconds=5.0)
    assert not _stop(env, "stop_sign").known
    assert env._planner.speed.status.stop_kind != "stop_sign" and min(run.v) > 11.0


def test_a_sign_behind_a_parked_lorry_is_stopped_at_once_it_shows():
    run = play("test_stop", 14.0, start=Start(70.0, speed=12.0), parked=[Parked(128.0, -3.4, kind="box_truck")])
    t, s, left, v = run.arrays()
    assert run.crash is None and v.min() < 0.15
    assert abs(s[int(np.argmax(v < 0.15))] + 2.3 - 166.0) < 3.0


def test_rain_shortens_how_far_anything_is_seen_and_a_lamp_carries_further():
    env = make("test_stop", start=Start(52.0))                   # 115 m or so from the sign
    signs, sign = _sign(env)
    assert signs.can_see(sign, 0.0)
    env.weather, env.precipitation, env.precipitation_strength = "wet", "none", 0.0
    assert signs.can_see(sign, 0.0)                              # mist is not enough to hide it
    env.precipitation, env.precipitation_strength = "rain", 1.0
    assert not signs.can_see(sign, 0.0)                          # a downpour is
    assert 90.0 < sight_in(env, 160.0) < 100.0
    assert sight_in(env, 160.0, lit=True) == 160.0               # (a lit lamp is plain at 155 m in it)
    env.precipitation_strength = 0.25
    assert sight_in(env, 160.0) > 140.0


# -- what running one costs (src/sim/rules.py) ---------------------------------


def _pace(speed):
    """Drive by hand at a steady ``speed``, whatever the signs say."""
    def command(env):
        short = speed - float(np.hypot(env.car.body.vel[0], env.car.body.vel[2]))
        return {"steer": 0.0, "accel": float(np.clip(0.5 * short, 0.0, 1.0)), "brake": float(np.clip(-0.3 * short, 0.0, 1.0))}
    return command


def test_a_stop_sign_driven_through_costs_whether_it_was_seen_or_not():
    costs = {}
    for hidden in (False, True):
        env = make("test_stop", start=Start(140.0, speed=12.0), drive=False)
        if hidden:
            env.road_signs.can_see = lambda *args, **kw: False
            env.road_signs.things[_stop(env, "stop_sign").ref].seen.clear()
        play(env=env, seconds=4.0, command=_pace(12.0))
        assert [v["kind"] for v in env.violations] == ["stop_sign"]
        assert env.violations[0]["seen"] is not hidden
        costs[hidden] = env.violations[0]["penalty"]
        assert env.episode_cost == pytest.approx(env.time + costs[hidden], abs=0.2)
    assert costs[True] == costs[False] == 120.0


def test_a_stop_made_costs_nothing_and_a_rolling_one_a_little():
    assert not play("test_stop", 12.0, start=Start(120.0, speed=12.0)).env.violations
    assert stop_sign_cost(0.3) == 0.0 and 0.0 < stop_sign_cost(1.5) < 0.5 * stop_sign_cost(10.0)


def test_a_light_costs_by_what_it_really_showed():
    env = make("test_signal", drive=False)
    state = _stop(env, "signal").state_fn
    stop = _stop(env, "signal")
    for colour, cost in (("red", 200.0), ("green", 0.0), ("yellow", 0.0)):
        judge, when = StopJudge(), next(t for t in np.arange(0.0, 90.0, 0.1) if state(t) == colour)
        stop.watched, stop.looks = True, "green"                 # what the driver took it for is no excuse
        ran = [v for s in np.arange(stop.s - 12.0, stop.s + 6.0, 0.5) for v in judge.step([stop], s, 0.0, 16.0, when)]
        assert sum(v["penalty"] for v in ran) == cost and len(ran) == (cost > 0.0)


def test_no_building_stands_in_the_way_of_a_light():
    """Town 99 had a house over the light across from the foot of a T, where nobody could ever see it."""
    from src.sim.environment import Environment
    from src.sim.roads.junctions import approach_for

    env = Environment({"seed": 99, "world": "town"}, mode="train")
    env.reset(seed=99)
    network, lights = env.world.network, [t for t in env.road_signs.things.values() if t.head is not None]
    assert lights
    for light in lights:
        approach = approach_for(network, network.junctions[light.ref[1]], *light.ref[2:])
        built = env.world.built.edges[approach.edge]
        x, z = built.edge.point_at(approach.line_s)[:2]
        eye = np.array([x, built.height_at(approach.line_s) + 1.3, z])
        assert env.road_signs._blocking().hides(eye, light.points).mean() < 0.4, light.ref
