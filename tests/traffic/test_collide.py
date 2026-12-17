"""Running into things ends the drive, and costs more the worse it is."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.environment import Environment
from src.sim.traffic.collide import CRASH_PENALTIES, Obstacles, crash_fault, find_hit

CAR = dict(yaw=0.0, half_len=2.3, half_wid=0.9, bottom=0.0, height=1.5)
STILL = np.zeros(3)


def at(x: float, z: float) -> np.ndarray:
    return np.array([x, 0.7, z])


# -- the test itself -------------------------------------------------------------


def test_a_person_costs_the_most():
    worst = max(CRASH_PENALTIES, key=CRASH_PENALTIES.get)
    assert worst in ("person", "cyclist")
    assert CRASH_PENALTIES["person"] == CRASH_PENALTIES["cyclist"]
    assert CRASH_PENALTIES["person"] > CRASH_PENALTIES["vehicle"] > CRASH_PENALTIES["building"] \
        > CRASH_PENALTIES["pole"] > CRASH_PENALTIES["sign"] > 0.0


def test_posts_are_hit_only_when_touched():
    posts = Obstacles(post=np.array([[0.0, 3.0, 0.15, -0.5, 6.0]]), post_kind=["pole"])
    assert find_hit(at(0.0, 0.0), STILL, obstacles=posts, **CAR) is None            # 0.7 m ahead of the bumper
    assert find_hit(at(0.0, 0.6), STILL, obstacles=posts, **CAR).kind == "pole"     # the bumper reaches it
    assert find_hit(at(1.2, 3.0), STILL, obstacles=posts, **CAR) is None            # 0.3 m off the side
    assert find_hit(at(1.0, 3.0), STILL, obstacles=posts, **CAR).kind == "pole"
    # Turned across it, the car's length reaches further sideways.
    turned = {**CAR, "yaw": math.pi / 2.0}
    assert find_hit(at(2.0, 3.0), STILL, obstacles=posts, **turned).kind == "pole"


def test_buildings_are_boxes_at_any_angle():
    # 10 m deep (along its own z), 6 m wide, turned 45 degrees.
    walls = Obstacles(box=np.array([[20.0, 20.0, math.pi / 4.0, 5.0, 3.0, -3.0, 8.0]]))
    assert find_hit(at(20.0, 20.0), STILL, obstacles=walls, **CAR).kind == "building"
    along = np.array([math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)])
    near = np.array([20.0, 20.0]) + along * 6.5
    assert find_hit(at(*near), STILL, obstacles=walls, **CAR).kind == "building"    # its end wall
    far = np.array([20.0, 20.0]) + along * 9.0
    assert find_hit(at(*far), STILL, obstacles=walls, **CAR) is None
    across = np.array([20.0, 20.0]) + np.array([along[1], -along[0]]) * 6.5
    assert find_hit(at(*across), STILL, obstacles=walls, **CAR) is None             # beside it, clear of the corner


def test_what_passes_overhead_is_not_hit():
    bridge = Obstacles(box=np.array([[0.0, 0.0, 0.0, 5.0, 20.0, 5.5, 7.0]]),
                       post=np.array([[0.0, 0.0, 0.3, 5.5, 9.0]]), post_kind=["pole"])
    assert find_hit(at(0.0, 0.0), STILL, obstacles=bridge, **CAR) is None
    on_deck = {**CAR, "bottom": 6.0}
    assert find_hit(np.array([0.0, 6.7, 0.0]), STILL, obstacles=bridge, **on_deck) is not None


class _Others:
    """Stands in for traffic: a vehicle and a person at the same spot."""

    def __init__(self, klass):
        n = len(klass)
        self._boxes = {
            "x": np.zeros(n), "z": np.full(n, 2.5), "y": np.zeros(n), "yaw": np.zeros(n),
            "half_len": np.where(np.array(klass) == 4, 2.2, 0.3), "half_wid": np.where(np.array(klass) == 4, 0.9, 0.3),
            "vx": np.zeros(n), "vz": np.full(n, -4.0), "klass": np.array(klass), "uid": np.arange(n) + 7,
        }

    def boxes(self):
        return self._boxes


def test_a_person_is_reported_before_the_vehicle_beside_them():
    moving = np.array([0.0, 0.0, 6.0])
    hit = find_hit(at(0.0, 0.0), moving, traffic=_Others([4, 5]), **CAR)
    assert hit.kind == "person" and hit.uid == 8
    assert hit.speed == pytest.approx(10.0)                      # closing: 6 m/s into 4 m/s the other way
    assert find_hit(at(0.0, 0.0), moving, traffic=_Others([4]), **CAR).kind == "vehicle"
    assert find_hit(at(0.0, 0.0), moving, traffic=_Others([6]), **CAR).kind == "cyclist"
    assert find_hit(at(0.0, -6.0), moving, traffic=_Others([4, 5]), **CAR) is None


# -- in a drive --------------------------------------------------------------------


def _env(**cfg) -> Environment:
    env = Environment({"seed": 4, "world": "test_city", "weather": "dry", "dt": 1.0 / 60.0, "physics_hz": 300, "realtime": False,
                       **cfg}, mode="train")
    env.reset(seed=4)
    return env


def _put_car(env, x: float, z: float, y: float | None = None) -> None:
    ground = env.terrain.get_height(x, z) if y is None else y
    env.car.body.pos = np.array([x, ground + env.car.cg_height_m, z])
    env.car.body.vel = np.zeros(3)


@pytest.fixture(scope="module")
def town_env():
    return _env(traffic={"vehicles": 16, "walkers": 24})


def test_the_world_knows_what_stands_in_it(town_env):
    obstacles = town_env.obstacles
    assert obstacles.box_kind.count("building") == len(town_env.buildings["instances"]) > 10
    # (Not what lies in the road: striking that costs, but is no crash; see ``debris.py``.)
    assert "debris" not in obstacles.box_kind
    kinds = set(obstacles.post_kind)
    assert {"sign", "pole", "tree"} <= kinds
    assert len(obstacles.post) > 200


def test_physics_still_runs_at_300_hz_with_traffic(town_env):
    assert town_env.substeps == 5 and town_env.dt == pytest.approx(1.0 / 60.0)
    town_env.reset(seed=4)
    _, _, terminated, _, info = town_env.step(None, [])
    assert not terminated
    assert info["traffic"]["vehicles"] == 16 and info["traffic"]["people"] == 24


@pytest.mark.parametrize("what", ["sign", "pole", "tree", "building"])
def test_hitting_something_fixed_ends_the_drive(town_env, what):
    env = town_env
    env.reset(seed=4)
    env.traffic = None
    obstacles = env.obstacles
    if what == "building":
        x, z, y = obstacles.box[0, 0], obstacles.box[0, 1], None
    else:
        i = obstacles.post_kind.index(what)
        x, z, y = obstacles.post[i, 0], obstacles.post[i, 1], None
    _put_car(env, float(x), float(z), y)
    before = env.episode_cost
    _, reward, terminated, _, info = env.step(None, [])
    assert terminated and info["reason"] == "crash"
    assert info["crash"]["kind"] in (what, "furniture", "pole", "tree", "sign", "building")
    penalty = CRASH_PENALTIES[info["crash"]["kind"]]
    assert reward == pytest.approx(-(env.dt + penalty))
    assert env.episode_cost == pytest.approx(before + env.dt + penalty)
    if what in ("sign", "building"):
        assert info["crash"]["kind"] == what


def test_hitting_a_roadside_barrier_ends_the_drive_and_a_near_miss_does_not():
    env = Environment({"seed": 2, "world": "test_highway", "dt": 1 / 60, "realtime": False, "traffic": None,
                       "debris": 0, "parked": "none"}, mode="train")
    env.reset(seed=2)
    walls = [i for i, kind in enumerate(env.obstacles.box_kind) if kind == "wall"]
    assert len(walls) > 20
    x, z, yaw, _, half_wid = env.obstacles.box[walls[len(walls) // 2], :5]
    across = np.array([math.cos(yaw), -math.sin(yaw)])
    # Alongside it with a hand's width to spare: nothing.  (Run close to, a barrier is not hit.)
    off = half_wid + 0.89 + 0.25
    hit = find_hit(np.array([x + across[0] * off, 0.6, z + across[1] * off]), STILL, yaw=float(yaw), half_len=2.3,
                   half_wid=0.89, bottom=float(env.obstacles.box[walls[len(walls) // 2], 5]) + 0.5, height=1.4,
                   obstacles=env.obstacles)
    assert hit is None
    # Into it: the drive is over, at a wall's price.
    _put_car(env, float(x), float(z), None)
    before = env.episode_cost
    _, reward, terminated, _, info = env.step(None, [])
    assert terminated and info["reason"] == "crash" and info["crash"]["kind"] == "wall"
    assert reward == pytest.approx(-(env.dt + CRASH_PENALTIES["wall"]))
    assert env.episode_cost == pytest.approx(before + env.dt + CRASH_PENALTIES["wall"])


def test_hitting_a_vehicle_ends_the_drive(town_env):
    env = town_env
    env.reset(seed=4)
    env.step(None, [])
    traffic = env.traffic
    i = int(np.argmax(traffic.active & (traffic.klass == 4)))
    _put_car(env, float(traffic.x[i]), float(traffic.z[i]), float(traffic.y[i]))
    _, reward, terminated, _, info = env.step(None, [])
    assert terminated and info["reason"] == "crash"
    assert info["crash"]["kind"] == "vehicle"
    assert reward == pytest.approx(-(env.dt + CRASH_PENALTIES["vehicle"]))


def test_hitting_a_person_ends_the_drive_at_the_highest_cost(town_env):
    env = town_env
    env.reset(seed=4)
    env.step(None, [])
    traffic = env.traffic
    _put_car(env, float(traffic.wx[0]), float(traffic.wz[0]), float(traffic.wy[0]))
    _, reward, terminated, _, info = env.step(None, [])
    assert terminated and info["reason"] == "crash"
    assert info["crash"]["kind"] in ("person", "cyclist")
    assert -reward == pytest.approx(env.dt + max(CRASH_PENALTIES.values()))


def test_penalties_can_be_set_and_collisions_switched_off():
    env = _env(crash_penalties={"sign": 5.0})
    sign = env.world.furniture.signs[0]
    _put_car(env, sign.position[0], sign.position[2])
    _, reward, terminated, _, info = env.step(None, [])
    assert terminated and info["crash"]["kind"] == "sign" and info["crash"]["penalty"] == 5.0
    assert reward == pytest.approx(-(env.dt + 5.0))

    env = _env(collisions=False)
    sign = env.world.furniture.signs[0]
    _put_car(env, sign.position[0], sign.position[2])
    _, reward, terminated, _, info = env.step(None, [])
    assert not terminated and "crash" not in info


def test_an_ordinary_drive_does_not_crash():
    from src.controllers.pid import PIDDriveController

    env = _env()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    for _ in range(60 * 20):
        _, _, terminated, truncated, info = env.step(None, [])
        assert not terminated, info.get("crash")


def _fault(kind="vehicle", ego_vel=(0.0, 0.0), other=(0.0, 0.0), other_vel=(0.0, 0.0), still_for=0.0):
    # The car at the origin heading +z (yaw 0: forward is +z, left is -x).
    return crash_fault(kind, (0.0, 0.0), np.array(ego_vel, dtype=float), 0.0, 4.6, still_for,
                       other, np.array(other_vel, dtype=float))


def test_whose_fault_a_crash_was():
    # Driving into something standing, or into the back of a car: the car's doing.
    assert _fault("wall", ego_vel=(0.0, 10.0), other=None, other_vel=None) == "at_fault"
    assert _fault(ego_vel=(0.0, 10.0), other=(0.0, 5.0), other_vel=(0.0, 2.0)) == "at_fault"
    # Struck while standing a while (waiting to turn, in a queue): not its doing.
    assert _fault(other=(0.0, -5.0), other_vel=(0.0, 8.0), still_for=3.0) == "not_at_fault"
    assert _fault("wall", still_for=3.0, other=None, other_vel=None) == "at_fault"
    # Run into from behind, or side-swiped, while keeping to its line: not its doing.
    assert _fault(ego_vel=(0.0, 10.0), other=(0.0, -5.0), other_vel=(0.0, 18.0)) == "not_at_fault"
    assert _fault(ego_vel=(0.0, 10.0), other=(-2.0, 0.0), other_vel=(3.0, 10.0)) == "not_at_fault"
    # ...but moving over into the one beside it: shared.
    assert _fault(ego_vel=(-0.6, 10.0), other=(-2.0, 0.0), other_vel=(3.0, 10.0)) == "shared"
    # Hit on the nose by someone running across: the car's doing, unless it had stopped.
    assert _fault("person", ego_vel=(0.0, 5.0), other=(0.0, 3.0), other_vel=(-3.0, 0.0)) == "at_fault"
    assert _fault("person", other=(0.0, 3.0), other_vel=(-3.0, 0.0), still_for=1.5) == "not_at_fault"


def test_a_bridge_parapet_is_solid():
    """A bridge's parapets stop a car as a wall does: one steered at the side of a bridge
    went through and fell to the ground below."""
    env = Environment({"seed": 628467, "traffic": None, "parked": "none", "debris": "none"}, mode="eval")
    env.reset(seed=628467)
    world = env.world
    assert len(world.parapet_boxes)
    b = next(b for b in world.built.edges.values() if np.any(b.span_code == 1))
    i = int(np.flatnonzero(b.span_code == 1)[len(np.flatnonzero(b.span_code == 1)) // 2])
    s = float(b.s[i])
    y = float(b.surface_y[i])
    for side in (1.0, -1.0):
        x, z = b.edge.points_at(np.array([s]), side * (b.edge.spec.half_width + 0.6))[0]
        yaw = math.atan2(*b.dirs[i])
        hit = find_hit(np.array([x, y + 0.7, z]), np.array([1.0, 0.0, 0.0]), yaw, 2.3, 0.9, y + 0.2, 1.5,
                       obstacles=env.obstacles)
        assert hit is not None and hit.kind == "wall"
        # ...and a car in the middle of the bridge touches nothing.
    x, z = b.edge.points_at(np.array([s]), 0.0)[0]
    assert find_hit(np.array([x, y + 0.7, z]), STILL, math.atan2(*b.dirs[i]), 2.3, 0.9, y + 0.2, 1.5,
                    obstacles=env.obstacles) is None


@pytest.mark.slow
def test_a_bridge_parapet_is_open_where_a_ramp_leaves_it():
    """Where an exit ramp leaves a highway on a bridge, the parapet stops short of the ramp's
    lane: it ran on along the bridge's edge, across the ramp, and a car taking the exit hit it."""
    env = Environment({"seed": 320, "traffic": None, "parked": "none", "debris": "none"}, mode="eval")
    env.reset(seed=320)
    world = env.world
    assert len(world.parapet_boxes)
    ramp = world.built.edges[2].edge
    assert ramp.spec.road_class == "ramp"
    for s in np.arange(0.0, 80.0, 2.0):
        x, z = ramp.point_at(float(s))
        y = world.built.surface.query(float(x), float(z), False)[0]
        yaw = math.atan2(*ramp.direction_at(float(s)))
        assert find_hit(np.array([x, y + 0.7, z]), STILL, yaw, 2.3, 0.9, y + 0.2, 1.5,
                        obstacles=env.obstacles) is None, f"a wall across the ramp {s:.0f} m along"
