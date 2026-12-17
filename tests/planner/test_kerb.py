"""On a kerbed town street the car keeps all four corners on the carriageway.

Town streets have a kerb and sidewalk on both sides.  Going round someone
standing at the road's edge, or making room for oncoming traffic, moves the
driving line towards the car's own side; on a kerbed street that is only as
far as keeps the car off the kerb.  Junction turns are drawn wide enough that
the inside rear corner, which cuts inside the front, stays off the corner's
kerb too.
"""

from __future__ import annotations

import pytest

import numpy as np

from src.controllers.hazards import Decider, Path
from src.sim.truth import Known
from src.controllers.pid import PIDDriveController
from src.sim.environment import Environment

RIGHT = -1.0      # traffic keeps right: the car's own side is to the right (negative)
CAR_HALF = 0.92

# The drive the bug was seen on: town seed 3, with traffic and a busy sidewalk.
# Near the first junction a person stands at the kerb; going round them moved
# the line 1.8 m right, and the car turned right and ran on along the sidewalk.
_TOWN = {"seed": 3, "world": "town", "weather": "dry", "precipitation": "none",
         "sun_time_hours": 11.0, "traffic": {"vehicles": 80, "walkers": 300, "mix": "calm"},
         "dt": 1.0 / 60.0}


def _corners(car, inset: float = 0.0) -> np.ndarray:
    """The four corners of the car's body, or points ``inset`` in from them across the car."""
    pos = np.asarray(car.body.pos, dtype=float)
    hl, hw = car.dimensions["length"] / 2.0, car.dimensions["width"] / 2.0 - inset
    return np.array([pos + car.body.rot.rotate(np.array([sx * hw, 0.0, sz * hl]))
                     for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)])


@pytest.mark.slow
def test_car_stays_on_the_carriageway_round_a_town_corner():
    env = Environment(dict(_TOWN), mode="train")
    env.reset(seed=_TOWN["seed"])
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    surface = env.terrain.road_surface
    off = []
    # Up to the first junction, round it to the right, and on down the next street.
    while env.time < 30.0:
        env.step(None)
        # A corner is over the edge when a point a hand's width in from it is too
        # (one sample at a seam between road pieces is not the car on the kerb).
        for (x, y, z), (xi, yi, zi) in zip(_corners(env.car), _corners(env.car, inset=0.15)):
            if not surface.on_deck(float(x), float(z), y=float(y)) and not surface.on_deck(
                    float(xi), float(zi), y=float(yi)):
                off.append(round(env.time, 2))
                break
    route = env.world.route
    assert any(m["kind"] == "right" for m in route.maneuvers if m["s"] < env._planner._last_projection[0])
    assert not off, f"a corner of the car off the carriageway at {off[0]}..{off[-1]} s ({len(off)} steps)"


@pytest.mark.slow
def test_town_routes_know_their_kerbs_and_turn_clear_of_them():
    env = Environment(dict(_TOWN, traffic={"vehicles": 0, "walkers": 0, "mix": "calm"}), mode="train")
    env.reset(seed=_TOWN["seed"])
    route = env.world.route
    surface = env.terrain.road_surface
    assert len(route.kerb_room) == len(route.s)
    turns = [m for m in route.maneuvers if m["kind"] in ("left", "right")]
    assert any(m["kind"] == "right" for m in turns)
    for m in turns:
        i0, i1 = np.searchsorted(route.s, [m["s"] + 0.5, m["end_s"] - 0.5])
        # Turning towards the kerb there is no room to move over; turning across, the road's own.
        room = route.kerb_room[i0:i1]
        assert (room == 0.0).all() if m["kind"] == "right" else (room > 1.5).all()
        # Half the car and the inside rear wheel's cut from the corner's kerb, all the way round.
        pts = route.points[i0:i1]
        tangent = np.gradient(pts, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        inside = (1.0 if m["kind"] == "left" else -1.0) * np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
        # (Where two road pieces meet the paved edge can step in for a point or two.)
        clear = np.array([[surface.on_deck(float(x + n[0] * c), float(z + n[1] * c))
                           for c in (CAR_HALF + 0.15, CAR_HALF + 0.4)] for (x, z), n in zip(pts, inside)])
        assert clear[:, 0].all() and clear[:, 1].mean() > 0.9, m
    # Along a street, the kerb is the edge of the lane the car drives in.
    street = route.kerb_room[np.isfinite(route.kerb_room) & (route.kerb_room > 0.0)]
    assert len(street) and np.median(street) < 3.0


def _known(uid, kind, ahead, left, speed, half_len, half_wid) -> Known:
    f = lambda x: np.array([float(x)])
    return Known(uid=np.array([uid]), kind=np.array([kind]), ahead=f(ahead), left=f(left), centre_ahead=f(ahead),
                 centre_left=f(left), speed=f(speed), cross=f(0.0), half_len=f(half_len), half_wid=f(half_wid),
                 heading=f(np.pi if speed < 0.0 else 0.0))


def _settled(who, kerb=None):
    decider, road = Decider(), Path.straight()
    for _ in range(8):
        out = decider.step(who, road, 0.0, 8.0, 13.0, RIGHT, 0.1, kerb=kerb)
    return out.nudge


def test_going_round_someone_stops_at_the_kerb():
    # Someone standing just left of the line: the cheapest way round is to the
    # right, well over a metre, which on a street with the kerb 2 m away is the sidewalk.
    person = _known(1, 5, 30.0, 0.6, 0.0, 0.3, 0.3)
    open_road = _settled(person)
    assert open_road is not None and open_road.offset < -1.0
    kerbed = _settled(person, kerb=lambda s0, s1: 2.0)
    assert kerbed is None or kerbed.offset > -(2.0 - CAR_HALF) + 1e-6


def test_making_room_for_oncoming_traffic_stops_at_the_kerb():
    # A car coming with its near side on the line: more than a metre over is wanted.
    car = _known(1, 4, 60.0, 0.95, -12.0, 2.3, 0.95)
    open_road = _settled(car)
    assert open_road is not None and open_road.offset < -1.0
    kerbed = _settled(car, kerb=lambda s0, s1: 2.0)
    assert kerbed is None or -(2.0 - CAR_HALF) < kerbed.offset <= 0.0


@pytest.mark.slow
def test_a_road_with_no_kerb_still_ends_at_the_edge_of_its_paving():
    # An open highway: no kerb anywhere, and the room on the car's own side is what paving
    # there is, lane edge and shoulder, never without limit (beyond it: grass, a barrier).
    env = Environment({"seed": 2, "world": "interchange", "dt": 1 / 60, "realtime": False,
                       "traffic": {"vehicles": 0, "walkers": 0, "mix": "calm"}}, mode="train")
    env.reset(seed=2)
    route = env.world.route
    assert env.world.network.template == "interchange"
    assert np.isfinite(route.kerb_room).all()
    assert route.kerb_room_over(50.0, 250.0) < 8.0


def test_a_wall_beside_the_shoulder_takes_room_from_the_paving_with_air_to_spare():
    # The test highway has a concrete wall just past its shoulder from 40 m to 120 m: room to
    # go round something on the car's own side ends short of it there, and only there.
    from src.sim.roads.route import WALL_AIR
    from src.sim.roads.world import build_world

    route = build_world(np.random.default_rng(0), template="test_highway").route
    beside = (route.s > 50.0) & (route.s < 110.0)
    clear = (route.s > 140.0) & (route.s < 300.0)
    paved = float(np.min(route.kerb_room[clear]))
    assert np.all(route.kerb_room[beside] < paved - 0.5 * WALL_AIR)
    assert np.allclose(route.kerb_room[clear], paved, atol=0.05)
