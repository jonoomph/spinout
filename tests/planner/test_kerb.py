"""On a kerbed town street the car keeps all four corners on the carriageway.

Town streets have a kerb and sidewalk on both sides.  Going round someone
standing at the road's edge, or making room for oncoming traffic, moves the
driving line towards the car's own side; on a kerbed street that is only as
far as keeps the car off the kerb.  Junction turns are drawn wide enough that
the inside rear corner, which cuts inside the front, stays off the corner's
kerb too.
"""

from __future__ import annotations

import numpy as np

from src.controllers.around import Around
from src.controllers.avoid import Evader
from src.controllers.pid import PIDDriveController
from src.controllers.yielding import Users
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


def _users(*rows) -> Users:
    cols = list(zip(*rows))
    return Users(uid=np.array(cols[0]), kind=np.array(cols[1]), ahead=np.array(cols[2], dtype=float),
                 beside=np.array(cols[3], dtype=float), speed=np.array(cols[4], dtype=float),
                 cross=np.array(cols[5], dtype=float), along=np.array(cols[6], dtype=float),
                 across=np.array(cols[7], dtype=float))


def _none(_s):
    return 0.0


def test_going_round_someone_stops_at_the_kerb():
    # Someone standing just left of the line: the cheapest way round is to the
    # right, 1.8 m over, which on a street with the kerb 2 m away is the sidewalk.
    person = _users((1, 5, 40.0, 0.6, 0.0, 0.0, 0.3, 0.3))
    open_road = Around().step(person, 0.0, 8.0, RIGHT, _none)
    assert open_road is not None and open_road.offset < -1.0
    kerbed = Around().step(person, 0.0, 8.0, RIGHT, _none, kerb=lambda s0, s1: 2.0)
    assert kerbed is None or kerbed.offset > -(2.0 - CAR_HALF) + 1e-6


def test_making_room_for_oncoming_traffic_stops_at_the_kerb():
    # A car coming with its near side on the line: more than a metre over is wanted.
    seen = (np.array([40.0]), np.array([0.0]), np.array([-12.0]), np.array([4]))
    shifts = {}
    for room in (float("inf"), 2.0):
        evader = Evader()
        for _ in range(40):
            evader.step(seen, 6.0, RIGHT, 0.1, kerb_room=room)
        shifts[room] = evader.shift
    assert shifts[float("inf")] < -1.0
    assert -(2.0 - CAR_HALF) < shifts[2.0] <= 0.0
