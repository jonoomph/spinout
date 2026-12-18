"""Putting the car somewhere else on the road, for practice at getting back.

A drive that only ever follows its line never shows what the road looks like from beside
it, nor what to do there.  So the car is put off its line: to one side, turned, faster or
slower than it should be, with the same traffic and weather about it, and the built-in
driver brings it back (the planner lays the way back, as after a hand steer away).

    spot = random_spot(env, rng)        # somewhere it can get back from, or None
    if spot is not None:
        put(env, spot)

Only where it can get back: :func:`way_back` says whether it can, before the car is
moved.  It lays the same way back the planner will, and asks that it stay on the paving
and clear of everyone for as long as it takes, and that the car can be down to the road's
speed where it must be.  At speed that leaves little: a few degrees and a metre at 60 mph,
far more in a car park.

Nothing here is told to the driver: the car is simply somewhere else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .merge_path import MergePath
from .score import air_between as _air, arc as _arc
from .truth import boxes_of

EDGE_AIR = 0.35             # m kept between the side of the car and the edge of the paving on the way back
SWAY = 0.12                 # ...and more, for each m/s^2 sideways of the way back: the car runs a little wide of its line
JUNCTION = 0.3              # m off its line the car may be where there is no room given (through a junction)
AIR = 1.0                   # m kept from everyone, for as long as the way back takes
BEHIND = 1.5                # s kept ahead of whoever is coming up behind
LOOK = 8.0                  # s the way back is followed for, at most
SLOWING = 2.0               # m/s^2: the car must be able to be down to the road's speed, and stopped at
STOP_SHORT = 5.0            # its stops, braking no harder than this, with this much road to spare
OVER = 0.3                  # m/s over the road's speed that is not too fast
GRIP_SHARE = 0.7            # of what the tyres give [m/s^2], the most the way back may ask sideways
LOW = 0.12                  # m: lower than this off the road is not in the way (a pothole, a strip of tread)
FIRM = 2.5                  # m/s^2 sideways, the most a way back that starts headed for the line may ask (dry road)
DRY = 9.81 * 1.2            # what dry tyres give [m/s^2] (``planner.DRY_TYRES``)
MOVING = 2.0                # m/s: slower than this the car is not put anywhere
STEP = 1.0                  # m between the places the way back is looked at


@dataclass(frozen=True)
class Spot:
    """Where the car is put: ``left`` of the road's line [m], turned ``turn`` degrees to the left of
    the way the road goes, at ``speed`` [m/s]."""

    left: float = 0.0
    turn: float = 0.0
    speed: float = 0.0


def _here(env):
    planner = env._planner
    s, _, heading = planner._project(env.car.body.pos)
    return planner, float(s), float(heading)


def _merge(planner, s: float, spot: Spot) -> MergePath:
    """The way back the planner lays for a car put at ``spot`` (see ``PlannerPreviewer.plan_merge``)."""
    limits = planner.merge_limits
    if planner.tyres is not None:
        from .planner import DRY_TYRES

        share = min(float(planner.tyres) / DRY_TYRES, 1.0)
        limits = replace(limits, firmer=(limits.firmer[0] * share, limits.firmer[1]),
                         turn_back=limits.turn_back * share, turn_back_brake=limits.turn_back_brake * share)
    slope = math.tan(max(-1.2, min(1.2, math.radians(spot.turn))))
    sizing = max(spot.speed, 0.5 * planner._speed_limit_at(s))
    return MergePath(spot.left - planner.line_shift, slope, 0.0, sizing, limits, now=spot.speed)


def way_back(env, spot: Spot) -> str:
    """Why the car cannot be put at ``spot``; ``""`` if it can."""
    planner, s, _ = _here(env)
    route = getattr(getattr(env, "world", None), "route", None)
    if route is None or planner.s.size < 2 or not planner.speed.ready:
        return "no route"
    if planner.lane_move is not None or planner.room is not None:
        return "changing lanes"
    v = float(spot.speed)
    if v < MOVING or float(np.hypot(env.car.body.vel[0], env.car.body.vel[2])) < MOVING:
        return "standing"                   # (waiting at a light or in a queue: nothing to get back from)
    # Speed: no faster than the car can be slowed from, to the road's speed and to its stops.
    plan = planner.speed
    ahead = np.arange(0.0, max(v * v / (2.0 * SLOWING), 1.0) + 40.0, 2.0)
    most = np.sqrt(np.interp(s + ahead, plan.s, plan.cap) ** 2 + 2.0 * SLOWING * ahead) + OVER
    if v > float(most.min()):
        return "too fast for the road ahead"
    for p in list(planner.stops) + list(plan.hazards.values()):
        if p.s > s - 2.0 and v * v > 2.0 * SLOWING * max(p.s - s - STOP_SHORT, 0.0) and v > 0.5:
            return "too fast for the stop ahead"
    if s + v * LOOK + 30.0 > float(planner.s[-1]):
        return "the end of the route"
    # The way back: on the paving, all of it.
    merge = _merge(planner, s, spot)
    for p in list(planner.stops) + list(plan.hazards.values()):
        if -2.0 < p.s - s < merge.length + 2.0 * v + STOP_SHORT:
            return "a stop too near"        # (it should be back on its line before it has one to make)
    tyres = float(planner.tyres) if planner.tyres is not None else None
    reach = max(merge.length, v * 2.0) + 10.0
    d = np.arange(0.0, reach + STEP, STEP)
    rows = np.array([merge.sample(float(x)) for x in d])
    offset, slope, bend = rows[:, 0] + planner.line_shift, rows[:, 1], rows[:, 2]
    if planner.nudge is not None and max(abs(planner.nudge.sample(s + float(x))[0]) for x in d) > 0.1:
        # (Part way round a pothole or a parked car: put elsewhere, the driver starts over, and
        # was into the pothole before it had laid its line round it again.)
        return "going round something"
    if merge._table is not None:
        pace = np.interp(d, merge._table[:, 0], merge._table[:, 4], right=float(merge._table[-1, 4]))
    else:
        pace = np.full(len(d), max(v, 0.5))
    when = np.concatenate(([0.0], np.cumsum(np.diff(d) / np.maximum(0.5 * (pace[1:] + pace[:-1]), 0.5))))
    if float(np.interp(merge.length, d, when)) > LOOK:
        return "too long a way back"
    pull = float(np.max(pace * pace * np.abs(bend) / (1.0 + slope * slope) ** 1.5))
    if tyres is not None and pull > GRIP_SHARE * tyres:
        return "more than the tyres give"
    if merge._table is None and pull > FIRM * (min(tyres / DRY, 1.0) if tyres is not None else 1.0):
        # (Put heading for its line at speed, it has to straighten up in a second or so: at
        # 65 mph and 5 degrees the car ran 1.5 m wide of that, across its lane and into a wall.
        # A turn back from heading away is the planner's own firm one, made for the car.)
        return "too sharp a way back"
    side = float(getattr(getattr(env.world, "convention", None), "side_sign", -1.0))
    half = 0.5 * float(env.car.dimensions["width"]) + 0.5 * float(env.car.dimensions["length"]) * np.abs(slope) \
        / np.sqrt(1.0 + slope * slope)
    air = EDGE_AIR + SWAY * pull
    kerb = np.interp(s + d, route.s, route.kerb_room) if len(route.kerb_room) == len(route.s) else np.full(len(d), math.inf)
    far = np.interp(s + d, route.s, route.far_room) if len(route.far_room) == len(route.s) else np.zeros(len(d))
    own, across = side * offset, -side * offset                    # how far towards its own side, and the other
    if (own > np.maximum(kerb - half - air, JUNCTION)).any():
        return "off the paving on its own side"
    if (across > np.maximum(far - half - air, JUNCTION)).any():
        return "off the paving across the road"
    # ...and clear of everyone, as they are going, for as long as it takes.
    boxes = boxes_of(env)
    if boxes is not None and len(boxes["x"]):
        keep = when <= LOOK
        d, when, offset, slope = d[keep], when[keep], offset[keep], slope[keep]
        x, z, yaw = _along(planner, s + d, offset, slope)
        length, width = float(env.car.dimensions["length"]), float(env.car.dimensions["width"])
        near = np.hypot(boxes["x"] - x[0], boxes["z"] - z[0]) < d[-1] + np.hypot(boxes["vx"], boxes["vz"]) * when[-1] + 30.0
        if "y" in boxes:
            near &= np.abs(boxes["y"] - (float(env.car.body.pos[1]) - env.car.cg_height_m)) < 3.0
        # A pothole or a strip of tread under the car on its way back: on its line it would have missed it.
        low = np.flatnonzero(near & (boxes["height"] <= LOW))
        if low.size and (_air(x[:, None], z[:, None], yaw[:, None], 0.5 * length, 0.5 * width,
                              *(boxes[k][low] for k in ("x", "z", "yaw", "half_len", "half_wid"))) < 0.0).any():
            return "a pothole in the way"
        near &= boxes["height"] > LOW
        i = np.flatnonzero(near)
        if i.size:
            b = {k: boxes[k][i] for k in ("x", "z", "vx", "vz", "yaw", "turn", "half_len", "half_wid")}
            t = when[:, None]
            moving = _arc(b["x"], b["z"], b["vx"], b["vz"], b["yaw"], b["turn"], t)
            ego = (x[:, None], z[:, None], yaw[:, None], 0.5 * length, 0.5 * width)
            if (_air(*ego, *moving, b["half_len"], b["half_wid"]) < AIR).any():
                return "someone in the way"
            if (_air(*ego, b["x"], b["z"], b["yaw"], b["half_len"], b["half_wid"])[when <= 2.0] < AIR).any():
                return "someone in the way"
            # Whoever is coming up behind has to be able to see it and slow.
            fx, fz = math.sin(yaw[0]), math.cos(yaw[0])
            back = -((b["x"] - x[0]) * fx + (b["z"] - z[0]) * fz) - 0.5 * length - b["half_len"]
            beside = np.abs((b["x"] - x[0]) * fz - (b["z"] - z[0]) * fx) < 0.5 * width + b["half_wid"] + AIR
            closing = b["vx"] * fx + b["vz"] * fz - v
            if (beside & (back > 0.0) & (closing > 0.0) & (back < BEHIND * closing + 0.5 * closing * closing)).any():
                return "someone close behind"
    return ""


def _along(planner, stations: np.ndarray, offset: np.ndarray, slope: np.ndarray):
    """World ``x, z`` and heading of the car at each station of the road's line, ``offset`` to its left."""
    x, z, yaw = np.zeros(len(stations)), np.zeros(len(stations)), np.zeros(len(stations))
    for k, at in enumerate(stations):
        (px, pz), (tx, tz), _ = planner._look_up(float(at))
        x[k], z[k] = px - tz * offset[k], pz + tx * offset[k]
        yaw[k] = math.atan2(tx, tz) - math.atan(slope[k])
    return x, z, yaw


def put(env, spot: Spot) -> None:
    """Move the car to ``spot``, where it is along its route, and have the planner lay its way back.

    What the driver has seen of the road users about it is kept: it has not blinked.
    """
    from .physics import Quaternion

    planner, s, heading = _here(env)
    car, body = env.car, env.car.body
    (px, pz), (tx, tz), _ = planner._look_up(s)
    x, z = px - tz * spot.left, pz + tx * spot.left
    ground = float(env.terrain.get_height(float(body.pos[0]), float(body.pos[2]), y=float(body.pos[1])))
    there = float(env.terrain.get_height(x, z, y=float(body.pos[1])))
    yaw = heading - math.radians(spot.turn)
    # Turned about its own upright, so it sits on the road as it did (the slope and the camber).
    forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    up = body.rot.rotate(np.array([0.0, 1.0, 0.0]))
    by = yaw - math.atan2(forward[0], forward[2])
    twist = Quaternion(math.cos(0.5 * by), *(math.sin(0.5 * by) * up))
    body.rot = twist.multiply(body.rot)
    body.rot.normalize()
    body.pos = np.array([x, float(body.pos[1]) + there - ground, z])
    forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    body.vel = forward * float(spot.speed)
    body.angvel = np.zeros(3)
    for wheel in car.wheels:
        wheel.ang_vel = float(spot.speed) / wheel.radius
    car.steer = 0.0
    controller = getattr(env, "_controller", None)
    if controller is not None and controller.enabled:
        truth = getattr(getattr(controller, "leads", None), "truth", None)
        seen = (truth._past, truth._env) if truth is not None else None
        controller.reset()
        if seen is not None:
            truth._past, truth._env = seen
    env._controller_last_command = None
    env._controller_timer = 0.0
    planner._last_projection = None
    planner.plan_merge(body.pos, yaw, float(spot.speed), 0.0)
    plan = planner.speed
    plan.profile = type(plan.profile)(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))      # (drawn again from here)
    env._refresh_initial_telemetry()


def random_spot(env, rng, left: float = 3.0, turn: float = 15.0, speed=(0.7, 1.2), tries: int = 12) -> Optional[Spot]:
    """A spot the car can get back from, near where it is: up to ``left`` metres either side of the
    road's line, ``turn`` degrees either way, at a share of its speed between the two of ``speed``.
    Less far out each time one will not do; None if none of ``tries`` does."""
    now = float(np.hypot(env.car.body.vel[0], env.car.body.vel[2]))
    for k in range(tries):
        less = 1.0 - k / tries
        spot = Spot(float(rng.uniform(-left, left)) * less, float(rng.uniform(-turn, turn)) * less,
                    now * float(rng.uniform(speed[0], 1.0 + (speed[1] - 1.0) * less)))
        if not way_back(env, spot):
            return spot
    return None


__all__ = ["Spot", "put", "random_spot", "way_back"]
