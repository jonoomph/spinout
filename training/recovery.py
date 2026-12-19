"""Seeded recovery drills on generated empty roads, with separate recurrent state per placement."""

import math

import numpy as np

from .sim import FPS

KINDS = ("center", "lane", "across_in", "across_out", "shoulder_in", "shoulder_out")


def spot_for(env, kind, rng):
    from src.sim.place import Spot, way_back

    planner = env._planner
    route = env.world.route
    station = planner._last_projection[0]
    side = env.world.convention.side_sign
    speed = abs(env._telemetry.state.v_ego)
    if speed < 2 or planner.lane_move is not None:
        return None
    for _ in range(12):
        if kind in ("center", "lane"):
            offset = rng.uniform(.15, .55) if kind == "center" else rng.uniform(.6, 1.25)
            left = rng.choice([-1., 1.]) * offset
            turn = rng.uniform(-2., 2.) if kind == "center" else rng.uniform(-5., 5.)
            v = min(speed, rng.uniform(6., 15.))
        else:
            shoulder = kind.startswith("shoulder")
            room = np.interp(station, route.s, route.kerb_room if shoulder else route.far_room)
            if not np.isfinite(room) or room < 2.:
                return None
            offset = room - rng.uniform(.45, .95) if shoulder else rng.uniform(1.2, max(1.3, room - 1.1))
            left = (side if shoulder else -side) * offset
            turn = math.copysign(rng.uniform(5., 18.), left) * (1 if kind.endswith("out") else -1)
            v = rng.uniform(3., 6.)
        spot = Spot(float(left), float(turn), float(v))
        reason = way_back(env, spot)
        # Deliberately straddle the pavement edge in empty scenes. The outcome gate
        # below rejects collisions, violations and unsuccessful returns.
        if not reason or (kind.startswith("shoulder") and reason == "off the paving on its own side"):
            return spot
    return None


def recovered(trace, failed):
    # Require the final second within 40 cm and 5 degrees, moving forward.
    tail = trace[-int(FPS):]
    return bool(not failed and len(tail) == FPS and
                all(d <= .4 and h <= math.radians(5) and v > 1 for d, h, v in tail))
