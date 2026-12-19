"""Route objects the game and training can start an approach to."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Target:
    kind: str
    station: float
    turn: str

    @property
    def name(self):
        return {"stop_sign": "Stop sign", "signal": "Traffic light", "junction": "Intersection"}[self.kind]


def targets(world):
    """One entry per approach. Prefer the painted line over the planner's braking setback."""
    route = world.route
    lines = {}
    for stop in route.stops:
        if stop["kind"] not in ("signal", "stop_sign"):
            continue
        ref = stop.get("ref")
        key = ref[1] if ref and ref[0] == "junction" else ("line", stop["s"])
        lines.setdefault(key, []).append(stop)
    result = []
    for move in route.maneuvers:
        turn = move["kind"]
        if turn not in ("left", "right", "straight"):
            continue
        key = move["junction"]
        if lines.get(key):
            stop = lines[key].pop(0)
            result.append(Target(stop["kind"], float(stop["s"]), turn))
        else:
            # Several straight manoeuvres can share one route chunk. Locate the
            # crossing itself instead of assuming the chunk starts at this junction.
            junction = world.network.junctions[key]
            center = world.network.edges[junction.major].point_at(junction.major_s)
            nearest = np.argmin(((route.points - center)**2).sum(1))
            result.append(Target("junction", float(route.s[nearest]), turn))
    for stops in lines.values():
        result.extend(Target(s["kind"], float(s["s"]), "") for s in stops)
    return sorted(result, key=lambda t: t.station)


@dataclass(frozen=True)
class Approach:
    target: Target
    lead: float = 40.
    speed: float = 0.
    phase: float = 0.

    @property
    def station(self):
        return max(0., self.target.station - self.lead)

    def start(self, env):
        if self.lead < 0 or not np.isfinite(self.lead):
            raise ValueError("Expected a non-negative lead distance")
        return env.restart_at(self.station, speed=self.speed, phase=self.phase)
