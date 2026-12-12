"""Scenario levels: short, scripted tests of the driving, on a flat straight track.

``cfg["scenario"]`` picks one.  The world is then the ``track`` layout, dry
and at noon, with no other traffic, and the level puts out what it needs:

  cones     level 1: cones, barrels and bins standing in and beside the lane
  crossing  level 2: people and bicycles stepping into the road ahead, one late
  crowd     level 3: sixty people crossing back and forth; the car edges through
  traffic   level 4: four lanes of traffic and a slow car ahead; pass it, only
            into gaps (the blind-spot monitor says who is beside)

Places are given in metres along the track (``s``, from the start of the
driving line) and metres left of the middle of the car's lane (``left``).

People never walk into the side of the car: whoever would, stops and waits
for it.  Any collision ends the drive and fails the level; the level is
passed by reaching ``finish`` within ``limit`` seconds (see :meth:`Scenario.result`).
Moving over towards someone the blind-spot monitor shows beside also fails it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .roads.roadworks import barrel, cone
from .roads.streetscape import litter_bin
from .traffic.sim import CYCLIST, PERSON
from .truth import THING

_RADIUS = {"cone": 0.2, "barrel": 0.27, "bin": 0.3}
_MESH = {"cone": cone, "barrel": barrel, "bin": litter_bin}


@dataclass
class Thing:
    """Something standing still: ``kind`` is ``"cone"``, ``"barrel"`` or ``"bin"``."""

    kind: str
    s: float
    left: float


@dataclass
class Walker:
    """Someone who crosses from ``left`` to ``to`` at ``speed`` once the car is ``go`` metres short of them.

    ``back``: after ``wait`` seconds at the far side they cross back, again
    and again.  ``polite``: at the kerb they let a car close by go first.
    """

    s: float
    left: float
    to: float
    speed: float = 1.4
    go: float = 40.0
    klass: int = PERSON
    back: bool = False
    wait: float = 0.0
    polite: bool = False


@dataclass
class Level:
    name: str
    things: List[Thing] = field(default_factory=list)
    walkers: List[Walker] = field(default_factory=list)
    finish: float = 400.0          # metres along the track
    limit: float = 60.0            # seconds to get there
    lanes: int = 2                 # 4: the longer, faster ``track4``
    vehicles: int = 0              # other traffic, as traffic drives it
    slow: Optional[float] = None   # the first car ahead in the car's lane keeps to this speed [m/s]


def _cones() -> Level:
    return Level("cones", things=[
        Thing("cone", 100.0, -1.5),                          # at the edge of the lane
        Thing("bin", 170.0, -0.3),                           # in the middle of it
        Thing("barrel", 250.0, -1.2), Thing("cone", 251.0, -0.4),
        Thing("cone", 330.0, 1.5),                           # on the centre line
    ], finish=420.0, limit=60.0)


def _crossing() -> Level:
    return Level("crossing", walkers=[
        Walker(110.0, -4.0, 7.5, speed=1.4, go=45.0),                     # crosses well ahead
        Walker(200.0, 7.0, -5.0, speed=4.5, go=50.0, klass=CYCLIST),       # a bicycle across
        Walker(290.0, -3.5, -0.6, speed=1.3, go=40.0),                    # steps out and stands in the lane
        Walker(380.0, -4.0, 7.5, speed=3.2, go=24.0),                     # runs out late
    ], finish=460.0, limit=70.0)


def _crowd(seed: int) -> Level:
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 3301])
    walkers = []
    for _ in range(60):
        near = bool(rng.random() < 0.5)
        here, there = (-3.6, 7.2) if near else (7.2, -3.6)
        walkers.append(Walker(float(rng.uniform(150.0, 200.0)), here + float(rng.uniform(-0.6, 0.6)),
                              there + float(rng.uniform(-0.6, 0.6)), speed=float(rng.uniform(1.0, 1.6)),
                              go=400.0, back=True, wait=float(rng.uniform(0.5, 4.0)), polite=True))
    return Level("crowd", walkers=walkers, finish=260.0, limit=120.0)


def _traffic() -> Level:
    # The finish is short of the end of the track, where traffic queues.
    return Level("traffic", lanes=4, vehicles=40, slow=9.0, finish=1100.0, limit=100.0)


LEVELS = {"cones": lambda seed: _cones(), "crossing": lambda seed: _crossing(), "crowd": _crowd,
          "traffic": lambda seed: _traffic()}


def template_for(name: str, seed: int = 0) -> str:
    """The world layout level ``name`` is driven on."""
    if name not in LEVELS:
        raise ValueError(f"unknown scenario {name!r}; choose from {tuple(LEVELS)}")
    return "track4" if LEVELS[name](seed).lanes == 4 else "track"


class Scenario:
    """A level put out on a track world; it moves its people every step."""

    def __init__(self, name: str, world, seed: int = 0) -> None:
        if name not in LEVELS:
            raise ValueError(f"unknown scenario {name!r}; choose from {tuple(LEVELS)}")
        self.level = level = LEVELS[name](seed)
        self.seed = int(seed)
        line = np.asarray(world.route.drive_line, dtype=float)
        self.origin = line[0]
        fwd = line[-1] - line[0]
        self.fwd = fwd / np.linalg.norm(fwd)
        # The car's lane is off the middle of the road (x = half the map) on
        # the side traffic keeps to; left is the other way where that is the
        # right, and that way where it is the left.
        normal = np.array([-self.fwd[1], self.fwd[0]])
        off_middle = math.copysign(1.0, float(normal[0] * (self.origin[0] - 0.5 * world.terrain.width)))
        self.left = normal * off_middle * float(world.convention.side_sign)
        self.terrain = world.terrain
        w = level.walkers
        self.n = len(w)
        self.at = np.array([p.left for p in w], dtype=float)
        self.to = np.array([p.to for p in w], dtype=float)
        self.started = np.zeros(self.n, dtype=bool)
        self.moving = np.zeros(self.n, dtype=bool)
        self.waited = np.zeros(self.n, dtype=float)
        self.speed = np.zeros(self.n, dtype=float)
        self.traffic = None
        things = level.things
        self._things = self.point([t.s for t in things], [t.left for t in things]).reshape(-1, 2) if things else None
        self._thing_size = np.array([_RADIUS[t.kind] for t in things])
        self.time = 0.0
        self.closest = math.inf                               # nearest the car came to anyone [m]
        self.slowed: Optional[int] = None                     # uid of the car kept slow
        self.squeezed = 0.0                                   # seconds moving over onto someone beside [s]
        self._last_left: Optional[float] = None

    # -- the world -----------------------------------------------------------

    def point(self, s, left) -> np.ndarray:
        """World ``(x, z)`` of places along and across the track."""
        s, left = np.asarray(s, dtype=float), np.asarray(left, dtype=float)
        return self.origin + s[..., None] * self.fwd + left[..., None] * self.left

    def furnish(self, world) -> None:
        """Stand the level's things on the track: drawn, and solid (as roadside sites)."""
        meshes = []
        for thing in self.level.things:
            x, z = self.point(thing.s, thing.left)
            y = float(world.terrain.get_height(float(x), float(z))) + 0.01
            meshes.append(_MESH[thing.kind](np.array([x, y, z])))
            world.sites.append((thing.kind, float(x), y, float(z)))
        if meshes:
            world.streetscape = np.concatenate([world.streetscape, np.vstack(meshes).astype("f4")])

    def attach(self, traffic) -> None:
        """Hand the level's people to ``traffic``, which draws them and lets them be hit."""
        self.traffic = traffic
        traffic.script_people([p.klass for p in self.level.walkers], seed=self.seed)
        self._place(0.0)

    def boxes(self) -> Dict[str, np.ndarray]:
        """The things standing on the track, as boxes on the ground (see ``Traffic.boxes``)."""
        things = self.level.things
        n = len(things)
        xz = self.point([t.s for t in things], [t.left for t in things]).reshape(n, 2)
        size = np.array([_RADIUS[t.kind] for t in things])
        zeros = np.zeros(n)
        return {"x": xz[:, 0], "z": xz[:, 1], "y": zeros, "yaw": zeros, "half_len": size, "half_wid": size,
                "vx": zeros, "vz": zeros, "klass": np.full(n, THING, dtype=np.int64),
                "uid": np.arange(n, dtype=np.int64) + 200000}

    # -- each step -----------------------------------------------------------

    def step(self, env, dt: float) -> None:
        """Move the people on by ``dt`` seconds, and keep the slow car slow."""
        self.time += dt
        position, _, yaw, length, width, _ = env._ego_box()
        car = np.array([position[0], position[2]])
        heading = np.array([math.sin(yaw), math.cos(yaw)])
        nose = float((car - self.origin) @ self.fwd) + 0.5 * length
        if self.level.slow is not None:
            self._keep_slow(car)
        if self.level.vehicles:
            self._watch_lane_changes(env, car, dt)
        if self.n:
            self._walk(nose, car, heading, length, width, dt)
        # The nearest the car came to anyone or anything.
        if self.n:
            s = np.array([p.s for p in self.level.walkers])
            gap = self._gap(self.point(s, self.at), car, heading, 0.5 * length, 0.5 * width) - self.traffic.wradius
            self.closest = min(self.closest, float(np.min(gap)))
        if self._things is not None:
            gap = self._gap(self._things, car, heading, 0.5 * length, 0.5 * width) - self._thing_size
            self.closest = min(self.closest, float(np.min(gap)))

    def _walk(self, nose: float, car: np.ndarray, heading: np.ndarray, length: float, width: float, dt: float) -> None:
        """Each person on a step towards where they are going, unless they hold back."""
        w = self.level.walkers
        s = np.array([p.s for p in w])
        go = np.array([p.go for p in w])
        self.started |= nose >= s - go
        self.moving |= self.started & ~self.moving & (self.waited <= 0.0) & (np.abs(self.to - self.at) > 1e-6)
        pace = np.array([p.speed for p in w])
        step = np.clip(self.to - self.at, -pace * dt, pace * dt)
        ahead = np.where(self.moving, self.at + step, self.at)

        # At the kerb, the polite let a car close by go first.
        polite = np.array([p.polite for p in w], dtype=bool)
        kerb = np.isclose(self.at, np.array([p.left for p in w])) | np.isclose(self.at, np.array([p.to for p in w]))
        close = (nose > s - 10.0) & (nose < s + length + 1.0)
        hold = polite & kerb & close
        # No one walks into the side of the car: near it, no one steps closer.
        then = self._gap(self.point(s, ahead), car, heading, 0.5 * length, 0.5 * width)
        now = self._gap(self.point(s, self.at), car, heading, 0.5 * length, 0.5 * width)
        hold |= (then < self._radius() + 0.3) & (then < now)
        ahead = np.where(hold, self.at, ahead)
        self.speed = np.abs(ahead - self.at) / max(dt, 1e-6)
        self.at = ahead

        # Arrived: stand, or after a wait cross back.
        arrived = self.moving & np.isclose(self.at, self.to)
        self.waited = np.where(arrived, np.array([p.wait for p in w]), np.maximum(self.waited - dt, 0.0))
        back = np.array([p.back for p in w], dtype=bool)
        turn = arrived & back
        self.to = np.where(turn, np.where(np.isclose(self.to, [p.to for p in w]), [p.left for p in w], [p.to for p in w]),
                           self.to)
        self.moving &= ~arrived
        self._place(dt)

    def _keep_slow(self, car: np.ndarray) -> None:
        """The first car ahead in the car's own lane keeps to the level's slow speed."""
        t = self.traffic
        if t is None or not t.n or not t.active.any():
            return
        if self.slowed is None:
            rel = np.stack([t.x - car[0], t.z - car[1]], axis=1)
            ahead, left = rel @ self.fwd, rel @ self.left
            same_way = np.stack([np.sin(t.yaw), np.cos(t.yaw)], axis=1) @ self.fwd > 0.5
            mine = t.active & same_way & (np.abs(left) < 1.5) & (ahead > 20.0)
            if not mine.any():
                return
            self.slowed = int(t.uid[np.flatnonzero(mine)[np.argmin(ahead[mine])]])
        i = np.flatnonzero(t.uid == self.slowed)
        if i.size:
            t.trait["cap"][i] = self.level.slow

    def _watch_lane_changes(self, env, car: np.ndarray, dt: float) -> None:
        """Count the time spent moving over towards someone the blind-spot monitor shows beside."""
        from .blindspot import blind_spot

        left = float((car - self.origin) @ self.left)
        if self._last_left is not None and dt > 0.0:
            drift = (left - self._last_left) / dt
            seen = blind_spot(env)
            if (drift > 0.4 and seen.left_adjacent) or (drift < -0.4 and seen.right_adjacent):
                self.squeezed += dt
        self._last_left = left

    def _place(self, dt: float) -> None:
        if self.traffic is None or not self.n:
            return
        w = self.level.walkers
        xz = self.point([p.s for p in w], self.at).reshape(self.n, 2)
        facing = np.sign(self.to - self.at)
        facing = np.where(facing == 0.0, 1.0, facing)
        direction = facing[:, None] * self.left
        yaw = np.arctan2(direction[:, 0], direction[:, 1])
        self.traffic.place_people(xz[:, 0], xz[:, 1], yaw, self.speed, dt)

    def _gap(self, xz, car, heading, half_len, half_wid) -> np.ndarray:
        """How far each point is from the car's box [m]."""
        rel = np.asarray(xz).reshape(-1, 2) - car
        along = rel @ heading
        across = rel @ np.array([heading[1], -heading[0]])
        return np.hypot(np.maximum(np.abs(along) - half_len, 0.0), np.maximum(np.abs(across) - half_wid, 0.0))

    def _radius(self) -> np.ndarray:
        return self.traffic.wradius if self.traffic is not None else np.full(self.n, 0.3)

    # -- the score -----------------------------------------------------------

    def result(self, env) -> Dict[str, object]:
        """How the level went: ``passed``, ``finished``, ``crash``, ``time`` and ``closest`` [m]."""
        position = env._ego_box()[0]
        reached = float((np.array([position[0], position[2]]) - self.origin) @ self.fwd)
        crash = getattr(env, "crash", None)
        finished = reached >= self.level.finish
        return {"level": self.level.name,
                "passed": finished and crash is None and self.closest >= 0.0 and self.squeezed == 0.0
                and self.time <= self.level.limit, "squeezed": round(self.squeezed, 1),
                "finished": finished, "crash": getattr(crash, "kind", None), "time": round(self.time, 1),
                "reached": round(reached, 1), "closest": round(self.closest, 2)}


def scenario_names() -> tuple:
    return tuple(LEVELS)


__all__ = ["LEVELS", "Level", "Scenario", "Thing", "Walker", "scenario_names", "template_for"]
