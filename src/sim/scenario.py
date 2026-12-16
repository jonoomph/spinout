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

A scene is a level made for one test: ``cfg["scenario"]`` given a :class:`Level`
itself, not a name.  It says which world it is in (``world``: one of the small ones
made by hand in ``roads/testworlds.py``, where places are along and left of the
car's own way through it, round its bends and turns), where the car starts and how
fast (``start``), and what is there besides: things standing in the road, junk and
potholes lying in it, vehicles left at the side, vehicles driving, people crossing.

People never walk into the side of the car: whoever would, stops and waits
for it.  Any collision ends the drive and fails the level; the level is
passed by reaching ``finish`` within ``limit`` seconds (see :meth:`Scenario.result`).
Moving over towards someone the blind-spot monitor shows beside also fails it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
class Start:
    """Where the car begins: ``s`` along its way, ``left`` of its line, at ``speed`` [m/s],
    turned ``turn`` degrees to the left of the way the road goes."""

    s: float = 15.0
    left: float = 0.0
    speed: float = 0.0
    turn: float = 0.0


@dataclass
class Junk:
    """Something lying in the road (a ``kind`` of ``debris.KINDS``: ``"tyre"``, ``"plank"``,
    ``"carton"``, ``"drum"``...), turned ``turn`` degrees."""

    kind: str
    s: float
    left: float
    turn: float = 0.0


@dataclass
class Hole:
    """A pothole: ``length`` along the road, ``width`` across it, ``depth`` deep [m]."""

    s: float
    left: float
    length: float = 0.7
    width: float = 0.5
    depth: float = 0.06


@dataclass
class Parked:
    """A vehicle left standing, its middle ``left`` of the car's line (well to the right
    of it, at the side of the road); ``hazard``: lights flashing; ``facing`` -1: the other way."""

    s: float
    left: float
    kind: str = "sedan"
    hazard: bool = False
    facing: int = 1


@dataclass
class Driver:
    """A vehicle that drives: starts ``s`` along the car's way and ``left`` of its line (in
    whichever lane is there, going that lane's way) at ``speed``, and keeps to no more than
    ``cap`` [m/s] if given.  Otherwise it drives as traffic does: it follows, stops and gives way."""

    s: float
    left: float = 0.0
    speed: float = 10.0
    cap: Optional[float] = None
    kind: str = "sedan"


@dataclass
class Animal:
    """An animal or bird (a ``species`` of ``actors/animals.py``) at ``s``, ``left``, facing
    ``turn`` degrees left of the way the road goes.

    ``act``: ``"idle"`` (left to itself), ``"cross"`` (walks to ``to``, a place left of the
    line, at ``speed``, once the car is ``go`` metres from it), ``"perch"`` (``height`` metres
    up) or ``"soar"``.  ``temper`` sets any of its temperament (``animals.Temperament``):
    ``{"calm": True}``, ``{"stubborn": True}``, ``{"freeze": 1.0}``...
    """

    species: str
    s: float
    left: float
    turn: float = 0.0
    act: str = "idle"
    to: Optional[float] = None
    speed: Optional[float] = None
    go: float = 1e9
    height: Optional[float] = None
    seed: int = 0
    temper: Optional[dict] = None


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
    # A scene (see the top of this file):
    world: Optional[str] = None    # the world it is in; left out, the track
    start: Optional[Start] = None
    junk: List[Junk] = field(default_factory=list)
    holes: List[Hole] = field(default_factory=list)
    parked: List[Parked] = field(default_factory=list)
    drivers: List[Driver] = field(default_factory=list)
    animals: List[Animal] = field(default_factory=list)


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


def level_of(name, seed: int = 0) -> Level:
    """The level called ``name``, or ``name`` itself if it is one already (a scene)."""
    if isinstance(name, Level):
        return name
    if name not in LEVELS:
        raise ValueError(f"unknown scenario {name!r}; choose from {tuple(LEVELS)}")
    return LEVELS[name](seed)


def template_for(name, seed: int = 0) -> str:
    """The world layout level ``name`` is driven on."""
    level = level_of(name, seed)
    return level.world or ("track4" if level.lanes == 4 else "track")


class _Way:
    """Places along and left of the car's own way through a world, round its bends and turns."""

    def __init__(self, route) -> None:
        self.points = np.asarray(route.points, dtype=float)
        self.s = np.asarray(route.s, dtype=float)
        ahead = np.gradient(self.points, axis=0)
        self.ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)

    def frame(self, s):
        s = np.asarray(s, dtype=float)
        at = np.stack([np.interp(s, self.s, self.points[:, k]) for k in (0, 1)], axis=-1)
        ahead = np.stack([np.interp(s, self.s, self.ahead[:, k]) for k in (0, 1)], axis=-1)
        ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=-1, keepdims=True), 1e-9)
        return at, ahead, np.stack([-ahead[..., 1], ahead[..., 0]], axis=-1)

    def locate(self, xz) -> Tuple[float, float]:
        """``(s, left)`` of a place on the map."""
        xz = np.asarray(xz, dtype=float)
        i = int(np.argmin(np.hypot(self.points[:, 0] - xz[0], self.points[:, 1] - xz[1])))
        rel = xz - self.points[i]
        ahead = self.ahead[i]
        return float(self.s[i] + rel @ ahead), float(rel @ np.array([-ahead[1], ahead[0]]))


class Scenario:
    """A level put out on a track world; it moves its people every step."""

    def __init__(self, name, world, seed: int = 0) -> None:
        self.level = level = level_of(name, seed)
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
        # A scene's places follow the car's way through its world, whatever its shape.
        self.way: Optional[_Way] = _Way(world.route) if level.world else None
        self.world = world
        self.debris = None                                    # its junk and potholes, once put out
        self.holes = None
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
        self.walk_s = np.array([p.s for p in w], dtype=float)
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
        if self.way is not None:
            at, _, to_left = self.way.frame(s)
            return at + left[..., None] * to_left
        return self.origin + s[..., None] * self.fwd + left[..., None] * self.left

    def locate(self, xz) -> Tuple[float, float]:
        """``(s, left)`` of a place on the map: how far along the car's way, and left of its line."""
        if self.way is not None:
            return self.way.locate(xz)
        rel = np.asarray(xz, dtype=float) - self.origin
        return float(rel @ self.fwd), float(rel @ self.left)

    def ahead(self, s) -> np.ndarray:
        """The way the road goes at ``s``, as a unit ``(x, z)``; and with it, which way is left."""
        if self.way is not None:
            _, ahead, to_left = self.way.frame(s)
            return ahead, to_left
        shape = np.shape(s) + (2,)
        return np.broadcast_to(self.fwd, shape), np.broadcast_to(self.left, shape)

    def _ground(self, x: float, z: float) -> float:
        """The height of the road (a bridge's deck, where there is one) or the ground at a place."""
        surface = getattr(getattr(self.world, "built", None), "surface", None)
        y = float(self.terrain.get_height(float(x), float(z)))
        if surface is not None:
            hit = surface.query(float(x), float(z), True, None, y)
            if hit is not None and hit[1]:
                return float(hit[0])
        return y

    def furnish(self, world) -> None:
        """Stand the level's things on the track: drawn, and solid (as roadside sites); and
        lay out a scene's junk and potholes."""
        meshes = []
        for thing in self.level.things:
            x, z = self.point(thing.s, thing.left)
            y = float(world.terrain.get_height(float(x), float(z))) + 0.01
            meshes.append(_MESH[thing.kind](np.array([x, y, z])))
            world.sites.append((thing.kind, float(x), y, float(z)))
        if meshes:
            world.streetscape = np.concatenate([world.streetscape, np.vstack(meshes).astype("f4")])
        level = self.level
        if level.junk:
            from . import debris

            by_name = {k.name: k for k in debris.KINDS}
            rng = np.random.default_rng([self.seed & 0xFFFFFFFF, 6029])
            items = []
            for junk in level.junk:
                x, z = self.point(junk.s, junk.left)
                ahead, _ = self.ahead(junk.s)
                yaw = math.atan2(float(ahead[0]), float(ahead[1])) - math.radians(junk.turn)
                items.append(debris.make(by_name[junk.kind], rng, (float(x), self._ground(x, z) + 0.005, float(z)), yaw))
            self.debris = debris.Debris(items, "some")
            world.debris, world.debris_radar = self.debris.mesh(), self.debris.radar_vertices()
            world.debris_boxes = self.debris.solid()
            world._meshes = None
        from .holes import SHALLOW, Holes

        # (As in any world: a dip shallower than that is no hole, neither avoided nor counted.)
        holes = [h for h in level.holes if h.depth >= SHALLOW]
        if holes:
            xz = self.point([h.s for h in holes], [h.left for h in holes]).reshape(-1, 2)
            ahead, _ = self.ahead(np.array([h.s for h in holes]))
            ahead = np.asarray(ahead, dtype=float).reshape(-1, 2)
            self.holes = Holes(xz[:, 0], xz[:, 1], np.arctan2(ahead[:, 0], ahead[:, 1]),
                               np.array([0.5 * h.length for h in holes]),
                               np.array([0.5 * h.width for h in holes]), np.array([h.depth for h in holes]))
            # Drawn, so that a scene can be watched: a dark patch the size of each on the road
            # (darker the deeper), with what lies in the road.  Nothing a sensor gets a return from.
            rows = []
            around = np.linspace(0.0, 2.0 * math.pi, 17)
            for i in range(len(self.holes)):
                fwd = np.array([math.sin(self.holes.yaw[i]), math.cos(self.holes.yaw[i])])
                across = np.array([fwd[1], -fwd[0]])
                rim = (np.array([self.holes.x[i], self.holes.z[i]])
                       + np.outer(np.cos(around) * self.holes.half_len[i], fwd)
                       + np.outer(np.sin(around) * self.holes.half_wid[i], across))
                shade = float(np.clip(0.16 - 0.9 * self.holes.depth[i], 0.02, 0.14))
                y = self._ground(self.holes.x[i], self.holes.z[i]) + 0.02
                for a, b in zip(rim[:-1], rim[1:]):
                    for x, z in ((self.holes.x[i], self.holes.z[i]), a, b, (self.holes.x[i], self.holes.z[i]), b, a):
                        rows.append((x, y, z, 0.0, 1.0, 0.0, shade, shade, 0.9 * shade, 1.0))
            patches = np.asarray(rows, dtype="f4")
            had = getattr(world, "debris", None)
            world.debris = patches if had is None or not len(had) else np.concatenate([np.asarray(had, dtype="f4"), patches])
            radar = getattr(world, "debris_radar", None)
            world.debris_radar = np.concatenate([np.zeros(0, dtype=bool) if radar is None else np.asarray(radar, dtype=bool),
                                                 np.zeros(len(patches), dtype=bool)])
            world._meshes = None

    def start(self):
        """Where a scene's car begins: ``(x, z), yaw, speed``; None where the level does not say."""
        begin = self.level.start
        if begin is None:
            return None
        ahead, _ = self.ahead(begin.s)
        yaw = math.atan2(float(ahead[0]), float(ahead[1])) - math.radians(begin.turn)
        return self.point(begin.s, begin.left), yaw, float(begin.speed)

    def attach(self, traffic) -> None:
        """Hand the level's people to ``traffic``, which draws them and lets them be hit;
        and a scene's vehicles, standing and driving."""
        self.traffic = traffic
        traffic.script_people([p.klass for p in self.level.walkers], seed=self.seed)
        self._place(0.0)
        level = self.level
        if level.parked:
            xz = self.point([p.s for p in level.parked], [p.left for p in level.parked]).reshape(-1, 2)
            ahead, _ = self.ahead(np.array([p.s for p in level.parked]))
            ahead = np.asarray(ahead, dtype=float).reshape(-1, 2) * np.array([[float(p.facing)] for p in level.parked])
            traffic.leave_parked([p.kind for p in level.parked], xz[:, 0], xz[:, 1],
                                 [self._ground(x, z) for x, z in xz], np.arctan2(ahead[:, 0], ahead[:, 1]),
                                 [p.hazard for p in level.parked], seed=self.seed)
        if level.drivers:
            xz = self.point([d.s for d in level.drivers], [d.left for d in level.drivers]).reshape(-1, 2)
            traffic.put_drivers(xz[:, 0], xz[:, 1], [d.speed for d in level.drivers], [d.cap for d in level.drivers])

    def wildlife(self, world):
        """The level's animals, put where it says (``None`` when it has none)."""
        animals = self.level.animals
        if not animals:
            return None
        from .wildlife import Placement, Wildlife

        out = []
        for a in animals:
            x, z = self.point(a.s, a.left)
            ahead, _ = self.ahead(a.s)
            yaw = math.atan2(float(ahead[0]), float(ahead[1])) - math.radians(a.turn)
            to = tuple(float(v) for v in self.point(a.s, a.to)) if a.to is not None else None
            y = self._ground(x, z) + a.height if a.height is not None else None
            out.append(Placement(a.species, float(x), float(z), yaw, a.act, to, a.speed, a.go, y, a.seed, a.temper))
        return Wildlife.of(world, self.seed, animals=out)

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
        nose = self.locate(car)[0] + 0.5 * length
        if self.level.slow is not None:
            self._keep_slow(car)
        if self.level.vehicles:
            self._watch_lane_changes(env, car, dt)
        if self.n:
            self._walk(nose, car, heading, length, width, dt)
        # The nearest the car came to anyone or anything.
        if self.n:
            s = self.walk_s
            gap = self._gap(self.point(s, self.at), car, heading, 0.5 * length, 0.5 * width) - self.traffic.wradius
            self.closest = min(self.closest, float(np.min(gap)))
        if self._things is not None:
            gap = self._gap(self._things, car, heading, 0.5 * length, 0.5 * width) - self._thing_size
            self.closest = min(self.closest, float(np.min(gap)))
        wildlife = getattr(env, "wildlife", None)
        if wildlife is not None and len(wildlife):
            low = wildlife.alt < 2.2
            if low.any():
                xz = np.column_stack([wildlife.x[low], wildlife.z[low]])
                gap = self._gap(xz, car, heading, 0.5 * length, 0.5 * width) - wildlife.half_wid[low]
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

        left = self.locate(car)[1]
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
        direction = facing[:, None] * np.asarray(self.ahead(self.walk_s)[1], dtype=float).reshape(self.n, 2)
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
        reached = self.locate(np.array([position[0], position[2]]))[0]
        crash = getattr(env, "crash", None)
        finished = reached >= self.level.finish
        return {"level": self.level.name,
                "passed": finished and crash is None and self.closest >= 0.0 and self.squeezed == 0.0
                and self.time <= self.level.limit, "squeezed": round(self.squeezed, 1),
                "finished": finished, "crash": getattr(crash, "kind", None), "time": round(self.time, 1),
                "reached": round(reached, 1), "closest": round(self.closest, 2)}


def scenario_names() -> tuple:
    return tuple(LEVELS)


__all__ = ["Driver", "Hole", "Junk", "LEVELS", "Level", "Parked", "Scenario", "Start", "Thing", "Walker",
           "level_of", "scenario_names", "template_for"]
