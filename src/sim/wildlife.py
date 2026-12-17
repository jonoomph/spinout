"""Animals and birds about the roads: one controller for all of them.

    wildlife = Wildlife.of(world, seed, "some")      # or a level of :data:`LEVELS`, or "random"
    wildlife.step(dt, time, ego)                     # once a step, with the player's car
    wildlife.boxes()                                 # as the truth view takes road users
    wildlife.struck(...)                             # the animal the car is touching, if any

Nothing here knows about traffic.  An animal lives somewhere (a field, a yard, a
pond's edge, under a tree) and goes through the same few phases whatever it is:

  idle     standing, looking about, grazing or pecking, now and then
  wander   walking somewhere near home; for some, over the road
  alert    a car has been noticed: head up, watching it
  frozen   too frightened to move (in the road, as often as not)
  flee     running: away from the car mostly, but any way at all for some,
           the car's way included, changing its mind as it goes
  hide     crouched, still, until it has calmed down (a turtle in its shell)
  walk off out of the road, when a car has stood over it long enough

Birds have their own: ``take off`` (a moment, longer for a big bird), ``fly`` to a
perch or a patch of ground away from the car, ``land``, ``perch`` (on a wire, a pole,
a sign, a roof edge) and ``soar`` (circling high up).  Big birds like the road; they
are slow to leave it and some will not fly at all, but walk off it instead.

What each species does, and each animal of it, comes from ``actors/animals.py``:
its kind's ways and its own temperament.  Everything is drawn from the seed, so the
same drive has the same animals doing the same things.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fast import clip, isin
from .actors.animals import (
    BIRDS, GAITS, KINDS, AnimalSpec, Temperament, build_animal, loop_rate, random_animal_spec, random_temperament,
)

#: The kind of thing an animal is, as radar, lidar and the truth view report it.
ANIMAL = 9
UID_BASE = 500000

IDLE, WANDER, ALERT, FROZEN, FLEE, HIDE, WALKOFF, TAKEOFF, FLY, LAND, PERCH, SOAR = range(12)
STATE_NAMES = ("idle", "wander", "alert", "frozen", "flee", "hide", "walk off", "take off", "fly", "land", "perch", "soar")
GAIT = {name: k for k, name in enumerate(GAITS)}

#: How many animals and birds a drive has, per kilometre of road.
LEVELS = {"none": 0.0, "few": 0.45, "some": 1.0, "many": 2.2}
LEVEL_CHANCE = {"none": 0.12, "few": 0.38, "some": 0.35, "many": 0.15}
ANIMALS_PER_KM, BIRDS_PER_KM = 4.0, 7.0
MOST_ANIMALS, MOST_BIRDS = 50, 70
ACTIVE = 260.0                  # metres from the car within which anything moves
DECIDE_EVERY = 3                # steps between one animal's looks at the car
MODELS_PER_SPECIES = 2

# How common each species is, by where the drive is.
TOWN_ANIMALS = {"dog": 3.0, "cat": 3.0, "squirrel": 4.0, "iguana": 0.25, "bearded_dragon": 0.25, "turtle": 0.3,
                "frog": 0.3}
COUNTRY_ANIMALS = {"dog": 1.8, "cat": 1.2, "squirrel": 2.0, "cow": 3.0, "sheep": 2.5, "moose": 0.8, "buffalo": 0.5,
                   "turtle": 1.4, "frog": 0.6, "alligator": 0.12, "iguana": 0.1, "bearded_dragon": 0.08}
POND_ANIMALS = {"turtle": 2.0, "frog": 3.0, "alligator": 0.4}
TOWN_BIRDS = {"crow": 3.0, "dove": 4.0, "songbird": 4.0, "robin": 2.0, "vulture": 0.3, "hawk": 0.4}
COUNTRY_BIRDS = {"crow": 3.0, "dove": 2.0, "songbird": 3.0, "robin": 2.0, "vulture": 2.0, "hawk": 2.0}
HERDS = {"cow": (2, 7), "sheep": (3, 9), "buffalo": (2, 6), "duck": (2, 6), "crow": (1, 4), "vulture": (2, 6),
         "dove": (2, 6), "songbird": (2, 8), "robin": (1, 2), "moose": (1, 2), "dog": (1, 2), "frog": (1, 3)}


@dataclass
class Placement:
    """One animal put somewhere on purpose (a scene): ``species`` at ``x, z`` facing ``yaw``.

    ``act`` is what it starts doing: ``"idle"``, ``"cross"`` (walking to ``to``, a point,
    at ``speed``, once the car is within ``go`` metres), ``"perch"`` (at height ``y``)
    or ``"soar"``.  ``temper`` overrides any of its :class:`~src.sim.actors.animals.Temperament`.
    """

    species: str
    x: float
    z: float
    yaw: float = 0.0
    act: str = "idle"
    to: Optional[Tuple[float, float]] = None
    speed: Optional[float] = None
    go: float = 1e9
    y: Optional[float] = None
    seed: int = 0
    temper: Optional[dict] = None


class _Roads:
    """Where the roads are, for asking how far from one a point is and which way is off it."""

    def __init__(self, built) -> None:
        from scipy.spatial import cKDTree

        points, dirs, half, edges = [], [], [], []
        for key, b in built.edges.items():
            points.append(b.centers)
            dirs.append(b.dirs)
            half.append(np.full(len(b.centers), b.edge.spec.half_width))
            edges.append(b)
        self.edges = edges
        self.points = np.vstack(points) if points else np.zeros((1, 2)) + 1e9
        self.dirs = np.vstack(dirs) if dirs else np.zeros((1, 2))
        self.half = np.concatenate(half) if half else np.zeros(1)
        self.tree = cKDTree(self.points)
        lengths = np.array([max(float(b.s[-1] - b.s[0]), 0.0) if len(b.s) else 0.0 for b in edges])
        self.weights = lengths / lengths.sum() if lengths.sum() > 0 else None

    def near(self, x: float, z: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """How far ``(x, z)`` is from the nearest road's edge (negative: on it), its half width,
        the way along it and the way off it towards the point."""
        _, i = self.tree.query((x, z))
        p, d = self.points[i], self.dirs[i]
        left = np.array([-d[1], d[0]])
        across = float(np.dot(np.array([x, z]) - p, left))
        out = left if across >= 0.0 else -left
        return abs(across) - float(self.half[i]), float(self.half[i]), d, out

    def sample(self, rng) -> Tuple[np.ndarray, np.ndarray, float]:
        """A random point on a road: its centre, the way along, its half width."""
        b = self.edges[int(rng.choice(len(self.edges), p=self.weights))]
        i = int(rng.integers(len(b.centers)))
        return b.centers[i].astype(float), b.dirs[i].astype(float), float(b.edge.spec.half_width)


class Wildlife:
    """Every animal and bird of a drive.  See the module docstring."""

    def __init__(self, world, specs: Sequence[AnimalSpec], tempers: Sequence[Temperament], place: Sequence[dict],
                 seed: int = 0) -> None:
        self.world = world
        self.seed = int(seed)
        self.terrain = world.terrain
        self.roads = _Roads(world.built)
        self.time = 0.0
        self.tick = 0
        self.events: List[dict] = []
        # The meshes: a couple of each species, every animal of it one of them, in its own colours.
        self.specs: List[AnimalSpec] = list(specs)
        n = self.n = len(place)
        f = lambda value=0.0: np.full(n, value, dtype=float)
        self.model = np.array([p["model"] for p in place], dtype=np.int64)
        self.species = [self.specs[k].species for k in self.model]
        self.bird = np.array([s in BIRDS for s in self.species], dtype=bool)
        self.temper = list(tempers)
        self.x, self.z = f(), f()
        self.y, self.alt = f(), f()                  # ground under it; height above that (birds)
        self.yaw, self.pitch, self.roll = f(), f(), f()
        self.speed, self.want, self.vy = f(), f(), f()
        self.heading = f()                           # the way it wants to go
        self.vx, self.vz = f(), f()
        self.state = np.zeros(n, dtype=np.int64)
        self.timer, self.phase = f(), f()
        self.gait = np.zeros(n, dtype=np.int64)
        self.graze = np.zeros(n, dtype=bool)
        self.glide = np.zeros(n, dtype=bool)
        self.tx, self.tz, self.ty = f(), f(), f()   # where it is going (and how high, flying)
        self.hx, self.hz = f(), f()                  # home
        self.go = f(1e9)                             # the car this near sets it off (scenes)
        self.heedless = np.zeros(n, dtype=bool)      # crossing for a scene, minding nothing until over
        self.cross_v = f()                           # ...at this speed
        self.perch = np.full(n, -1, dtype=np.int64)
        self.annoyed = f()                           # how long a car has stood over it
        self.gone = np.zeros(n, dtype=bool)          # hit by the car: out of the world
        self.next_turn = f()
        self.jink = f()                              # until when it is jinking: turning its hardest
        self.soar = np.zeros((n, 4))                 # centre x, z, radius, height of a circling bird
        self.coat, self.marking = np.zeros((n, 3)), np.zeros((n, 3))
        self.half_len, self.half_wid, self.height = f(), f(), f()
        self.uid = np.arange(n, dtype=np.int64) + UID_BASE
        self.rngs = [np.random.default_rng([self.seed & 0xFFFFFFFF, 7907, i]) for i in range(n)]
        self.rate = np.zeros((len(self.specs), len(GAITS)))         # loops a second, for the loops not tied to speed
        for k, spec in enumerate(self.specs):
            for g, name in enumerate(GAITS):
                self.rate[k, g] = loop_rate(spec, name, 0.0)
        # Walking and running loops go by speed: ``base * (speed / pace) ** power`` (see ``cadence``).
        self.cadence = np.array([[_cadence(spec, "walk"), _cadence(spec, "run")] for spec in self.specs]).reshape(-1, 2, 3)
        self.perches = np.zeros((0, 5))
        self.perch_taken = np.zeros(0, dtype=bool)
        self.small = self.half_len < 0.6
        self.t_walk = np.array([t.walk for t in self.temper], dtype=float).reshape(n)
        self.t_takeoff = np.array([t.takeoff for t in self.temper], dtype=float).reshape(n)
        self._ego = None
        self._ego_v = np.zeros(2)
        for i, p in enumerate(place):
            self._put(i, p)
        self.small = self.half_len < 0.6

    # -- making one -------------------------------------------------------------------------

    @classmethod
    def of(cls, world, seed: int = 0, level="random", animals: Optional[Sequence["Placement"]] = None) -> Optional["Wildlife"]:
        """The animals of ``world`` at ``level`` (a name of :data:`LEVELS`, "random", or a share);
        or, given ``animals``, those and no others."""
        from .roads.powerlines import perches as perch_sites

        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7901])
        if animals is not None:
            return cls._scripted(world, seed, animals)
        if level is None or level is False:
            return None
        if level == "random":
            names = list(LEVEL_CHANCE)
            level = names[int(rng.choice(len(names), p=np.array([LEVEL_CHANCE[k] for k in names])))]
        share = LEVELS[level] if isinstance(level, str) else float(level)
        if share <= 0.0 or not world.built.edges:
            return None
        km = world.network.total_length() / 1000.0
        town = world.network.template == "town"
        ponds = list(getattr(world, "ponds", ()) or ())
        sites = perch_sites(world)
        n_animals = int(min(MOST_ANIMALS, round(share * km * ANIMALS_PER_KM * float(rng.uniform(0.7, 1.3)))))
        n_birds = int(min(MOST_BIRDS, round(share * km * BIRDS_PER_KM * float(rng.uniform(0.7, 1.3)))))
        if world.network.template == "interchange":
            n_animals = n_animals // 2
        weights = dict(TOWN_ANIMALS if town else COUNTRY_ANIMALS)
        if ponds:
            for k, w in POND_ANIMALS.items():
                weights[k] = weights.get(k, 0.0) + w * min(len(ponds), 3) / 3.0
        birds = dict(TOWN_BIRDS if town else COUNTRY_BIRDS)
        if ponds:
            birds["duck"] = 1.5 * min(len(ponds), 3)
        roads = _Roads(world.built)
        draft = _Draft(world, roads, rng, ponds, sites)
        for weights_of, count in ((weights, n_animals), (birds, n_birds)):
            names = list(weights_of)
            p = np.array([weights_of[k] for k in names], dtype=float)
            while draft.count(weights_of) < count:
                species = names[int(rng.choice(len(names), p=p / p.sum()))]
                lo, hi = HERDS.get(species, (1, 1))
                draft.add(species, int(rng.integers(lo, hi + 1)))
        return draft.make(cls, seed) if draft.place else None

    @classmethod
    def _scripted(cls, world, seed: int, animals: Sequence[Placement]) -> Optional["Wildlife"]:
        if not animals:
            return None
        specs, models, place, tempers = [], {}, [], []
        for k, a in enumerate(animals):
            key = (a.species, a.seed)
            if key not in models:
                models[key] = len(specs)
                specs.append(random_animal_spec(int(seed) * 7 + 1000 * k + a.seed + 1, a.species))
            temper = random_temperament(int(seed) * 7 + 31 * k + a.seed + 5, a.species)
            if a.temper:
                temper = Temperament(**{**temper.__dict__, **a.temper})
            tempers.append(temper)
            place.append({"model": models[key], "x": a.x, "z": a.z, "yaw": a.yaw, "act": a.act, "to": a.to,
                          "speed": a.speed, "go": a.go, "y": a.y})
        from .roads.powerlines import perches as perch_sites

        out = cls(world, specs, tempers, place, seed)
        out.perches = perch_sites(world)
        out.perch_taken = np.zeros(len(out.perches), dtype=bool)
        return out

    def _put(self, i: int, p: dict) -> None:
        spec = self.specs[self.model[i]]
        rng = self.rngs[i]
        t = self.temper[i]
        self.x[i], self.z[i] = float(p["x"]), float(p["z"])
        self.hx[i], self.hz[i] = self.x[i], self.z[i]
        self.yaw[i] = self.heading[i] = float(p.get("yaw", 0.0))
        self.y[i] = self._ground(self.x[i], self.z[i])
        self.half_len[i] = 0.5 * max(spec.length, 0.06)
        self.half_wid[i] = 0.5 * max(spec.width if spec.family != "bird" else 0.6 * spec.width, 0.04)
        self.height[i] = max(spec.height, 0.03)
        # Its own colours: its model's, a shade off, or another of its kind's coats.
        kind = KINDS[spec.species]
        coat = spec.coat if rng.random() < 0.5 else kind.coats[int(rng.integers(len(kind.coats)))]
        mark = spec.marking if rng.random() < 0.6 else kind.marks[int(rng.integers(len(kind.marks)))]
        self.coat[i] = clip(np.asarray(coat) * rng.uniform(0.88, 1.1), 0.02, 0.97)
        self.marking[i] = clip(np.asarray(mark) * rng.uniform(0.9, 1.08), 0.02, 0.97)
        self.phase[i] = rng.random()
        self.graze[i] = rng.random() < 0.5
        act = p.get("act", "idle")
        self.go[i] = float(p.get("go", 1e9))
        if act == "cross" and p.get("to") is not None:
            self.heedless[i] = True
            self.state[i] = IDLE if self.go[i] < 1e8 else WANDER
            self.timer[i] = 1e9 if self.go[i] < 1e8 else 0.0
            self.tx[i], self.tz[i] = p["to"]
            self.cross_v[i] = float(p["speed"] or t.walk)
            self.want[i] = 0.0 if self.go[i] < 1e8 else self.cross_v[i]
        elif act == "perch":
            self.state[i] = PERCH
            self.alt[i] = float(p["y"]) - self.y[i] if p.get("y") is not None else 6.0
            self.timer[i] = float(rng.uniform(20.0, 120.0))
        elif act == "soar":
            self.state[i] = SOAR
            self.soar[i] = (self.x[i], self.z[i], float(rng.uniform(18.0, 40.0)), float(rng.uniform(20.0, 45.0)))
            self.alt[i] = self.soar[i, 3]
            self.speed[i] = t.fly * 0.7
            self.glide[i] = True
        else:
            self.state[i] = IDLE
            self.timer[i] = float(rng.uniform(1.0, 8.0))
        self._gait(np.array([i]))

    def _ground(self, x: float, z: float) -> float:
        y = self.terrain.get_height(float(x), float(z), include_features=False)
        return float(y) if np.isfinite(y) else 0.0

    def __len__(self) -> int:
        return self.n

    # -- one step ---------------------------------------------------------------------------

    def step(self, dt: float, time: float, ego=None) -> None:
        """Move everything near the car on by ``dt`` seconds; ``ego`` is the car (``traffic.Ego``)."""
        self.time = float(time)
        if ego is not None:
            self._ego = ego
        if not self.n or dt <= 0.0:
            self.tick += 1
            return
        car = self._ego
        cx, cz = (float(car.position[0]), float(car.position[2])) if car is not None else (1e9, 1e9)
        near = np.flatnonzero((np.abs(self.x - cx) < ACTIVE) & (np.abs(self.z - cz) < ACTIVE))
        if near.size:
            if self.tick % DECIDE_EVERY == 0 or dt > 0.05:
                # Those far from the car look about less often: nothing there is in a hurry.
                far = (np.abs(self.x[near] - cx) > 90.0) | (np.abs(self.z[near] - cz) > 90.0)
                slow = (self.tick // DECIDE_EVERY) % 4 == 0
                every = DECIDE_EVERY * dt if dt <= 0.05 else dt
                for i, distant in zip(near, far):
                    if distant and not slow:
                        continue
                    self._decide(int(i), car, every * (4.0 if distant else 1.0))
            self._move(near, dt)
        self.tick += 1

    # What each does, a few times a second.
    def _decide(self, i: int, car, dt: float) -> None:
        t, rng = self.temper[i], self.rngs[i]
        state = int(self.state[i])
        self.timer[i] -= dt
        d, closing, v, rel = self._threat(i, car)
        scared = d - max(closing, 0.0) * 1.3          # how near the car will soon be
        if self.bird[i]:
            self._decide_bird(i, car, dt, d, scared, v, rel)
            return
        # A scene's animal that waits for the car before it sets off over the road, and then
        # goes, whatever the car does, until it is over.
        if self.heedless[i]:
            if state == IDLE and self.go[i] < 1e8:
                if d < self.go[i]:
                    self.go[i] = 1e9
                    self.state[i], self.timer[i], self.want[i] = WANDER, 0.0, self.cross_v[i]
                    self.heading[i] = math.atan2(self.tx[i] - self.x[i], self.tz[i] - self.z[i])
                return
            if math.hypot(self.tx[i] - self.x[i], self.tz[i] - self.z[i]) < 0.2:
                self.heedless[i] = False
                self.state[i], self.timer[i], self.want[i] = IDLE, float(rng.uniform(2.0, 6.0)), 0.0
            else:
                self.heading[i] = math.atan2(self.tx[i] - self.x[i], self.tz[i] - self.z[i])
            return
        if self._dodge(i, car, d, closing, rel):
            return
        self._patience(i, car, d, v, dt)
        state = int(self.state[i])
        if state == WALKOFF:
            off, _, _, _ = self.roads.near(self.x[i], self.z[i])
            if off > 1.0 + self.half_len[i] or self.timer[i] <= 0.0:
                self.state[i], self.timer[i], self.want[i] = HIDE, float(rng.uniform(2.0, 6.0)), 0.0
            return
        if state in (IDLE, WANDER):
            notice = t.notice * (0.6 + v / 20.0)
            if (not t.calm and scared < notice) or d < 3.0 + 0.5 * v:
                self.state[i], self.timer[i] = ALERT, t.reaction
                self.want[i] = 0.0
                self.heading[i] = math.atan2(-rel[0], -rel[1])     # faces the car
                return
            if state == IDLE and self.timer[i] <= 0.0:
                self._wander(i)
            elif state == WANDER and (math.hypot(self.tx[i] - self.x[i], self.tz[i] - self.z[i]) < 0.4 * self.half_len[i] + 0.15):
                self.state[i], self.timer[i], self.want[i] = IDLE, float(rng.uniform(2.0, 12.0)), 0.0
                self.graze[i] = rng.random() < 0.55
            elif state == WANDER:
                self.heading[i] = math.atan2(self.tx[i] - self.x[i], self.tz[i] - self.z[i])
            return
        if state == ALERT:
            self.heading[i] = math.atan2(-rel[0], -rel[1])
            if self.timer[i] > 0.0:
                return
            flee = t.flee * (0.6 + v / 15.0)
            if scared < flee or d < 0.5 * flee:
                self._scare(i, rel)
            elif scared > 1.4 * t.notice * (0.6 + v / 20.0) and closing <= 0.5:
                self.state[i], self.timer[i] = IDLE, float(rng.uniform(1.0, 4.0))
            return
        if state == FROZEN:
            if self.timer[i] <= 0.0:
                if d < 1.2 * t.flee and rng.random() < 0.7:
                    self._run(i, rel, any_way=True)
                else:
                    self.state[i], self.timer[i] = IDLE, float(rng.uniform(2.0, 6.0))
            return
        if state == FLEE:
            if self.timer[i] <= 0.0:
                self.state[i], self.timer[i], self.want[i] = HIDE, float(rng.uniform(2.0, 9.0)), 0.0
            elif t.zigzag > 0.0 and self.time >= self.next_turn[i]:
                self.heading[i] += float(rng.normal(0.0, 1.1))
                self.next_turn[i] = self.time + float(rng.exponential(1.0 / t.zigzag))
            return
        if state == HIDE:
            if d < t.flee and self.species[i] == "turtle":
                self.timer[i] = max(self.timer[i], float(rng.uniform(3.0, 8.0)))      # stays in while the car is by
            if self.timer[i] <= 0.0:
                self.state[i], self.timer[i] = IDLE, float(rng.uniform(1.0, 5.0))
                if self.go[i] >= 1e8 and math.hypot(self.tx[i] - self.x[i], self.tz[i] - self.z[i]) > 1.0 \
                        and self.species[i] == "turtle":
                    self.state[i] = WANDER                                         # back to its crossing
            return

    def _threat(self, i: int, car) -> Tuple[float, float, float, Tuple[float, float]]:
        """How far the car is (from its nearest end), how fast it is coming, its speed, and where it is."""
        if car is None:
            return 1e9, 0.0, 0.0, (1e9, 1e9)
        rx, rz = self.x[i] - float(car.position[0]), self.z[i] - float(car.position[2])
        dist = math.hypot(rx, rz)
        vx, vz = float(car.velocity[0]), float(car.velocity[2])
        v = math.hypot(vx, vz)
        closing = (vx * rx + vz * rz) / max(dist, 0.1)
        dy = self.y[i] + self.alt[i] - float(car.position[1])
        return max(math.hypot(dist, dy) - 0.5 * float(getattr(car, "length", 4.6)), 0.0), closing, v, (rx, rz)

    def _patience(self, i: int, car, d: float, v: float, dt: float) -> None:
        """A car standing over an animal in the road long enough moves it off."""
        if car is None or self.state[i] in (FLEE, WALKOFF, TAKEOFF, FLY, LAND, PERCH, SOAR):
            self.annoyed[i] = 0.0
            return
        if d >= 16.0 or v >= 2.5:
            self.annoyed[i] = max(self.annoyed[i] - dt, 0.0)
            return
        off, _, _, out = self.roads.near(self.x[i], self.z[i])
        if off < 0.5:
            self.annoyed[i] += dt
        else:
            self.annoyed[i] = max(self.annoyed[i] - dt, 0.0)
        # (A bird that will fly puts up with a car creeping up on it for less long, and goes up.)
        if self.bird[i] and not self.temper[i].stubborn and self.annoyed[i] > 0.4 * self.temper[i].patience:
            self.annoyed[i] = 0.0
            self.state[i], self.timer[i] = TAKEOFF, self.temper[i].takeoff
            return
        if self.annoyed[i] > self.temper[i].patience:
            self.annoyed[i] = 0.0
            self.state[i] = WALKOFF
            self.heading[i] = math.atan2(out[0], out[1])
            self.want[i] = self.temper[i].walk * (1.4 if self.bird[i] else 1.0)
            self.timer[i] = 12.0

    def _wander(self, i: int) -> None:
        t, rng = self.temper[i], self.rngs[i]
        spec = self.specs[self.model[i]]
        reach = max(2.0, 8.0 * spec.length + 2.0)
        if rng.random() < t.roams * 0.5:
            # Over the road: the far side of the nearest road, about as far from it as here.
            off, half, along, out = self.roads.near(self.x[i], self.z[i])
            back = -out * (2.0 * (off + half) + float(rng.uniform(1.0, 6.0)))
            tx, tz = self.x[i] + back[0] + along[0] * rng.normal(0.0, 3.0), self.z[i] + back[1] + along[1] * rng.normal(0.0, 3.0)
            if math.hypot(tx - self.hx[i], tz - self.hz[i]) < 60.0:
                self.hx[i], self.hz[i] = tx, tz
        else:
            a = float(rng.uniform(0.0, 2.0 * math.pi))
            r = reach * math.sqrt(float(rng.random()))
            tx, tz = self.hx[i] + r * math.sin(a), self.hz[i] + r * math.cos(a)
        if not self._clear(tx, tz):
            self.timer[i] = float(rng.uniform(1.0, 4.0))
            return
        self.tx[i], self.tz[i] = tx, tz
        self.state[i], self.want[i] = WANDER, t.walk * float(rng.uniform(0.7, 1.1))
        self.heading[i] = math.atan2(tx - self.x[i], tz - self.z[i])

    def _clear(self, x: float, z: float) -> bool:
        if not (2.0 < x < self.terrain.width - 2.0 and 2.0 < z < self.terrain.height - 2.0):
            return False
        return not any(p.contains(x, z, 0.0) for p in (getattr(self.world, "ponds", ()) or ()))

    def _dodge(self, i: int, car, d: float, closing: float, rel) -> bool:
        """At the last moment, an animal running at the car swerves away from it, or freezes.

        Frightened, it may bolt any way, the car's included; but one a metre or two from the car
        (more, the faster they are closing) mostly jinks sideways off the car's line and keeps
        going.  Now and then (as often as its kind freezes in a fright) it stops dead instead,
        right in front of the car, which must stop for it or go round."""
        if car is None or self.speed[i] < 0.4 or self.state[i] == FROZEN:
            return False
        dist = math.hypot(rel[0], rel[1])
        if dist < 1e-3:
            return False
        ux, uz = rel[0] / dist, rel[1] / dist                 # from the car to it
        h = float(self.yaw[i])
        towards = -(math.sin(h) * ux + math.cos(h) * uz)       # share of its own pace towards the car
        if towards < 0.2:
            return False
        together = max(closing, 0.0) + towards * float(self.speed[i])
        if d > 1.5 + 0.35 * together:
            return False
        rng = self.rngs[i]
        if rng.random() < float(self.temper[i].freeze):
            # Stops dead where it is, facing the car, and stays put a while.
            self.state[i], self.timer[i], self.want[i] = FROZEN, float(rng.uniform(2.0, 6.0)), 0.0
            self.heading[i] = math.atan2(-rel[0], -rel[1])
            return True
        vx, vz = float(car.velocity[0]), float(car.velocity[2])
        v = math.hypot(vx, vz)
        fx, fz = (vx / v, vz / v) if v > 0.5 else (math.sin(float(car.yaw)), math.cos(float(car.yaw)))
        # Square off the car's line, on its own side of it, and a little away.
        px, pz = (fz, -fx) if fz * ux - fx * uz > 0.0 else (-fz, fx)
        ax, az = px + 0.5 * ux, pz + 0.5 * uz
        # It turns hard, quicker than it ever turns otherwise, but it turns: it does not face the
        # new way in an instant.
        self.heading[i] = math.atan2(ax, az)
        self.jink[i] = self.time + 0.6
        self.state[i] = FLEE
        self.timer[i] = max(float(self.timer[i]), 1.0)
        self.want[i] = max(float(self.want[i]), self.temper[i].run * 0.8)
        self.next_turn[i] = self.time + 1.0                    # (no zigzag straight back into it)
        return True

    def _scare(self, i: int, rel) -> None:
        t, rng = self.temper[i], self.rngs[i]
        if self.species[i] == "turtle":
            self.state[i], self.timer[i], self.want[i] = HIDE, float(rng.uniform(4.0, 12.0)), 0.0
            return
        if rng.random() < t.freeze:
            self.state[i], self.timer[i], self.want[i] = FROZEN, float(rng.uniform(1.5, 6.0)), 0.0
            return
        self._run(i, rel, any_way=rng.random() < t.toward)

    def _run(self, i: int, rel, any_way: bool = False) -> None:
        t, rng = self.temper[i], self.rngs[i]
        away = math.atan2(rel[0], rel[1])
        self.heading[i] = float(rng.uniform(-math.pi, math.pi)) if any_way else away + float(rng.uniform(-1.0, 1.0))
        self.state[i], self.timer[i] = FLEE, float(rng.uniform(1.5, 4.5))
        self.want[i] = t.run * float(rng.uniform(0.75, 1.0))
        self.next_turn[i] = self.time + (float(rng.exponential(1.0 / t.zigzag)) if t.zigzag > 0 else 1e9)

    # Birds.
    def _decide_bird(self, i: int, car, dt: float, d: float, scared: float, v: float, rel) -> None:
        t, rng = self.temper[i], self.rngs[i]
        state = int(self.state[i])
        if state in (IDLE, WANDER, ALERT, HIDE, WALKOFF):
            self._patience(i, car, d, v, dt)
            state = int(self.state[i])
            flush = t.flee * (0.8 + v / 12.0)
            if state in (IDLE, WANDER) and (scared < flush or d < 2.5):
                self.state[i], self.timer[i], self.want[i] = ALERT, t.reaction * 0.5, 0.0
                return
            if state == IDLE and self.timer[i] <= 0.0:
                if rng.random() < 0.25:
                    self._fly_to(i, rel, far=True)
                else:
                    self._wander_bird(i)
            elif state == WANDER and math.hypot(self.tx[i] - self.x[i], self.tz[i] - self.z[i]) < 0.12:
                self.state[i], self.timer[i], self.want[i] = IDLE, float(rng.uniform(1.0, 8.0)), 0.0
                self.graze[i] = rng.random() < 0.6
            elif state == ALERT and self.timer[i] <= 0.0:
                if scared < flush or d < 4.0:
                    if t.stubborn:
                        # Will not fly: walks (hops) out of the car's way, side on to it.
                        if car is not None:
                            fx, fz = math.sin(car.yaw), math.cos(car.yaw)
                            side = 1.0 if (rel[0] * fz - rel[1] * fx) > 0.0 else -1.0
                            self.heading[i] = math.atan2(side * fz, -side * fx)
                        self.state[i], self.timer[i] = WALKOFF, float(rng.uniform(2.0, 5.0))
                        self.want[i] = t.walk * (2.5 if d < 4.0 else 1.2)
                    else:
                        self.state[i], self.timer[i] = TAKEOFF, t.takeoff
                else:
                    self.state[i], self.timer[i] = IDLE, float(rng.uniform(0.5, 3.0))
            elif state == WALKOFF and self.timer[i] <= 0.0:
                self.state[i], self.timer[i], self.want[i] = IDLE, float(rng.uniform(1.0, 5.0)), 0.0
            elif state == HIDE and self.timer[i] <= 0.0:
                self.state[i], self.timer[i] = IDLE, 1.0
            return
        if state == TAKEOFF and self.timer[i] <= 0.0:
            self._fly_to(i, rel)
            return
        if state == PERCH:
            spooked = d < 3.0 and abs(self.alt[i]) < 4.0
            if self.timer[i] <= 0.0 or spooked:
                if self.perch[i] >= 0:
                    self.perch_taken[self.perch[i]] = False
                    self.perch[i] = -1
                # Big birds and crows like the road: down to it now and then, when no car is near.
                if not spooked and rng.random() < 0.45 and d > 80.0 and self.species[i] in ("crow", "vulture", "dove", "hawk"):
                    self._land_on_road(i)
                else:
                    self._fly_to(i, rel, far=True)
            return
        if state == SOAR:
            return

    def _wander_bird(self, i: int) -> None:
        rng = self.rngs[i]
        a = float(rng.uniform(0.0, 2.0 * math.pi))
        r = float(rng.uniform(0.2, 1.6))
        self.tx[i], self.tz[i] = self.x[i] + r * math.sin(a), self.z[i] + r * math.cos(a)
        self.heading[i] = a
        self.state[i], self.want[i] = WANDER, self.temper[i].walk * float(rng.uniform(0.6, 1.0))

    def _fly_to(self, i: int, rel, far: bool = False) -> None:
        """Into the air, for a perch or ground away from the car (and, for ground birds, back later)."""
        t, rng = self.temper[i], self.rngs[i]
        away = math.atan2(rel[0], rel[1]) if abs(rel[0]) < 1e8 else float(rng.uniform(-math.pi, math.pi))
        target = None
        if len(self.perches) and self.species[i] != "duck" and rng.random() < 0.75:
            dx, dz = self.perches[:, 0] - self.x[i], self.perches[:, 2] - self.z[i]
            dist = np.hypot(dx, dz)
            ok = (dist > 6.0) & (dist < 90.0) & ~self.perch_taken
            if abs(rel[0]) < 1e8:
                # Not towards the car.
                ok &= (dx * rel[0] + dz * rel[1]) > -0.2 * dist * math.hypot(*rel)
            if self.specs[self.model[i]].kind.dims["body"] > 0.35:
                ok &= self.perches[:, 4] != 0                       # big birds keep off the wires
            choice = np.flatnonzero(ok)
            if len(choice):
                k = int(choice[int(rng.integers(len(choice)))])
                target = k
        if target is not None:
            self.perch[i] = target
            self.perch_taken[target] = True
            self.tx[i], self.tz[i] = self.perches[target, 0], self.perches[target, 2]
            self.ty[i] = self.perches[target, 1]
        else:
            heading = away + float(rng.uniform(-0.8, 0.8))
            r = float(rng.uniform(25.0, 70.0)) * (1.5 if far else 1.0)
            tx, tz = self.x[i] + r * math.sin(heading), self.z[i] + r * math.cos(heading)
            tx = float(clip(tx, 5.0, self.terrain.width - 5.0))
            tz = float(clip(tz, 5.0, self.terrain.height - 5.0))
            off, half, along, out = self.roads.near(tx, tz)
            if off < 1.0:
                tx, tz = tx + out[0] * (2.0 - off + float(rng.uniform(0.0, 8.0))), tz + out[1] * (2.0 - off)
            self.tx[i], self.tz[i] = tx, tz
            self.ty[i] = self._ground(tx, tz)
        self.state[i] = FLY
        self.timer[i] = 60.0
        self.heading[i] = math.atan2(self.tx[i] - self.x[i], self.tz[i] - self.z[i])
        self.want[i] = t.fly
        self.glide[i] = False
        self.vy[i] = 0.0

    def _land_on_road(self, i: int) -> None:
        rng = self.rngs[i]
        best = None
        for _ in range(6):
            c, d, half = self.roads.sample(rng)
            if math.hypot(c[0] - self.x[i], c[1] - self.z[i]) < 80.0:
                left = np.array([-d[1], d[0]])
                best = c + left * float(rng.uniform(-0.8, 0.8)) * half
                break
        if best is None:
            self._fly_to(i, (1e9, 1e9), far=True)
            return
        self.tx[i], self.tz[i] = float(best[0]), float(best[1])
        self.ty[i] = self._ground(best[0], best[1])
        self.state[i], self.timer[i], self.want[i] = FLY, 60.0, self.temper[i].fly
        self.heading[i] = math.atan2(self.tx[i] - self.x[i], self.tz[i] - self.z[i])

    # Moving them, all together.
    def _move(self, idx: np.ndarray, dt: float) -> None:
        bird = self.bird[idx]
        air = isin(self.state[idx], (FLY, LAND, TAKEOFF, SOAR))
        ground_ones = idx[~air]
        if ground_ones.size:
            self._walk(ground_ones, dt)
        flying = idx[air & bird]
        for i in flying:
            self._fly(int(i), dt)
        perched = idx[self.state[idx] == PERCH]
        for i in perched:
            k = int(self.perch[i])
            if k >= 0:
                self.x[i], self.z[i] = self.perches[k, 0], self.perches[k, 2]
                self.alt[i] = self.perches[k, 1] - self.y[i]
                self.heading[i] = self.yaw[i] = self.perches[k, 3]
            self.speed[i] = 0.0
            self.pitch[i] = self.roll[i] = 0.0
        if self.tick % DECIDE_EVERY == 0:
            self._gait(idx)
        spec_rate = self.rate[self.model[idx], self.gait[idx]]
        c = self.cadence[self.model[idx], (self.gait[idx] == GAIT["run"]).astype(int)]
        speedy = isin(self.gait[idx], (GAIT["walk"], GAIT["run"]))
        # (Stepping round where it stands goes at a slow walk's pace.)
        least = np.where(self._turning(idx), 0.4 * self.t_walk[idx], 0.05)
        rate = np.where(speedy, c[:, 0] * (np.maximum(self.speed[idx], least) / c[:, 2]) ** c[:, 1], spec_rate)
        self.phase[idx] = (self.phase[idx] + rate * dt) % 1.0

    def _walk(self, idx: np.ndarray, dt: float) -> None:
        # Turn towards where it wants to go, quickly for the small; get up to speed.
        small = self.small[idx]
        turn_rate = np.where(small, 7.0, 2.5) * np.where(self.jink[idx] > self.time, 2.5, 1.0)
        err = (self.heading[idx] - self.yaw[idx] + math.pi) % (2.0 * math.pi) - math.pi
        self.yaw[idx] = self.yaw[idx] + clip(err, -turn_rate * dt, turn_rate * dt)
        want = np.where(np.abs(err) > 1.6, 0.3 * self.want[idx], self.want[idx])
        accel = np.where(small, 12.0, 4.0)
        self.speed[idx] = self.speed[idx] + clip(want - self.speed[idx], -2.0 * accel * dt, accel * dt)
        self.speed[idx] = np.maximum(self.speed[idx], 0.0)
        fx, fz = np.sin(self.yaw[idx]), np.cos(self.yaw[idx])
        self.vx[idx], self.vz[idx] = fx * self.speed[idx], fz * self.speed[idx]
        go = self.speed[idx] > 0.0
        nx = clip(self.x[idx] + self.vx[idx] * dt, 1.0, self.terrain.width - 1.0)
        nz = clip(self.z[idx] + self.vz[idx] * dt, 1.0, self.terrain.height - 1.0)
        self.x[idx] = np.where(go, nx, self.x[idx])
        self.z[idx] = np.where(go, nz, self.z[idx])
        # The ground under each, looked up a quarter of the steps (each its own quarter).
        look = go & ((idx + self.tick) % 4 == 0)
        for i in idx[look]:
            self.y[i] = self._ground(self.x[i], self.z[i])
        self.alt[idx] = 0.0
        self.pitch[idx] = self.roll[idx] = 0.0
        self.vy[idx] = 0.0

    def _fly(self, i: int, dt: float) -> None:
        t = self.temper[i]
        spec = self.specs[self.model[i]]
        big = spec.kind.dims["body"] > 0.35
        state = int(self.state[i])
        if state == SOAR:
            cx, cz, r, h = self.soar[i]
            a = math.atan2(self.x[i] - cx, self.z[i] - cz) + self.speed[i] / max(r, 1.0) * dt
            nx, nz = cx + r * math.sin(a), cz + r * math.cos(a)
            self.vx[i], self.vz[i] = (nx - self.x[i]) / dt, (nz - self.z[i]) / dt
            self.x[i], self.z[i] = nx, nz
            self.yaw[i] = a + math.pi / 2.0
            self.roll[i] = -0.35
            self.y[i] = self._ground(nx, nz)
            self.alt[i] = h
            self.glide[i] = True
            return
        if state == TAKEOFF:
            # Getting off the ground: wings going before it rises, slowly for a big one.
            self.vy[i] = 0.0
            self.speed[i] = 0.0
            return
        dx, dz = self.tx[i] - self.x[i], self.tz[i] - self.z[i]
        flat = math.hypot(dx, dz)
        top = self.y[i] + self.alt[i]
        target_y = self.ty[i]
        cruise = max(target_y + 2.0, self.y[i] + (6.0 if big else 4.0) + min(flat * 0.15, 10.0))
        landing = flat < max(self.speed[i] ** 2 / 6.0, 3.0) + 2.0
        want_y = target_y if landing else cruise
        climb = 1.4 if big else 3.0
        self.vy[i] = float(clip((want_y - top) * 1.5, -2.5, climb))
        want = t.fly if not landing else max(min(t.fly, flat * 1.2), 0.8)
        accel = (t.fly / (2.5 if big else 1.0))
        self.speed[i] += float(clip(want - self.speed[i], -2.0 * accel * dt, accel * dt))
        heading = math.atan2(dx, dz) if flat > 0.05 else self.yaw[i]
        err = (heading - self.yaw[i] + math.pi) % (2.0 * math.pi) - math.pi
        turn = float(clip(err, -2.5 * dt, 2.5 * dt))
        self.yaw[i] += turn
        self.roll[i] = float(clip(-turn / dt * 0.25, -0.6, 0.6)) if dt > 0 else 0.0
        step = min(self.speed[i] * dt, flat)
        self.vx[i], self.vz[i] = math.sin(self.yaw[i]) * self.speed[i], math.cos(self.yaw[i]) * self.speed[i]
        self.x[i] += math.sin(self.yaw[i]) * step
        self.z[i] += math.cos(self.yaw[i]) * step
        self.y[i] = self._ground(self.x[i], self.z[i])
        top += self.vy[i] * dt
        self.alt[i] = max(top - self.y[i], 0.0)
        self.pitch[i] = -float(clip(math.atan2(self.vy[i], max(self.speed[i], 1.0)) * 0.6, -0.4, 0.4))   # nose up, climbing
        # Big birds glide when they can.
        if self.vy[i] < 0.5 and not landing and self.rngs[i].random() < 0.01:
            self.glide[i] = self.rngs[i].random() < t.glides
        if self.vy[i] > 0.8:
            self.glide[i] = False
        if flat < 0.15 and abs(top - target_y) < 0.25:
            self.speed[i] = self.vy[i] = 0.0
            self.pitch[i] = self.roll[i] = 0.0
            if self.perch[i] >= 0:
                self.state[i], self.timer[i] = PERCH, float(self.rngs[i].uniform(10.0, 90.0))
                self.alt[i] = target_y - self.y[i]
            else:
                self.alt[i] = 0.0
                self.state[i], self.timer[i] = IDLE, float(self.rngs[i].uniform(2.0, 10.0))
                self.hx[i], self.hz[i] = self.x[i], self.z[i]
        elif state == FLY and self.timer[i] <= 0.0:
            self.timer[i] = 30.0

    def _turning(self, idx: np.ndarray) -> np.ndarray:
        """Which of ``idx`` are on the ground and still turning to face the way they want."""
        err = (self.heading[idx] - self.yaw[idx] + math.pi) % (2.0 * math.pi) - math.pi
        grounded = ~isin(self.state[idx], (FLY, LAND, SOAR, TAKEOFF, PERCH, HIDE, FROZEN))
        return grounded & (np.abs(err) > 0.3)

    def _gait(self, idx: np.ndarray) -> None:
        """Which loop each plays, from what it is doing and how fast."""
        state = self.state[idx]
        speed = self.speed[idx]
        walk = self.t_walk[idx]
        g = np.where(self.graze[idx], GAIT["graze"], GAIT["idle"])
        g = np.where(isin(state, (ALERT, FROZEN, TAKEOFF)), GAIT["alert"], g)
        g = np.where(state == HIDE, GAIT["hide"], g)
        g = np.where(state == PERCH, GAIT["idle"], g)
        g = np.where((speed > 0.03) & ~isin(state, (FLY, LAND, SOAR)),
                     np.where(speed > 1.6 * walk, GAIT["run"], GAIT["walk"]), g)
        # Turning round where it stands, it steps round (not swivelling on the spot).
        g = np.where(self._turning(idx) & (speed <= 0.03), GAIT["walk"], g)
        g = np.where(isin(state, (FLY, LAND, SOAR)), np.where(self.glide[idx], GAIT["glide"], GAIT["fly"]), g)
        g = np.where((state == TAKEOFF) & (self.timer[idx] < 0.6 * self.t_takeoff[idx]),
                     GAIT["fly"], g)
        self.gait[idx] = g

    # -- reading it -------------------------------------------------------------------------

    def boxes(self, ceiling: float = 2.2) -> Dict[str, np.ndarray]:
        """Every animal on or near the ground (not one up on a wire or in the air) as boxes.

        ``flies`` is 1 for a bird on the ground and 2 for one taking off or in the air: that one is
        leaving, faster than a car, and is not one to wait for."""
        low = (self.alt < ceiling) & ~self.gone
        airborne = isin(self.state, (TAKEOFF, FLY, LAND, SOAR)) | (self.alt > 0.3)
        n = int(low.sum())
        return {
            "x": self.x[low], "z": self.z[low], "y": self.y[low] + self.alt[low], "yaw": self.yaw[low],
            "half_len": self.half_len[low], "half_wid": self.half_wid[low], "vx": self.vx[low], "vz": self.vz[low],
            "klass": np.full(n, ANIMAL, dtype=np.int64), "uid": self.uid[low], "turn": np.zeros(n),
            "signal": np.zeros(n), "height": self.height[low], "parked": np.zeros(n),
            "flies": np.where(self.bird[low], np.where(airborne[low], 2.0, 1.0), 0.0),
        }

    def struck(self, x: float, z: float, yaw: float, half_len: float, half_wid: float, bottom: float, top: float,
               wheels: Optional[np.ndarray] = None) -> Optional[int]:
        """The animal the car (a box on the ground) is touching, if any.

        One taller than the car's underside is hit by the car; one lower than that (a frog,
        a turtle, a sparrow) only by a wheel.
        """
        from .traffic.collide import _box_hits

        near = np.flatnonzero((np.abs(self.x - x) < half_len + 3.0) & (np.abs(self.z - z) < half_len + 3.0))
        if not near.size:
            return None
        base = self.y[near] + self.alt[near]
        level = (base < top) & (base + self.height[near] > bottom)
        hit = level & _box_hits(x, z, yaw, half_len, half_wid, self.x[near], self.z[near], self.yaw[near],
                                self.half_len[near], self.half_wid[near])
        if hit.any():
            return int(near[hit][0])
        if wheels is not None and len(wheels):
            under = ~level & (self.alt[near] < 0.3)
            for j in np.flatnonzero(under):
                i = near[j]
                d = np.hypot(wheels[:, 0] - self.x[i], wheels[:, 1] - self.z[i])
                if (d < 0.12 + 0.8 * min(self.half_len[i], self.half_wid[i] * 1.5)).any():
                    return int(i)
        return None

    def knock_out(self, i: int) -> None:
        """Animal ``i`` was hit: it is taken out of the world (out of sight, out of every reckoning)."""
        self.gone[i] = True
        if self.perch[i] >= 0 and len(self.perch_taken):
            self.perch_taken[self.perch[i]] = False
            self.perch[i] = -1
        self.x[i] = self.z[i] = 1e7
        self.speed[i] = self.want[i] = self.vx[i] = self.vz[i] = 0.0
        self.state[i], self.timer[i] = IDLE, 1e9

    def what(self, i: int) -> str:
        """What animal ``i`` is, in words."""
        name = self.species[i].replace("_", " ")
        return {"songbird": "small bird"}.get(name, name)

    def summary(self) -> Dict[str, int]:
        return {"animals": int((~self.bird).sum()), "birds": int(self.bird.sum()), "models": len(self.specs)}


def _cadence(spec: AnimalSpec, gait: str) -> Tuple[float, float, float]:
    from .actors.animals import cadence

    base, power = cadence(spec, gait)
    return base, power, max(spec.kind.walk if gait == "walk" else spec.kind.run, 0.05)


class _Draft:
    """Where a drive's animals go, before they are made."""

    def __init__(self, world, roads: _Roads, rng, ponds, perches: np.ndarray) -> None:
        self.world, self.roads, self.rng, self.ponds = world, roads, rng, ponds
        self.perches = perches
        self.taken = np.zeros(len(perches), dtype=bool)
        self.place: List[dict] = []
        self.models: Dict[str, List[int]] = {}
        self.specs: List[AnimalSpec] = []
        self.tempers: List[Temperament] = []
        homes = (world.buildings or {}).get("instances", [])
        self.homes = [b for b in homes if b.kind in ("house", "farmhouse", "shack", "small", "apartment")]
        self.trees = [(x, z) for name, x, _, z in world.sites if name == "tree"]
        self.terrain = world.terrain
        self.buildings = homes

    def count(self, weights) -> int:
        return sum(1 for p in self.place if p["species"] in weights)

    def _model(self, species: str) -> int:
        have = self.models.setdefault(species, [])
        if len(have) < MODELS_PER_SPECIES:
            seed = int(self.rng.integers(1 << 30))
            have.append(len(self.specs))
            self.specs.append(random_animal_spec(seed, species))
        return have[int(self.rng.integers(len(have)))]

    def _ok(self, x: float, z: float, road_ok: bool = False) -> bool:
        t = self.terrain
        if not (5.0 < x < t.width - 5.0 and 5.0 < z < t.height - 5.0):
            return False
        if any(p.contains(x, z, 0.5) for p in self.ponds):
            return False
        for b in self.buildings:
            if math.hypot(b.center[0] - x, b.center[1] - z) < 0.55 * math.hypot(b.width, b.depth) + 0.5:
                return False
        if not road_ok:
            off, _, _, _ = self.roads.near(x, z)
            if off < 0.5:
                return False
        return np.isfinite(t.get_height(x, z, include_features=False))

    def add(self, species: str, count: int) -> None:
        rng = self.rng
        bird = species in BIRDS
        kind = KINDS[species]
        for _ in range(8):
            spots = self._spots(species, count, bird, kind)
            if spots:
                for x, z, yaw, act, y in spots:
                    model = self._model(species)
                    temper = random_temperament(int(rng.integers(1 << 30)), species)
                    self.tempers.append(temper)
                    self.place.append({"species": species, "model": model, "x": x, "z": z, "yaw": yaw, "act": act, "y": y})
                return

    def _spots(self, species: str, count: int, bird: bool, kind) -> List[tuple]:
        rng = self.rng
        out = []
        if bird:
            soaring = species in ("vulture", "hawk") and rng.random() < 0.25
            perched = not soaring and rng.random() < kind.perches and len(self.perches)
            if soaring:
                c, _, _ = self.roads.sample(rng)
                return [(float(c[0]) + rng.normal(0, 15), float(c[1]) + rng.normal(0, 15), 0.0, "soar", None)
                        for _ in range(count)]
            if perched:
                big = kind.dims["body"] > 0.35
                ok = np.flatnonzero(~self.taken & ((self.perches[:, 4] != 0) if big else True))
                if not len(ok):
                    return []
                k = int(ok[int(rng.integers(len(ok)))])
                nearby = np.flatnonzero(~self.taken & (np.hypot(self.perches[:, 0] - self.perches[k, 0],
                                                                self.perches[:, 2] - self.perches[k, 2]) < 12.0))
                for j in nearby[:count]:
                    self.taken[j] = True
                    x, y, z, yaw, _ = self.perches[j]
                    out.append((float(x), float(z), float(yaw), "perch", float(y)))
                return out
            if species == "duck" and self.ponds:
                pond = self.ponds[int(rng.integers(len(self.ponds)))]
                a = float(rng.uniform(0, 2 * math.pi))
                cx, cz = pond.x + (pond.radius * 1.3 + 1.5) * math.sin(a), pond.z + (pond.radius * 1.3 + 1.5) * math.cos(a)
                road_ok = True
            else:
                c, d, half = self.roads.sample(rng)
                left = np.array([-d[1], d[0]])
                in_road = rng.random() < kind.road
                lateral = float(rng.uniform(-0.8, 0.8)) * half if in_road else float(rng.choice([-1, 1])) * (half + float(rng.uniform(0.5, 6.0)))
                cx, cz = (c + left * lateral).tolist()
                road_ok = True
            for k in range(count):
                x, z = cx + rng.normal(0.0, 0.8 + 0.3 * k), cz + rng.normal(0.0, 0.8 + 0.3 * k)
                if self._ok(x, z, road_ok):
                    out.append((x, z, float(rng.uniform(-math.pi, math.pi)), "idle", None))
            return out
        # Animals on the ground: where each kind lives.
        if species in ("dog", "cat") and self.homes and rng.random() < 0.75:
            b = self.homes[int(rng.integers(len(self.homes)))]
            f = np.array([math.sin(b.rotation), math.cos(b.rotation)])
            centre = np.asarray(b.center) + f * (0.5 * b.depth + float(rng.uniform(1.5, 7.0)))
            centre = centre + np.array([f[1], -f[0]]) * float(rng.uniform(-0.4, 0.4)) * b.width
        elif species == "squirrel" and self.trees and rng.random() < 0.8:
            tx, tz = self.trees[int(rng.integers(len(self.trees)))]
            a = float(rng.uniform(0, 2 * math.pi))
            centre = np.array([tx + 1.2 * math.sin(a), tz + 1.2 * math.cos(a)])
        elif species in POND_ANIMALS and self.ponds and rng.random() < 0.7:
            pond = self.ponds[int(rng.integers(len(self.ponds)))]
            a = float(rng.uniform(0, 2 * math.pi))
            r = pond.radius * 1.3 + float(rng.uniform(0.5, 4.0))
            centre = np.array([pond.x + r * math.sin(a), pond.z + r * math.cos(a)])
            if species == "turtle" and rng.random() < 0.35:
                # On its way over the nearest road.
                off, half, along, out = self.roads.near(*centre)
                centre = centre - out * (off + float(rng.uniform(0.0, 2.0 * half)))
                return [(float(centre[0]), float(centre[1]), math.atan2(-out[0], -out[1]), "idle", None)] \
                    if self._ok(*centre, road_ok=True) else []
        else:
            c, d, half = self.roads.sample(rng)
            left = np.array([-d[1], d[0]])
            herd = species in ("cow", "sheep", "buffalo")
            far = float(rng.uniform(6.0, 35.0)) if herd else float(rng.uniform(1.0, 20.0))
            centre = c + left * float(rng.choice([-1, 1])) * (half + far)
            if rng.random() < KINDS[species].roams * 0.25:
                centre = c + left * float(rng.uniform(-0.8, 0.8)) * half              # out in the road
        for k in range(count):
            spread = 1.5 + 1.2 * k
            x, z = centre[0] + rng.normal(0.0, spread), centre[1] + rng.normal(0.0, spread)
            if self._ok(x, z, road_ok=True):
                out.append((float(x), float(z), float(rng.uniform(-math.pi, math.pi)), "idle", None))
        return out

    def make(self, cls, seed: int) -> Wildlife:
        out = cls(self.world, self.specs, self.tempers, self.place, seed)
        out.perches = self.perches
        out.perch_taken = self.taken.copy()
        for i, p in enumerate(self.place):
            if p["act"] == "perch":
                d = np.hypot(self.perches[:, 0] - p["x"], self.perches[:, 2] - p["z"])
                out.perch[i] = int(np.argmin(d))
        return out


__all__ = ["ANIMAL", "Placement", "LEVELS", "STATE_NAMES", "UID_BASE", "Wildlife"]
