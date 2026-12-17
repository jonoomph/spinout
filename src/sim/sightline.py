"""What the camera on the windscreen can see of the stop signs and traffic lights.

The built-in driver is the expert a model learns from, so a sign or a light may
count only once the model could have seen it.  This module answers that, from
the very spot the pictures are taken (the ``"camera"`` mount, see
``carmodel.py``):

- In the wide camera's picture, across and up and down, and facing the car.
- Near enough to make out: within ``reach_m``, less in rain (see ``truth.sight_in``);
  a lit lamp carries further through it than a sign.
- Nothing in the way: the ground, roads and bridges, buildings, trees, walls
  (the meshes the pictures are drawn from) and other vehicles, each as tall as
  it is.  Most of the sign's face, or of the lamp that is lit, has to show.
- A driver's reaction time late, like everything else (see ``truth.py``).

What has been seen is kept in mind.  A stop sign stays where it was; a light is
taken to show what it last did, until it is seen again.

The lights of other roads face away from the car, so what they show is never
read: it is worked out from the car's own light, as a driver does (mine is
green, so theirs is red).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .carmodel import mount_pose
from .device import DeviceConfig
from .truth import FairPlay, sight_in

LOOK_EVERY = 0.1            # s between looks
SHORT = 0.3                 # m short of a thing that its line of sight ends: not hidden by its own post
MOST = 0.6                  # share of its points that must show
FACING = 0.25               # least cosine between a face's normal and the way to the camera
LINE_REACH = 60.0           # m, how far off a line painted on the road is made out (where a stop has no sign)
UNDER = 0.35                # m of air under a vehicle

STOP_SIGNS = ("stop", "stop_all_way")


class Blockers:
    """Everything fixed in a world that can stand between the camera and a thing, as triangles
    kept by squares of ground."""

    CELL = 16.0
    STEP = 2.0              # m between the places a line of sight is asked which square it is in

    def __init__(self, world, buildings: Optional[dict] = None) -> None:
        from .terrain import build_terrain_triangles

        road = world.road_vertices()
        parts = [np.asarray(build_terrain_triangles(world.terrain)[0]).reshape(-1, 7)[:, :3]]
        parts += [np.asarray(road[name]).reshape(-1, 7)[:, :3] for name in ("deck", "skirt")]
        parts.append(np.asarray(road["structures"]).reshape(-1, 10)[:, :3])
        if buildings and buildings.get("vertices") is not None:
            parts.append(np.asarray(buildings["vertices"]).reshape(-1, 10)[:, :3])
        tri = np.concatenate([p for p in parts if len(p)]).astype(np.float32).reshape(-1, 3, 3)
        self.corner, self.ab, self.ac = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        self.top = tri[:, :, 1].max(axis=1)
        # The squares each triangle touches (by its bounds); most lie in one.
        lo = np.floor(tri[:, :, [0, 2]].min(axis=1) / self.CELL).astype(np.int64)
        hi = np.floor(tri[:, :, [0, 2]].max(axis=1) / self.CELL).astype(np.int64)
        self._low = lo.min(axis=0)
        self._wide = int((hi.max(axis=0) - self._low)[1]) + 1
        span = hi - lo + 1
        count = span[:, 0] * span[:, 1]
        which = np.repeat(np.arange(len(tri)), count)
        k = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
        deep = span[which, 1]
        key = self._key(lo[which, 0] + k // deep, lo[which, 1] + k % deep)
        order = np.argsort(key, kind="stable")
        self._which = which[order]
        self._keys, self._first = np.unique(key[order], return_index=True)
        self._last = np.append(self._first[1:], len(order))

    def _key(self, ix, iz):
        return (ix - self._low[0]) * self._wide + (iz - self._low[1])

    def _near(self, eye: np.ndarray, to: np.ndarray) -> np.ndarray:
        """The triangles in the squares under the lines from ``eye`` to each of ``to``, but for
        those that lie wholly below the lines there (nearly all of the ground)."""
        far = float(np.hypot(to[:, 0] - eye[0], to[:, 2] - eye[2]).max())
        steps = max(int(far / self.STEP), 1)
        t = np.linspace(0.0, 1.0, steps + 1)[:, None]
        ix = np.floor((eye[0] + t * (to[:, 0] - eye[0])) / self.CELL).astype(np.int64)
        iz = np.floor((eye[2] + t * (to[:, 2] - eye[2])) / self.CELL).astype(np.int64)
        # How low the lines get in each square, and a step either side of it.
        rise = to[:, 1] - eye[1]
        low = eye[1] + t * rise - np.abs(rise) / steps - 0.01
        inside = (iz >= self._low[1]) & (iz < self._low[1] + self._wide) & (ix >= self._low[0])
        keys, back = np.unique(self._key(ix[inside], iz[inside]), return_inverse=True)
        lowest = np.full(len(keys), np.inf)
        np.minimum.at(lowest, back, low[inside])
        found = []
        for key, floor in zip(keys, lowest):
            i = int(np.searchsorted(self._keys, key))
            if i < len(self._keys) and self._keys[i] == key:
                here = self._which[self._first[i]:self._last[i]]
                found.append(here[self.top[here] >= floor])
        return np.concatenate(found) if found else np.zeros(0, dtype=np.int64)

    def hides(self, eye: np.ndarray, to: np.ndarray) -> np.ndarray:
        """Whether something stands between ``eye`` and each of the points ``to`` ``(n, 3)``."""
        hidden = np.zeros(len(to), dtype=bool)
        near = self._near(eye, to)
        if not near.size:
            return hidden
        a, ab, ac = (m[near].astype(float) for m in (self.corner, self.ab, self.ac))
        from_a = eye - a
        q = np.cross(from_a, ab)
        for i, point in enumerate(to):
            way = point - eye
            ends = 1.0 - SHORT / max(float(np.linalg.norm(way)), SHORT + 1e-6)
            # Where the line meets each triangle's plane, and whether that is inside it.
            p = np.cross(way, ac)
            det = np.einsum("ij,ij->i", ab, p)
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.einsum("ij,ij->i", from_a, p) / det
                v = (q @ way) / det
                t = np.einsum("ij,ij->i", ac, q) / det
                hit = (np.abs(det) > 1e-9) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0) & (t < ends)
            hidden[i] = bool(hit.any())
        return hidden


def behind_vehicles(eye: np.ndarray, to: np.ndarray, boxes: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """Whether a vehicle stands between ``eye`` and each of the points ``to``; ``boxes`` as ``Traffic.boxes``."""
    hidden = np.zeros(len(to), dtype=bool)
    if boxes is None or not len(boxes["x"]):
        return hidden
    from .traffic.sim import VEHICLE

    far = float(np.hypot(to[:, 0] - eye[0], to[:, 2] - eye[2]).max()) + 12.0
    cars = np.flatnonzero((boxes["klass"] == VEHICLE) & (np.hypot(boxes["x"] - eye[0], boxes["z"] - eye[2]) < far))
    if not cars.size:
        return hidden
    sin, cos = np.sin(boxes["yaw"][cars]), np.cos(boxes["yaw"][cars])
    dx, dz = eye[0] - boxes["x"][cars], eye[2] - boxes["z"][cars]
    foot = boxes["y"][cars]
    start = np.stack([dx * sin + dz * cos, dx * cos - dz * sin, np.full(len(cars), eye[1])])
    low = np.stack([-boxes["half_len"][cars], -boxes["half_wid"][cars], foot + UNDER])
    high = np.stack([boxes["half_len"][cars], boxes["half_wid"][cars], foot + boxes["top"][cars]])
    for i, point in enumerate(to):
        wx, wy, wz = point - eye
        way = np.stack([wx * sin + wz * cos, wx * cos - wz * sin, np.full(len(cars), wy)])
        way = np.where(np.abs(way) < 1e-9, 1e-9, way)
        one, two = (low - start) / way, (high - start) / way
        enters, leaves = np.minimum(one, two).max(axis=0), np.maximum(one, two).min(axis=0)
        hidden[i] = bool(np.any((enters <= leaves) & (leaves > 0.0) & (enters < 0.99)))
    return hidden


class _Thing:
    """A sign, or the light over one approach, and what has been seen of it."""

    def __init__(self, ref, points: np.ndarray, facing: Optional[np.ndarray], reach: float = math.inf,
                 group: str = "", head=None, program=None) -> None:
        self.ref, self.points, self.facing, self.reach = ref, points, facing, reach
        self.group, self.head, self.program = group, head, program
        self.middle = points.mean(axis=0)
        #: Every look it was seen in, newest last, back to the latest one a reaction time old: ``(time, what it showed)``.
        self.seen: Deque[Tuple[float, str]] = deque()

    def shows(self, time: float) -> str:
        return "sign" if self.program is None else self.program.state(self.group, time)

    def aim(self, time: float) -> np.ndarray:
        """The points that must show: the sign's face, or the lamp that is lit."""
        if self.head is None:
            return self.points
        from .signs.signals import lamps_lit

        lit = lamps_lit(self.head.spec, self.shows(time), time)
        lamp = next((lamp for lamp in self.head.lamps if lamp["name"] in lit), None)
        if lamp is None:
            return self.points
        centre = np.asarray(lamp["center"], dtype=float)
        r, u = (0.7 * lamp["radius"] * np.asarray(lamp[name], dtype=float) for name in ("right", "up"))
        return np.array([centre, centre + r, centre - r, centre + u, centre - u])

    def known(self, before: float) -> Optional[str]:
        """What it showed when last seen, of the looks no later than ``before``; None: never seen."""
        while len(self.seen) > 1 and self.seen[1][0] <= before + 1e-6:
            self.seen.popleft()
        return self.seen[0][1] if self.seen and self.seen[0][0] <= before + 1e-6 else None


class RoadSigns:
    """Knows the stop signs and lights of a world as the car's driver does.

    :meth:`look` is called every step (it looks ten times a second) and puts
    what is known into the planner's stops.
    """

    def __init__(self, env, reaction_s: Optional[float] = None, reach_m: Optional[float] = None) -> None:
        fair = FairPlay()
        self.env, self.world = env, env.world
        self.reaction_s = fair.reaction_s if reaction_s is None else float(reaction_s)
        self.reach_m = fair.reach_m if reach_m is None else float(reach_m)
        camera = DeviceConfig().wide_camera
        self._wide = math.tan(math.radians(0.5 * fair.fov_deg))
        self._high = self._wide * camera.height / camera.width
        self.things: Dict[tuple, _Thing] = {}
        self._own: Dict[int, _Thing] = {}           # the car's own light, by its junction
        self._blockers: Optional[Blockers] = None
        self._built_from: tuple = ()
        self._next = -math.inf
        self._find()
        if self.things:
            self._blocking()            # now, not at the first junction: it takes a moment

    # -- where they are --------------------------------------------------------

    def _find(self) -> None:
        furniture, route = self.world.furniture, self.world.route
        for sign in furniture.signs:
            if sign.ref is not None and sign.kind in STOP_SIGNS:
                corners = np.asarray(sign.verts, dtype=float).reshape(6, 5)[[0, 1, 2, 4], :3]
                middle = corners.mean(axis=0)
                face = np.cross(corners[2] - corners[0], corners[1] - corners[0])
                self.things[sign.ref] = _Thing(sign.ref, np.vstack([middle, middle + 0.6 * (corners - middle)]),
                                               face / max(float(np.linalg.norm(face)), 1e-9))
        for head in furniture.heads:
            if head.ref is not None:
                right, up = (np.asarray(head.lamps[0][name], dtype=float) for name in ("right", "up"))
                points = np.array([lamp["center"] for lamp in head.lamps], dtype=float)
                self.things[head.ref] = _Thing(head.ref, points, np.cross(right, up), group=head.group, head=head,
                                               program=furniture.programs[head.junction])
        for stop in route.stops:
            ref = stop.get("ref")
            if stop.get("kind") not in ("stop_sign", "signal") or ref is None:
                continue
            if ref not in self.things:
                # No room was found for its sign: the line painted on the road is all there is to see.
                at = int(np.clip(np.searchsorted(route.s, float(stop["s"])), 1, len(route.s) - 1))
                way = route.points[at] - route.points[at - 1]
                way = way / max(float(np.linalg.norm(way)), 1e-9)
                across = np.array([way[1], 0.0, -way[0]])
                middle = np.array([route.points[at][0], float(route.height[at]) + 0.05, route.points[at][1]])
                thing = _Thing(ref, np.array([middle, middle + across, middle - across]), None, reach=LINE_REACH)
                if stop["kind"] == "signal":
                    from .roads.junctions import approach_for

                    junction = self.world.network.junctions[ref[1]]
                    thing.group = approach_for(self.world.network, junction, ref[2], ref[3]).group
                    thing.program = furniture.programs[junction.id]
                self.things[ref] = thing
            if stop["kind"] == "signal":
                self._own[ref[1]] = self.things[ref]

    def _blocking(self) -> Blockers:
        """What is in the way, made when first wanted, and again if the world's meshes are."""
        buildings = getattr(self.env, "buildings", None)
        made = self.world.road_vertices()
        key = (id(made), id(buildings))
        if self._blockers is None or key != self._built_from:
            kept = self.world.__dict__.get("_blockers")
            if kept is None or kept[0] != key:
                kept = self.world.__dict__["_blockers"] = (key, Blockers(self.world, buildings), made, buildings)
            self._blockers, self._built_from = kept[1], key
        return self._blockers

    # -- looking ---------------------------------------------------------------

    def can_see(self, thing: _Thing, time: float, boxes=None, *, back: bool = False) -> bool:
        """Whether the camera can see ``thing`` now; ``back``: the back of it will do."""
        eye, forward, right, up = mount_pose(self.env.car, "camera")
        to = thing.middle - eye
        away = float(np.linalg.norm(to))
        if away > min(sight_in(self.env, self.reach_m, lit=thing.head is not None), thing.reach):
            return False
        if thing.facing is not None and not back and float(thing.facing @ -to) < FACING * away:
            return False
        points = thing.aim(time)
        rel = points - eye
        ahead = rel @ forward
        shown = (ahead > 0.5) & (np.abs(rel @ right) <= self._wide * ahead) & (np.abs(rel @ up) <= self._high * ahead)
        enough = MOST * len(points) - 1e-9
        if shown.sum() < enough:
            return False
        shown &= ~behind_vehicles(eye, points, boxes)
        if shown.sum() < enough:
            return False
        shown &= ~self._blocking().hides(eye, points)
        return bool(shown.sum() >= enough)

    def _others_near(self, done: set) -> List[_Thing]:
        """Stop signs of other roads near by that have not been seen yet."""
        from src.controllers.hazards import Gains

        position = self.env.car.body.pos
        reach = Gains().line_reach + 40.0
        return [t for ref, t in self.things.items() if ref not in done and t.program is None and not t.seen
                and math.hypot(t.middle[0] - position[0], t.middle[2] - position[2]) < reach]

    def look(self, stops, time: float) -> None:
        """Look, if it is time to, and tell ``stops`` (the planner's) what is known of each."""
        if time >= self._next - 1e-9:
            first = self._next == -math.inf
            self._next = time + LOOK_EVERY
            traffic = getattr(self.env, "traffic", None)
            boxes = traffic.boxes() if traffic is not None else None
            # (The driver was looking already when the drive began.)
            when = time - self.reaction_s if first else time
            coming = [self.things[p.ref] for p in stops if not p.cleared and p.ref in self.things]
            for thing in coming:
                if (thing.program is not None or not thing.seen) and self.can_see(thing, time, boxes):
                    thing.seen.append((when, thing.shows(time)))
            # A stop sign can be told by its shape from behind.
            for thing in self._others_near({thing.ref for thing in coming}):
                if self.can_see(thing, time, boxes, back=True):
                    thing.seen.append((when, "sign"))
        for p in stops:
            if p.ref in self.things:
                p.watched, p.late, p.looks = True, self.reaction_s, self.things[p.ref].known(time - self.reaction_s)

    def must_stop(self, ref, time: float) -> bool:
        """Whether whoever comes to the line ``ref`` (any road's) must stop there now, as far as the driver can tell."""
        thing = self.things.get(ref)
        if thing is None:
            return False
        before = time - self.reaction_s
        if thing.program is None:
            return thing.known(before) is not None
        own = self._own.get(ref[1])
        mine = own.known(before) if own is not None else None
        if mine is None:
            return False
        if own.group == thing.group:
            return mine != "green"
        return mine in ("green", "yellow")          # on red, the other road may have either


__all__ = ["Blockers", "RoadSigns", "behind_vehicles"]
