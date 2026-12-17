"""The lines traffic drives along, and the sidewalks people walk on.

Every vehicle follows a :class:`~src.sim.roads.route.Route` of its own, the
same kind of line the player's car is given: lanes, turns, ramps, stop lines
and speed limits are already worked out along it.  :class:`PathTable` holds a
pool of such routes resampled a metre apart in flat arrays, so that the
position of every vehicle, and of every point it looks ahead to, is one array
lookup.

:class:`Sidewalks` does the same for the paved strips beside a town's
streets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import math

import numpy as np

from ..fast import clip
from ..indicators import route_signals
from ..roads.route import build_route

MPH = 0.44704
STEP = 1.0


@dataclass
class Stop:
    """A place a route may have to stop: a stop sign or a signal."""

    s: float
    kind: str                                   # "stop_sign" or "signal"
    state: Optional[Callable[[float], str]] = None
    junction: int = -1                          # which junction it is at
    all_way: bool = False                       # a stop sign where every road stops: take turns
    ref: Optional[tuple] = None                 # the approach it is for, as the route's stops name it


@dataclass
class PathTable:
    """A pool of routes as flat arrays, one sample every metre.

    ``base[r]`` is where route ``r`` starts in the arrays and ``length[r]``
    how long it is [m].
    """

    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    yaw: np.ndarray                 # heading, 0 along +z, turning towards +x; unwrapped along each route
    roll: np.ndarray                # rise of the road to the left of travel [rad]
    limit: np.ndarray               # posted limit [m/s]
    bend: np.ndarray                # curvature [1/m], never negative
    base: np.ndarray
    length: np.ndarray
    stops: List[List[Stop]] = field(default_factory=list)
    at_border: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    signal: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))   # turn signal: +1 left, -1 right

    @property
    def count(self) -> int:
        return len(self.base)

    def index(self, route: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Array index and fraction for stations ``s`` on routes ``route`` (clamped to each route)."""
        s = clip(s, 0.0, self.length[route] - 1e-3)
        whole = np.floor(s)
        return (self.base[route] + whole).astype(np.int64), s - whole

    def sample(self, route: np.ndarray, s: np.ndarray):
        """``x, z, y, yaw`` at stations ``s`` (any shape that broadcasts with ``route``)."""
        i, f = self.index(route, s)
        g = 1.0 - f
        return (g * self.x[i] + f * self.x[i + 1], g * self.z[i] + f * self.z[i + 1],
                g * self.y[i] + f * self.y[i + 1], g * self.yaw[i] + f * self.yaw[i + 1])


def _junction_of(net, item) -> Tuple[int, bool]:
    """Which junction a route's stop is at, and whether every road stops there."""
    ref = item.get("ref")
    if not (isinstance(ref, tuple) and len(ref) >= 2 and ref[0] == "junction"):
        return -1, False
    junction = net.junctions.get(ref[1])
    return int(ref[1]), bool(junction is not None and junction.control == "all_way")


def build_paths(world, seed: int, per_start: int = 2) -> PathTable:
    """Routes from every end of every road of ``world``, ``per_start`` of each."""
    built, net = world.built, world.network
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 9173])
    width, height = float(world.terrain.width), float(world.terrain.height)
    cols = {name: [] for name in ("x", "z", "y", "yaw", "roll", "limit", "bend")}
    base, length, stops, border, signals = [], [], [], [], []
    at = 0
    built._turns = {}                                  # kept while the routes are made: many share a turn
    for edge in net.edges.values():
        for direction in ((1,) if edge.spec.one_way else (1, -1)):
            for _ in range(per_start):
                try:
                    route = build_route(built, rng, world.terrain, convention=world.convention,
                                        start=(edge.id, direction), min_length=150.0)
                except Exception:                      # a road too short to start a drive on
                    continue
                if route.length < 60.0:
                    continue
                s = np.arange(0.0, np.floor(route.length) + 1e-9, STEP)
                x = np.interp(s, route.s, route.points[:, 0])
                z = np.interp(s, route.s, route.points[:, 1])
                yaw = np.unwrap(np.arctan2(np.gradient(x), np.gradient(z)))
                # Curvature over a few metres, so that one kinked sample is not a hairpin.
                bend = np.abs(np.gradient(np.convolve(yaw, np.ones(5) / 5.0, mode="same")))
                bend[:3], bend[-3:] = bend[3], bend[-4]
                # One more sample than the route is long, so index + 1 is always there.
                for name, values in (("x", x), ("z", z), ("y", np.interp(s, route.s, route.height)), ("yaw", yaw),
                                     ("roll", np.interp(s, route.s, route.roll)),
                                     ("limit", np.interp(s, route.s, route.mph) * MPH), ("bend", bend)):
                    cols[name].append(np.append(values, values[-1]))
                signal = np.zeros(len(s) + 1, dtype=np.int8)
                for on, off, side in route_signals(route):
                    signal[np.flatnonzero((s >= on) & (s <= off))] = side
                signals.append(signal)
                base.append(at)
                length.append(float(s[-1]))
                at += len(s) + 1
                stops.append([Stop(float(item["s"]), item["kind"], item.get("state_fn"), *_junction_of(net, item),
                                   item.get("ref"))
                              for item in route.stops if item.get("kind") in ("stop_sign", "signal")])
                margin = 25.0
                border.append(not (margin < x[0] < width - margin and margin < z[0] < height - margin))
    del built._turns
    if not base:
        raise ValueError("no road of this world is long enough to drive along")
    return PathTable(
        **{name: np.concatenate(values) for name, values in cols.items()},
        base=np.asarray(base, dtype=np.int64), length=np.asarray(length), stops=stops,
        at_border=np.asarray(border, dtype=bool), signal=np.concatenate(signals),
    )


@dataclass
class Sidewalks:
    """Where people walk, as flat arrays with one sample every metre of each line.

    Stretch ``k`` runs along one side of a street from ``lo[k]`` to ``hi[k]``
    (stations of the street); ``other[k]`` is the stretch across the street
    from it (-1 for none).  A point of it is the street's centre plus
    ``side * (half + d)`` to the left, ``d`` metres in from the kerb, and
    people keep between ``inner[k]`` and ``outer[k]`` of that.

    A ``yard`` stretch is not beside a street at all: it is a path round a
    home, where the people who live there come and go.
    """

    cx: np.ndarray
    cz: np.ndarray
    left_x: np.ndarray
    left_z: np.ndarray
    road_y: np.ndarray              # height of the road's centre
    kerb_y: np.ndarray              # (samples, 2): top of the kerb on the right (0) and the left (1)
    base: np.ndarray                # per stretch: where its street starts in the arrays
    side: np.ndarray                # per stretch: +1 left of the street, -1 right
    half: np.ndarray                # per stretch: half the paved width of the street
    lo: np.ndarray
    hi: np.ndarray
    other: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    yard: np.ndarray                # per stretch: a path round a home
    # Places to put someone down: one in the middle of each yard, one every 30 m of paving.
    spot_stretch: np.ndarray = None
    spot_s: np.ndarray = None
    spot_x: np.ndarray = None
    spot_z: np.ndarray = None

    def __post_init__(self) -> None:
        stretch, at = [], []
        for k in range(self.count):
            n = 1 if self.yard[k] else max(1, int((self.hi[k] - self.lo[k]) / 30.0))
            stretch += [k] * n
            at += list(self.lo[k] + (self.hi[k] - self.lo[k]) * (np.arange(n) + 0.5) / n)
        self.spot_stretch, self.spot_s = np.asarray(stretch, dtype=np.int64), np.asarray(at)
        k = self.spot_stretch
        self.spot_x, self.spot_z, _, _ = self.point(k, self.spot_s, self.side[k] * (self.half[k] + 0.5 * (self.inner[k] + self.outer[k])))

    @property
    def count(self) -> int:
        return len(self.base)

    @property
    def total(self) -> float:
        return float(np.sum(self.hi - self.lo))

    def across(self, stretch, rng) -> np.ndarray:
        """Somewhere across the width of ``stretch`` to walk, as metres left of the street's centre."""
        return self.side[stretch] * (self.half[stretch] + rng.uniform(self.inner[stretch], self.outer[stretch]))

    def point(self, stretch: np.ndarray, s: np.ndarray, across: np.ndarray):
        """World ``x, z`` and the street's direction ``dx, dz`` at station ``s``, ``across`` metres left of centre."""
        whole = np.floor(s)
        i = (self.base[stretch] + whole).astype(np.int64)
        f = s - whole
        g = 1.0 - f
        lx, lz = g * self.left_x[i] + f * self.left_x[i + 1], g * self.left_z[i] + f * self.left_z[i + 1]
        x = g * self.cx[i] + f * self.cx[i + 1] + lx * across
        z = g * self.cz[i] + f * self.cz[i + 1] + lz * across
        return x, z, lz, -lx

    def height(self, stretch: np.ndarray, s: np.ndarray, across: np.ndarray) -> np.ndarray:
        """Height of what is underfoot: the paving beyond the kerbs, the road between them."""
        whole = np.floor(s)
        i = (self.base[stretch] + whole).astype(np.int64)
        f = s - whole
        half = self.half[stretch]
        col = (np.asarray(across) > 0.0).astype(np.int64)
        kerb = (1.0 - f) * self.kerb_y[i, col] + f * self.kerb_y[i + 1, col]
        road = (1.0 - f) * self.road_y[i] + f * self.road_y[i + 1]
        on_road = np.abs(across) < half
        crown = road + (kerb - 0.14 - road) * clip(np.abs(across) / np.maximum(half, 1e-6), 0.0, 1.0)
        return np.where(on_road, crown, kerb + 0.012 * (np.abs(across) - half))


YARD_HOMES = {"house": 0.9, "farmhouse": 1.0, "shack": 0.7, "small": 0.5, "apartment": 0.6, "barn": 0.35, "store": 0.5}


def _yard_paths(world, rng) -> List[np.ndarray]:
    """Paths round homes, each ``(n, 3)`` points a metre apart: out of the door, across the yard, round the side."""
    from scipy.spatial import cKDTree

    built, terrain = world.built, world.terrain
    buildings = (getattr(world, "buildings", None) or {}).get("instances", [])
    if not buildings:
        return []
    points, reach = [], []
    for b in built.edges.values():
        pts = b.centers[::2]
        points.append(pts)
        reach.append(np.full(len(pts), b.edge.spec.half_width + b.edge.spec.sidewalk + 1.2))
    tree, reach = cKDTree(np.vstack(points)), np.concatenate(reach)

    def free(x: float, z: float, own) -> bool:
        if not (3.0 < x < terrain.width - 3.0 and 3.0 < z < terrain.height - 3.0):
            return False
        dist, idx = tree.query((x, z))
        if dist < reach[idx]:
            return False
        for o in buildings:
            if o is own or abs(o.center[0] - x) + abs(o.center[1] - z) > o.width + o.depth:
                continue
            c, s = math.cos(o.rotation), math.sin(o.rotation)
            dx, dz = x - o.center[0], z - o.center[1]
            if abs(dx * c - dz * s) < 0.5 * o.width + 0.9 and abs(dx * s + dz * c) < 0.5 * o.depth + 0.9:
                return False
        return True

    out = []
    for b in buildings:
        if rng.random() > YARD_HOMES.get(b.kind, 0.0):
            continue
        hw, hd = 0.5 * b.width, 0.5 * b.depth
        door = b.door * b.width
        front = hd + getattr(b, "porch", 0.0) + 0.9
        out_by = front + float(rng.uniform(2.5, 7.0))
        turn = float(rng.choice([-1.0, 1.0]))
        side = turn * (hw + float(rng.uniform(2.0, 5.0)))
        corners = [(door, front), (door, out_by), (side, out_by), (side, -hd * float(rng.uniform(-0.2, 1.0)))]
        if rng.random() < 0.4:
            corners.append((side, -hd - float(rng.uniform(2.0, 6.0))))
            corners.append((-turn * hw * float(rng.uniform(0.0, 1.0)), corners[-1][1]))
        corners = corners[: int(rng.integers(3, len(corners) + 1))]
        c, s = math.cos(b.rotation), math.sin(b.rotation)
        path = []
        for (x0, z0), (x1, z1) in zip(corners, corners[1:]):
            n = max(1, int(round(math.hypot(x1 - x0, z1 - z0))))
            for t in np.arange(n) / n:
                lx, lz = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
                path.append((b.center[0] + lx * c + lz * s, b.center[1] - lx * s + lz * c))
        keep = []
        for x, z in path:
            if not free(x, z, b):
                break
            y = float(terrain._height_from_grid(x, z))
            if not math.isfinite(y):
                break
            keep.append((x, y, z))
        if len(keep) >= 7:
            out.append(np.asarray(keep))
    return out


def build_sidewalks(world, seed: int = 0) -> Optional[Sidewalks]:
    """Where people walk in ``world``, or None where there is nowhere.

    The sidewalks of a town's streets and of those country roads that have
    one, and, outside a town, paths round the homes.
    """
    from ..roads.streetscape import KERB_HEIGHT, sidewalk_stretches

    built = world.built
    town = built.network.template == "town"
    cols = {name: [] for name in ("cx", "cz", "left_x", "left_z", "road_y")}
    kerbs, base, side, half, lo, hi, edge_of, inner, outer, yard = [], [], [], [], [], [], [], [], [], []
    at = 0
    for b in built.edges.values():
        stretches = sidewalk_stretches(built, b)
        if not stretches:
            continue
        edge = b.edge
        s = np.arange(0.0, np.floor(edge.length) + 1.0 + 1e-9, 1.0)
        centre = edge.points_at(s, 0.0)
        left = edge.points_at(s, 1.0) - centre
        hw = edge.spec.half_width
        kerb = np.array([[b.surface_height(float(v), sign * hw) + KERB_HEIGHT for sign in (-1.0, 1.0)] for v in s])
        kerb = np.where(np.isfinite(kerb), kerb, np.interp(s, b.s, b.surface_y)[:, None] + KERB_HEIGHT)
        for name, values in (("cx", centre[:, 0]), ("cz", centre[:, 1]), ("left_x", left[:, 0]),
                             ("left_z", left[:, 1]), ("road_y", np.interp(s, b.s, b.surface_y))):
            cols[name].append(np.append(values, values[-1]))
        kerbs.append(np.vstack([kerb, kerb[-1:]]))
        for sign, a, c, width in stretches:
            a, c = a + 1.5, min(c, float(s[-1])) - 1.5
            if c - a > 12.0:
                base.append(at); side.append(sign); half.append(hw); lo.append(a); hi.append(c)
                edge_of.append(edge.id); yard.append(False)
                # A town's paving is wide and people keep to the middle of it.  Out of town the
                # traffic is fast and close: people keep to the far half, away from the kerb.
                far = max(width - 0.45, 0.6)
                inner.append(2.1 if town else min(max(0.45, 0.55 * width), far)); outer.append(3.6 if town else far)
        at += len(s) + 1
    if not town:
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7703])
        for path in _yard_paths(world, rng):
            n = len(path)
            ahead = np.gradient(path[:, [0, 2]], axis=0)
            ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
            for name, values in (("cx", path[:, 0]), ("cz", path[:, 2]), ("left_x", -ahead[:, 1]),
                                 ("left_z", ahead[:, 0]), ("road_y", path[:, 1])):
                cols[name].append(np.append(values, values[-1]))
            kerbs.append(np.repeat(np.append(path[:, 1], path[-1, 1])[:, None], 2, axis=1))
            base.append(at); side.append(1.0); half.append(0.0); lo.append(0.2); hi.append(n - 1.2)
            edge_of.append(-1); yard.append(True); inner.append(-0.3); outer.append(0.3)
            at += n + 1
    if not base:
        return None
    lo, hi, side, edge_of = np.asarray(lo), np.asarray(hi), np.asarray(side), np.asarray(edge_of)
    other = np.full(len(lo), -1, dtype=np.int64)
    for k in range(len(lo)):
        if edge_of[k] < 0:
            continue
        across = np.where((edge_of == edge_of[k]) & (side == -side[k]) & (lo < hi[k] - 6.0) & (hi > lo[k] + 6.0))[0]
        if len(across):
            other[k] = across[np.argmax(np.minimum(hi[across], hi[k]) - np.maximum(lo[across], lo[k]))]
    return Sidewalks(
        **{name: np.concatenate(values) for name, values in cols.items()}, kerb_y=np.vstack(kerbs),
        base=np.asarray(base, dtype=np.int64), side=side, half=np.asarray(half), lo=lo, hi=hi, other=other,
        inner=np.asarray(inner), outer=np.asarray(outer), yard=np.asarray(yard, dtype=bool),
    )


__all__ = ["MPH", "PathTable", "Sidewalks", "Stop", "build_paths", "build_sidewalks"]
