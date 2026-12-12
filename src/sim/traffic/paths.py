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

import numpy as np

from ..roads.route import build_route

MPH = 0.44704
STEP = 1.0


@dataclass
class Stop:
    """A place a route may have to stop: a stop sign or a signal."""

    s: float
    kind: str                                   # "stop_sign" or "signal"
    state: Optional[Callable[[float], str]] = None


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

    @property
    def count(self) -> int:
        return len(self.base)

    def index(self, route: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Array index and fraction for stations ``s`` on routes ``route`` (clamped to each route)."""
        s = np.clip(s, 0.0, self.length[route] - 1e-3)
        whole = np.floor(s)
        return (self.base[route] + whole).astype(np.int64), s - whole

    def sample(self, route: np.ndarray, s: np.ndarray):
        """``x, z, y, yaw`` at stations ``s`` (any shape that broadcasts with ``route``)."""
        i, f = self.index(route, s)
        g = 1.0 - f
        return (g * self.x[i] + f * self.x[i + 1], g * self.z[i] + f * self.z[i + 1],
                g * self.y[i] + f * self.y[i + 1], g * self.yaw[i] + f * self.yaw[i + 1])


def build_paths(world, seed: int, per_start: int = 2) -> PathTable:
    """Routes from every end of every road of ``world``, ``per_start`` of each."""
    built, net = world.built, world.network
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 9173])
    width, height = float(world.terrain.width), float(world.terrain.height)
    cols = {name: [] for name in ("x", "z", "y", "yaw", "roll", "limit", "bend")}
    base, length, stops, border = [], [], [], []
    at = 0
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
                base.append(at)
                length.append(float(s[-1]))
                at += len(s) + 1
                stops.append([Stop(float(item["s"]), item["kind"], item.get("state_fn"))
                              for item in route.stops if item.get("kind") in ("stop_sign", "signal")])
                margin = 25.0
                border.append(not (margin < x[0] < width - margin and margin < z[0] < height - margin))
    if not base:
        raise ValueError("no road of this world is long enough to drive along")
    return PathTable(
        **{name: np.concatenate(values) for name, values in cols.items()},
        base=np.asarray(base, dtype=np.int64), length=np.asarray(length), stops=stops,
        at_border=np.asarray(border, dtype=bool),
    )


@dataclass
class Sidewalks:
    """The sidewalks of a town as flat arrays, one sample every metre of each street.

    Stretch ``k`` runs along one side of a street from ``lo[k]`` to ``hi[k]``
    (stations of the street); ``other[k]`` is the stretch across the street
    from it (-1 for none).  A point of it is the street's centre plus
    ``side * (half + d)`` to the left, ``d`` metres in from the kerb.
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

    @property
    def count(self) -> int:
        return len(self.base)

    @property
    def total(self) -> float:
        return float(np.sum(self.hi - self.lo))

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
        i = (self.base[stretch] + np.floor(s)).astype(np.int64)
        half = self.half[stretch]
        kerb = np.where(across > 0.0, self.kerb_y[i, 1], self.kerb_y[i, 0])
        on_road = np.abs(across) < half
        crown = self.road_y[i] + (kerb - 0.14 - self.road_y[i]) * np.clip(np.abs(across) / half, 0.0, 1.0)
        return np.where(on_road, crown, kerb + 0.012 * (np.abs(across) - half))


def build_sidewalks(world) -> Optional[Sidewalks]:
    """The sidewalks of ``world``, or None where it has none (anywhere but a town)."""
    from ..roads.streetscape import KERB_HEIGHT, open_stretches

    built = world.built
    if built.network.template != "town":
        return None
    cols = {name: [] for name in ("cx", "cz", "left_x", "left_z", "road_y")}
    kerbs, base, side, half, lo, hi, edge_of = [], [], [], [], [], [], []
    at = 0
    for b in built.edges.values():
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
        for sign in (-1.0, 1.0):
            for a, c in open_stretches(built, b, sign):
                a, c = a + 1.5, min(c, float(s[-1])) - 1.5
                if c - a > 12.0:
                    base.append(at); side.append(sign); half.append(hw); lo.append(a); hi.append(c)
                    edge_of.append(edge.id)
        at += len(s) + 1
    if not base:
        return None
    lo, hi, side, edge_of = np.asarray(lo), np.asarray(hi), np.asarray(side), np.asarray(edge_of)
    other = np.full(len(lo), -1, dtype=np.int64)
    for k in range(len(lo)):
        across = np.where((edge_of == edge_of[k]) & (side == -side[k]) & (lo < hi[k] - 6.0) & (hi > lo[k] + 6.0))[0]
        if len(across):
            other[k] = across[np.argmax(np.minimum(hi[across], hi[k]) - np.maximum(lo[across], lo[k]))]
    return Sidewalks(
        **{name: np.concatenate(values) for name, values in cols.items()}, kerb_y=np.vstack(kerbs),
        base=np.asarray(base, dtype=np.int64), side=side, half=np.asarray(half), lo=lo, hi=hi, other=other,
    )


__all__ = ["MPH", "PathTable", "Sidewalks", "Stop", "build_paths", "build_sidewalks"]
