"""The potholes of a world's roads, as the driver and the score see them.

The road builder breaks them into the pavement (``roads.plan.generate_surface_features``):
each a shape ``length`` by ``width`` (an ellipse, or squarer: ``shape``), turned ``yaw`` on
the road, at ``s`` along it and ``offset`` left of the middle, ``height`` deep (negative).
Only those a wheel drops into count: not a dip in the road, nor a hole smaller than a tyre's
footprint (it rolls over it), nor a manhole cover.  They are gathered in world terms so that

  * the driver knows each as a thing in the road lower than the car (``boxes``, kind
    ``THING`` with a negative height): it is kept out from under the wheels, gone round,
    or let pass between them;
  * a wheel dropping into one costs (:func:`drop_cost`), once a hole, and the drive goes on.

    holes = Holes.of(world)
    holes.see(world, wetness, rain)                # which can be seen, under snow and water
    holes.boxes()                                  # as the truth view takes road users
    holes.under(points)                            # which hole, if any, each wheel is in

A puddle standing over a hole can hide it altogether: one that cannot be seen is not
among :meth:`boxes`, so the driver (and whatever learns from what it is told) knows nothing
of it until a wheel drops in.  One that shows at all, even in part, is told of, and kept
clear of as any other.  A hole snow hides is no hole: the snow packs into it and fills it
(``roads.snow.fill_holes`` takes it out of the road).  One the snow only partly covers
(its rim where the tracks are worn through) is a hole, seen, and kept clear of.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

UID_BASE = 400000
#: What a wheel dropping into one costs, in the units of the drive's cost (one a second of
#: driving): from a shallow one at a crawl to the deepest at speed.  Deep this [m] or more,
#: and fast this [m/s] or more, counts in full.
DROP_LEAST, DROP_MOST = 3.0, 40.0
DROP_DEPTH = 0.08
DROP_SPEED = 15.0
#: Shallower than this [m] is a dip in the road, not a hole: neither avoided nor counted.
#: So is a hole a tyre (this radius [m]) drops into less than this far, as it rolls over it.
SHALLOW = 0.02
TYRE = 0.32
#: A hole of which less than this share can be seen (the rest under snow or water) is hidden.
SEEN_LEAST = 0.1
#: Snow thicker than this (``SnowRoad.alpha``) hides the pavement under it; a puddle deeper
#: than this (the share of the water's look, ``wetroad.py``) hides what lies under it.
SNOW_HIDES, WATER_HIDES = 0.55, 0.75
#: A hole this wide [m] or more costs this many times as much: a wheel falls right in.
DROP_WIDE, DROP_WIDE_MORE = 1.5, 1.0


@dataclass
class Holes:
    """Every pothole in a world: middle, the way its length lies, half its length and width, depth."""

    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_len: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_wid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    depth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    shape: np.ndarray = field(default_factory=lambda: np.zeros(0))       # 2 an ellipse, squarer above
    seen: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))   # whether each shows (see ``see``)
    where: list = field(default_factory=list)        # the road and feature of each: (built edge, feature)

    def __len__(self) -> int:
        return len(self.x)

    @classmethod
    def of(cls, world) -> "Holes":
        rows, where = [], []
        built = getattr(world, "built", None)
        for b in (getattr(built, "edges", None) or {}).values():
            for f in getattr(b, "features", None) or ():
                if f.get("kind") != "pothole" or drop(f) < SHALLOW:
                    continue
                s, off = float(f["s"]), float(f["offset"])
                x, z = b.edge.offset_point(s, off)
                dx, dz = b.edge.direction_at(s)
                # Its length lies turned ``yaw`` from the road, towards its left (-dz, dx).
                yaw = float(f.get("yaw", 0.0))
                lx, lz = dx * math.cos(yaw) - dz * math.sin(yaw), dz * math.cos(yaw) + dx * math.sin(yaw)
                rows.append((x, z, math.atan2(lx, lz), 0.5 * float(f["length"]), 0.5 * float(f["width"]),
                             -float(f["height"]), float(f.get("shape", 2.0))))
                where.append((b, f))
        if not rows:
            return cls()
        a = np.asarray(rows, dtype=float)
        return cls(*(a[:, k] for k in range(7)), seen=np.ones(len(a), dtype=bool), where=where)

    def see(self, world, wetness: float = 0.0, rain: float = 0.0, trail: bool = False) -> np.ndarray:
        """Which holes can be seen: not under snow (``world.snow``), nor under a puddle, with the
        road this wet (``wetness``, 0 or 1) and the rain this hard (0 to 1).  Sets ``seen``.

        Each is looked at over a few dozen points within it, as the road is drawn there.
        """
        seen = np.ones(len(self), dtype=bool)
        snow = getattr(world, "snow", None)
        wet = min(wetness + 0.45 * rain, 1.0)
        for k, (b, f) in enumerate(self.where):
            s, off = _inside(f)
            if snow and b.edge.id in snow:
                hidden = snow[b.edge.id].alpha(b.edge.spec, s, off) >= SNOW_HIDES
            elif wet >= WATER_HIDES:
                xz = b.edge.points_at(s, 0.0)
                d = b.edge.points_at(s + 0.5, 0.0) - b.edge.points_at(s - 0.5, 0.0)
                d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
                xz = xz + np.column_stack([-d[:, 1], d[:, 0]]) * off[:, None]
                hidden = puddle(xz, wet, rain, trail) >= WATER_HIDES
            else:
                continue
            seen[k] = float(np.mean(~hidden)) >= SEEN_LEAST
        self.seen = seen
        return seen

    def boxes(self) -> Dict[str, np.ndarray]:
        """Each as a box on the road, as :meth:`Traffic.boxes` gives road users (kind ``THING``)."""
        from .truth import THING

        # Only those that can be seen (see ``see``); each keeps its own uid.
        k = np.flatnonzero(self.seen) if len(self.seen) == len(self) else np.arange(len(self))
        n = len(k)
        zeros = np.zeros(n)
        return {"x": self.x[k], "z": self.z[k], "y": zeros, "yaw": self.yaw[k], "half_len": self.half_len[k],
                "half_wid": self.half_wid[k], "vx": zeros, "vz": zeros, "klass": np.full(n, THING, dtype=np.int64),
                "uid": k.astype(np.int64) + UID_BASE, "height": -self.depth[k]}

    def under(self, points: np.ndarray) -> np.ndarray:
        """For each ``(x, z)`` point, the hole it is in (its index), or -1."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        out = np.full(len(points), -1)
        if not len(self):
            return out
        for k, (px, pz) in enumerate(points):
            reach = np.hypot(self.half_len, self.half_wid)
            near = np.flatnonzero((np.abs(self.x - px) < reach) & (np.abs(self.z - pz) < reach))
            if not near.size:
                continue
            dx, dz = px - self.x[near], pz - self.z[near]
            fx, fz = np.sin(self.yaw[near]), np.cos(self.yaw[near])
            along, across = dx * fx + dz * fz, dx * fz - dz * fx
            n = self.shape[near] if len(self.shape) else 2.0
            inside = np.abs(along / self.half_len[near]) ** n + np.abs(across / self.half_wid[near]) ** n < 1.0
            if inside.any():
                out[k] = int(near[np.argmax(inside)])
        return out


def _inside(f: dict, n: int = 7):
    """Points over the hole ``f``: ``(stations, offsets)``, on a grid ``n`` by ``n`` within its outline."""
    a, b = np.meshgrid(np.linspace(-0.9, 0.9, n), np.linspace(-0.9, 0.9, n), indexing="ij")
    shape = float(f.get("shape", 2.0))
    keep = np.abs(a) ** shape + np.abs(b) ** shape < 1.0
    along, across = a[keep] * 0.5 * float(f["length"]), b[keep] * 0.5 * float(f["width"])
    yaw = float(f.get("yaw", 0.0))
    c, sn = math.cos(yaw), math.sin(yaw)
    return float(f["s"]) + along * c - across * sn, float(f["offset"]) + along * sn + across * c


def _hash(p: np.ndarray) -> np.ndarray:
    """``hash`` of ``wetroad.FRAGMENT``, in 32-bit floats as the card works it out."""
    f = np.float32
    q = np.stack([p[:, 0], p[:, 1], p[:, 0]], axis=1).astype(f) * f(0.1031)
    q = q - np.floor(q)
    q = q + (q * (q[:, [1, 2, 0]] + f(33.33))).sum(axis=1, keepdims=True).astype(f)
    out = (q[:, 0] + q[:, 1]) * q[:, 2]
    return (out - np.floor(out)).astype(f)


def _noise(p: np.ndarray) -> np.ndarray:
    """``noise`` of ``wetroad.FRAGMENT``."""
    p = p.astype(np.float32)
    i = np.floor(p)
    t = p - i
    t = t * t * (np.float32(3.0) - np.float32(2.0) * t)
    a, b = _hash(i), _hash(i + np.array([1.0, 0.0], dtype=np.float32))
    c, d = _hash(i + np.array([0.0, 1.0], dtype=np.float32)), _hash(i + np.array([1.0, 1.0], dtype=np.float32))
    return (a + (b - a) * t[:, 0]) + ((c + (d - c) * t[:, 0]) - (a + (b - a) * t[:, 0])) * t[:, 1]


def puddle(xz: np.ndarray, wet: float, rain: float, trail: bool = False) -> np.ndarray:
    """How much a puddle stands at each ``(x, z)`` on the level, 0 to 1, as ``wetroad.FRAGMENT`` draws it
    (seen from close by: its finest ripple of shore counted in full)."""
    P = np.asarray(xz, dtype=np.float32).reshape(-1, 2)
    hollow = (0.40 * _noise(P * 0.16 + 3.7) + 0.42 * _noise(P * 0.36 - 8.2) + 0.18 * _noise(P * 1.3 + 1.9)
              + 0.035 * (_noise(P * 7.0) - 0.5))
    shore = 0.69 + (0.59 - 0.69) * min(max(rain, 0.0), 1.0) - (0.09 if trail else 0.0)
    soft = 0.012
    t = np.clip((hollow - (shore - soft)) / (2.0 * soft), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t) * min(wet, 1.0)


def under_snow(b, road, f: dict) -> bool:
    """Whether the hole ``f`` in the road ``b`` is under snow (``road``, its ``SnowRoad``): less than
    ``SEEN_LEAST`` of it shows.  Snow packs into such a hole and fills it (see ``snow.fill_holes``)."""
    s, off = _inside(f)
    return float(np.mean(road.alpha(b.edge.spec, s, off) < SNOW_HIDES)) < SEEN_LEAST


def drop(f: dict) -> float:
    """How far a tyre drops into the hole ``f`` (a feature, see the top): no further than it is
    deep, nor than a tyre sinks into a gap as short as the hole is narrow."""
    half = 0.5 * min(float(f["length"]), float(f["width"]))
    sink = TYRE - math.sqrt(max(TYRE * TYRE - half * half, 0.0)) if half < TYRE else TYRE
    return min(-float(f["height"]), sink)


def drop_cost(depth: float, speed: float, wide: float = 0.0) -> float:
    """What a wheel dropping into a hole ``depth`` deep and ``wide`` across [m] at ``speed`` [m/s] costs."""
    deep = min(max(depth, 0.0) / DROP_DEPTH, 1.0)
    pace = 0.25 + 0.75 * min(max(speed, 0.0) / DROP_SPEED, 1.0)
    big = 1.0 + DROP_WIDE_MORE * min(max(wide - 0.5, 0.0) / (DROP_WIDE - 0.5), 1.0)
    return (DROP_LEAST + (DROP_MOST - DROP_LEAST) * deep * pace) * big


__all__ = ["Holes", "drop", "drop_cost", "puddle", "UID_BASE"]
