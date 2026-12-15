"""The potholes of a world's roads, as the driver and the score see them.

The road builder breaks them into the pavement (``roads.plan.generate_surface_features``):
each an ellipse ``length`` by ``width`` at ``s`` along its road and ``offset`` left of the
middle, ``height`` deep (negative).  Here they are gathered in world terms so that

  * the driver knows each as a thing in the road lower than the car (``boxes``, kind
    ``THING`` with a negative height): it is kept out from under the wheels, gone round,
    or let pass between them;
  * a wheel dropping into one costs (:func:`drop_cost`), once a hole, and the drive goes on.

    holes = Holes.of(world)
    holes.boxes()                                  # as the truth view takes road users
    holes.under(points)                            # which hole, if any, each wheel is in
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
SHALLOW = 0.02


@dataclass
class Holes:
    """Every pothole in a world: middle, the way its length lies, half its length and width, depth."""

    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_len: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_wid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    depth: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self) -> int:
        return len(self.x)

    @classmethod
    def of(cls, world) -> "Holes":
        rows = []
        built = getattr(world, "built", None)
        for b in (getattr(built, "edges", None) or {}).values():
            for f in getattr(b, "features", None) or ():
                if f.get("kind") != "pothole" or -float(f["height"]) < SHALLOW:
                    continue
                s, off = float(f["s"]), float(f["offset"])
                x, z = b.edge.offset_point(s, off)
                d = b.edge.direction_at(s)
                rows.append((x, z, math.atan2(d[0], d[1]), 0.5 * float(f["length"]), 0.5 * float(f["width"]),
                             -float(f["height"])))
        if not rows:
            return cls()
        a = np.asarray(rows, dtype=float)
        return cls(*(a[:, k] for k in range(6)))

    def boxes(self) -> Dict[str, np.ndarray]:
        """Each as a box on the road, as :meth:`Traffic.boxes` gives road users (kind ``THING``)."""
        from .truth import THING

        n = len(self)
        zeros = np.zeros(n)
        return {"x": self.x, "z": self.z, "y": zeros, "yaw": self.yaw, "half_len": self.half_len,
                "half_wid": self.half_wid, "vx": zeros, "vz": zeros, "klass": np.full(n, THING, dtype=np.int64),
                "uid": np.arange(n, dtype=np.int64) + UID_BASE, "height": -self.depth}

    def under(self, points: np.ndarray) -> np.ndarray:
        """For each ``(x, z)`` point, the hole it is in (its index), or -1."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        out = np.full(len(points), -1)
        if not len(self):
            return out
        for k, (px, pz) in enumerate(points):
            near = np.flatnonzero((np.abs(self.x - px) < 1.0) & (np.abs(self.z - pz) < 1.0))
            if not near.size:
                continue
            dx, dz = px - self.x[near], pz - self.z[near]
            fx, fz = np.sin(self.yaw[near]), np.cos(self.yaw[near])
            along, across = dx * fx + dz * fz, dx * fz - dz * fx
            inside = (along / self.half_len[near]) ** 2 + (across / self.half_wid[near]) ** 2 < 1.0
            if inside.any():
                out[k] = int(near[np.argmax(inside)])
        return out


def drop_cost(depth: float, speed: float) -> float:
    """What a wheel dropping into a hole ``depth`` deep at ``speed`` [m/s] costs."""
    deep = min(max(depth, 0.0) / DROP_DEPTH, 1.0)
    pace = 0.25 + 0.75 * min(max(speed, 0.0) / DROP_SPEED, 1.0)
    return DROP_LEAST + (DROP_MOST - DROP_LEAST) * deep * pace


__all__ = ["Holes", "drop_cost", "UID_BASE"]
