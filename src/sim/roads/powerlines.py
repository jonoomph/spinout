"""Power lines along the roads, and the places birds sit: wires, poles, signs and roof edges.

    lines = build_powerlines(terrain, built, seed, sites=world.sites, buildings=world.buildings, ponds=world.ponds)
    lines.mesh        # x y z nx ny nz r g b a triangles: poles, crossarms and sagging wires
    lines.poles       # (n, 3) the foot of each pole
    perches(world)    # (m, 5) x y z yaw kind: everywhere a bird may sit, facing the road

Out of town most roads have a line of wooden poles down one side, about forty
metres apart, carrying three wires on a crossarm and a lower cable; in town the
streets carry them too.  Each wire sags between its poles (a parabola, the
nearer for a short span).  A line breaks where a pole would stand in a junction,
in a pond, on a bridge, or against a building or tree, and starts again beyond.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..actors.mesh import MeshBuilder, Part

WOOD = (0.36, 0.30, 0.24)
GREY_WOOD = (0.46, 0.43, 0.40)
WIRE = (0.10, 0.10, 0.11)
INSULATOR = (0.55, 0.62, 0.58)
TRANSFORMER = (0.52, 0.54, 0.55)

# Kinds of perch, as birds use them.
WIRE_PERCH, POLE_PERCH, SIGN_PERCH, ROOF_PERCH = 0, 1, 2, 3


@dataclass
class PowerLines:
    mesh: np.ndarray = field(default_factory=lambda: np.zeros((0, 10), dtype="f4"))
    poles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    perches: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))    # x y z yaw kind


def _sag(a: np.ndarray, b: np.ndarray, sag: float, t: np.ndarray) -> np.ndarray:
    """Points of a wire hung from ``a`` to ``b``, ``sag`` metres low in the middle."""
    p = a[None, :] + (b - a)[None, :] * t[:, None]
    p[:, 1] -= sag * 4.0 * t * (1.0 - t)
    return p


def _wire(mb: MeshBuilder, points: np.ndarray, radius: float) -> None:
    """A thin square tube through ``points``."""
    for p, q in zip(points[:-1], points[1:]):
        mb.frustum(p, q, radius, radius, 3)


def build_powerlines(terrain, built, seed: int = 0, sites: Optional[list] = None, buildings: Optional[dict] = None,
                     ponds: Sequence = ()) -> PowerLines:
    """The power lines of a network (see the module docstring); ``sites`` gets each pole as ``("power_pole", x, y, z)``."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(int(seed) + 6607)
    network = built.network
    town = network.template == "town"
    # Every road's centre, to keep poles out of junctions and off other roads.
    centres, reach = [], []
    for b in built.edges.values():
        centres.append(b.centers)
        reach.append(np.full(len(b.centers), b.edge.spec.half_width + 1.6))
    if not centres:
        return PowerLines()
    centres, reach = np.vstack(centres), np.concatenate(reach)
    roads = cKDTree(centres)
    things = [(x, z) for _, x, _, z in (sites or [])]
    for inst in (buildings or {}).get("instances", []):
        things.append(tuple(inst.center))
    things_tree = cKDTree(np.asarray(things, dtype=float).reshape(-1, 2)) if things else None
    homes = (buildings or {}).get("instances", [])

    def clear(x: float, z: float) -> bool:
        if not (4.0 < x < terrain.width - 4.0 and 4.0 < z < terrain.height - 4.0):
            return False
        for idx in roads.query_ball_point((x, z), 18.0):
            if math.hypot(centres[idx, 0] - x, centres[idx, 1] - z) < reach[idx]:
                return False
        if things_tree is not None:
            for idx in things_tree.query_ball_point((x, z), 12.0):
                tx, tz = things[idx]
                if idx >= len(things) - len(homes):
                    h = homes[idx - (len(things) - len(homes))]
                    if math.hypot(tx - x, tz - z) < 0.62 * math.hypot(h.width, h.depth) + 1.0:
                        return False
                elif math.hypot(tx - x, tz - z) < 1.6:
                    return False
        return not any(p.contains(x, z, 2.0) for p in ponds)

    mb = MeshBuilder()
    poles: List[Tuple[float, float, float]] = []
    perches: List[Tuple[float, float, float, float, int]] = []
    for b in built.edges.values():
        spec = b.edge.spec
        if spec.road_class in ("highway", "ramp"):
            continue                                # big roads: the lines cross elsewhere
        length = float(b.s[-1] - b.s[0]) if len(b.s) else 0.0
        if length < 60.0 or rng.random() < (0.25 if town else 0.3):
            continue
        side = float(rng.choice([-1.0, 1.0]))
        gap = float(rng.uniform(34.0, 46.0))
        sidewalk = spec.sidewalk if spec.sidewalk else (2.2 if town else 0.0)
        out = spec.half_width + sidewalk + float(rng.uniform(1.4, 3.0)) + (0.0 if town else 1.0)
        height = float(rng.uniform(9.0, 11.0))
        colour = WOOD if rng.random() < 0.6 else GREY_WOOD
        line: List[np.ndarray] = []
        stations = np.arange(float(b.s[0]) + 0.5 * gap, float(b.s[-1]) - 10.0, gap)
        for s in stations:
            i = int(np.clip(np.searchsorted(b.s, s), 0, len(b.s) - 1))
            if b.span_code[i] != 0:
                line.append(None)
                continue
            d = b.dirs[i]
            left = np.array([-d[1], d[0]])
            x, z = b.centers[i] + left * side * out
            x, z = float(x), float(z)
            if not clear(x, z):
                line.append(None)
                continue
            y = float(terrain.get_height(x, z, include_features=False))
            if not np.isfinite(y):
                line.append(None)
                continue
            lean = rng.normal(0.0, 0.012, 2)
            top = np.array([x + lean[0] * height, y + height, z + lean[1] * height])
            # The pole, its crossarm across the line, insulators on it, now and then a transformer.
            mb.use(Part.TRIM, colour)
            mb.frustum((x, y - 0.3, z), top, 0.15, 0.11, 7)
            across = np.array([left[0], 0.0, left[1]])
            arm = top + np.array([0.0, -0.35, 0.0])
            mb.box(arm, (0.1, 0.1, 0.1))
            mb.frustum(arm - across * 1.15, arm + across * 1.15, 0.055, 0.055, 4)
            mb.use(Part.TRIM, INSULATOR)
            ends = []
            for k in (-1.0, 0.0, 1.0):
                foot = arm + across * 0.95 * k + np.array([0.0, 0.05, 0.0])
                if k == 0.0:
                    foot = top + np.array([0.0, 0.02, 0.0])
                mb.frustum(foot, foot + np.array([0.0, 0.16, 0.0]), 0.04, 0.03, 5)
                ends.append(foot + np.array([0.0, 0.17, 0.0]))
            low = top + np.array([0.0, -2.6, 0.0]) - across * 0.17
            ends.append(low)
            if rng.random() < 0.12:
                mb.use(Part.TRIM, TRANSFORMER)
                can = top + np.array([0.0, -1.6, 0.0]) + across * 0.0 - np.array([d[0], 0.0, d[1]]) * 0.45
                mb.frustum(can - np.array([0.0, 0.45, 0.0]), can + np.array([0.0, 0.45, 0.0]), 0.26, 0.26, 8)
            poles.append((x, y, z))
            if sites is not None:
                sites.append(("power_pole", x, y, z))
            # Birds sit on the top and the crossarm's ends, looking at the road.
            face = math.atan2(-left[0] * side, -left[1] * side)
            perches.append((float(top[0]), float(top[1]) + 0.22, float(top[2]), face, POLE_PERCH))
            for k in (-1.0, 1.0):
                p = arm + across * 1.1 * k
                perches.append((float(p[0]), float(p[1]) + 0.05, float(p[2]), face, POLE_PERCH))
            line.append(np.array(ends))
        # Wires from each pole to the next, while the line is unbroken.
        mb.use(Part.TRIM, WIRE)
        for a, c in zip(line[:-1], line[1:]):
            if a is None or c is None:
                continue
            span = float(np.linalg.norm(c[0] - a[0]))
            if span > 1.6 * gap:
                continue
            for w in range(4):
                sag = (0.008 + 0.0006 * span) * span * (1.4 if w == 3 else 1.0)
                t = np.linspace(0.0, 1.0, 12)
                pts = _sag(a[w], c[w], sag, t)
                _wire(mb, pts, 0.012 if w < 3 else 0.02)
                # Where a bird may land on it: every so often along it, facing across the road.
                d2 = c[w] - a[w]
                yaw_along = math.atan2(d2[0], d2[2])
                for u in np.linspace(0.1, 0.9, 9):
                    p = _sag(a[w], c[w], sag, np.array([u]))[0]
                    facing = yaw_along + (math.pi / 2.0 if rng.random() < 0.5 else -math.pi / 2.0)
                    perches.append((float(p[0]), float(p[1]) + 0.015, float(p[2]), facing, WIRE_PERCH))
    tri, _, _ = mb.arrays()
    return PowerLines(tri, np.asarray(poles, dtype=float).reshape(-1, 3), np.asarray(perches, dtype=float).reshape(-1, 5))


def perches(world) -> np.ndarray:
    """Everywhere a bird may sit in ``world``: ``(n, 5)`` x y z yaw kind.

    The wires and poles of its power lines, the tops of its signs, and the eaves of its
    buildings on the side that faces the road (a bird there looks down at the cars).
    """
    rows = [np.asarray(getattr(getattr(world, "powerlines", None), "perches", np.zeros((0, 5))), dtype=float).reshape(-1, 5)]
    out = []
    for sign in getattr(world.furniture, "signs", ()):
        v = np.asarray(sign.verts, dtype=float).reshape(-1, 5)[:, :3]
        if len(v) < 3:
            continue
        normal = np.cross(v[1] - v[0], v[2] - v[0])
        x, y, z = sign.position
        top = y + 0.5 * float(sign.size[1]) + 0.01
        out.append((float(x), float(top), float(z), math.atan2(normal[0], normal[2]), SIGN_PERCH))
    for b in (world.buildings or {}).get("instances", []):
        # Only a flat roof's parapet: a pitched roof's edge may be a gable, with nothing to stand on.
        if b.kind not in ("store", "apartment", "skyscraper", "small", "warehouse") or b.above >= 1.3:
            continue
        f = np.array([math.sin(b.rotation), math.cos(b.rotation)])
        r = np.array([f[1], -f[0]])
        y = b.base_height + b.height + b.above
        edge = np.asarray(b.center) + f * (0.5 * b.depth - 0.12)
        for u in np.linspace(-0.4, 0.4, 5):
            p = edge + r * u * b.width
            out.append((float(p[0]), float(y), float(p[1]), math.atan2(f[0], f[1]), ROOF_PERCH))
    rows.append(np.asarray(out, dtype=float).reshape(-1, 5))
    return np.vstack(rows)


__all__ = ["POLE_PERCH", "PowerLines", "ROOF_PERCH", "SIGN_PERCH", "WIRE_PERCH", "build_powerlines", "perches"]
