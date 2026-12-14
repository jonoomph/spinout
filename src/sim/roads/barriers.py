"""Concrete walls beside the road.

A wall is a run of concrete barrier (the sloped kind that lines highways)
along one side of a road.  They stand in three places:

* along stretches of a road's edge, on one side or both;
* leading up to and away from a bridge, joined to its parapet;
* down both sides of some exit ramps, from where the ramp has parted from
  the highway until just before the stop line: a narrow concrete corridor.

Walls are solid: a car that touches one has crashed.  They never stand across
a junction, in front of a building, or beside a sidewalk, so nobody on foot
ever has to pass through one.

The same roads always get the same walls, and no other random draw is
disturbed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .conventions import Convention, US
from .surface_marks import grid_points

WALL_HEIGHT = 0.81         # m: the usual highway barrier
WALL_HEIGHT_TALL = 1.07
WALL_BASE = 0.30           # m: half the width of its foot
WALL_BURY = 0.45           # m the foot goes into the ground, so a slope never shows under it
WALL_STEP = 2.0            # m between cross-sections
WALL_JOINT = 3.66          # m: one cast section (12 ft)
END_SLOPE = 4.0            # m over which a wall's end rises from the ground
SIDE_OFFSET = 0.30         # m from the edge of the shoulder to the middle of a roadside wall
RAMP_INSET = (0.55, 0.5)   # a ramp's walls stand this far out from its lane line: at least, and share of the shoulder
RAMP_WALL_CHANCE = 0.6     # an exit ramp is a concrete corridor this often
ON_RAMP_WALL_CHANCE = 0.2
RAMP_STOP_CLEAR = 11.0     # m between the end of a ramp's walls and its stop line
BRIDGE_WALL_CHANCE = 0.55
BUILDING_CLEAR = 26.0      # m kept between a roadside wall and any building
MIN_LENGTH = 24.0

CONCRETE = np.array([0.64, 0.63, 0.60])
# Sections along a road for each 500 m of it, by class.
SECTION_RATE = {"highway": 1.7, "arterial": 0.9, "rural": 0.45, "street": 0.0, "ramp": 0.0}


@dataclass
class Wall:
    """One run of wall.

      edge / side: the road, and which side of it (+1 left of its direction, -1 right)
      start_s / end_s: stations it runs between (``start_s < end_s``)
      offset: metres from the road's centreline to the middle of the wall
      height: metres
      kind: ``"side"``, ``"bridge"`` or ``"ramp"``
      square_start / square_end: that end stands at full height against a
        bridge's parapet; any other end slopes up from the ground
    """

    edge: int
    side: float
    start_s: float
    end_s: float
    offset: float
    height: float = WALL_HEIGHT
    kind: str = "side"
    square_start: bool = False
    square_end: bool = False


# ---------------------------------------------------------------------------
# Where they go


def _subtract(pieces: List[Tuple[float, float]], lo: float, hi: float) -> List[Tuple[float, float]]:
    out = []
    for a, c in pieces:
        if hi <= a or lo >= c:
            out.append((a, c))
            continue
        if lo > a:
            out.append((a, lo))
        if hi < c:
            out.append((hi, c))
    return out


def _free_stretches(built, b, grid, side: float) -> List[Tuple[float, float]]:
    """Stations of ``b`` where a wall could stand on one side."""
    from .mesh import _gore_limits
    from .streetscape import open_stretches, sidewalk_stretches

    edge = b.edge
    pieces = [(lo + 6.0, hi - 6.0) for lo, hi in open_stretches(built, b, side) if hi - lo > 12.0]
    pieces = [(max(a, 8.0), min(c, edge.length - 8.0)) for a, c in pieces]
    # Not through a tunnel or along a bridge, which have walls of their own.
    for span in edge.spans:
        pad = 6.0 if span.kind == "tunnel" else 0.0
        pieces = _subtract(pieces, span.start_s - pad, span.end_s + pad)
    # Not where a ramp still runs along this road's edge.
    limit = _gore_limits(built, b, grid).get(side)
    if limit is not None:
        shared = np.where(np.isfinite(limit))[0]
        if len(shared):
            pieces = _subtract(pieces, float(grid.s[shared[0]]) - 10.0, float(grid.s[shared[-1]]) + 10.0)
    # Not beside a sidewalk: people cross from one.
    for walk_side, lo, hi, _ in sidewalk_stretches(built, b):
        if walk_side == side:
            pieces = _subtract(pieces, lo - 3.0, hi + 3.0)
    return [(a, c) for a, c in pieces if c - a >= MIN_LENGTH]


def _fit(pieces: List[Tuple[float, float]], lo: float, hi: float) -> Optional[Tuple[float, float]]:
    """The longest part of ``lo..hi`` that lies in one free piece."""
    best = None
    for a, c in pieces:
        p, q = max(a, lo), min(c, hi)
        if q - p >= MIN_LENGTH and (best is None or q - p > best[1] - best[0]):
            best = (p, q)
    return best


def _near_building(b, wall: Wall, buildings) -> bool:
    if buildings is None:
        return False
    stations = np.arange(wall.start_s, wall.end_s + 1e-6, 6.0)
    points = b.edge.points_at(stations, wall.side * wall.offset)
    dist, _ = buildings.query(points, distance_upper_bound=BUILDING_CLEAR)
    return bool(np.isfinite(dist).any())


def _ramp_walls(built, grids, junction, leg, exit_ramp: bool) -> List[Wall]:
    """Walls down both sides of one ramp."""
    from .junctions import approaches
    from .mesh import _gore_limits

    network = built.network
    b = built.edges[leg.edge]
    edge, spec, grid = b.edge, b.edge.spec, grids[leg.edge]
    inset = max(RAMP_INSET[0], RAMP_INSET[1] * spec.shoulder)
    offset = spec.half_road + inset + WALL_BASE
    # The end that meets the cross road: stop short of its stop line.
    other = edge.end_junction if exit_ramp else edge.start_junction
    cross = network.junctions.get(other) if other is not None else None
    lo, hi = 15.0, edge.length - 15.0
    if cross is not None and cross.kind == "cross":
        line = next((a.line_s for a in approaches(network, cross) if a.edge == edge.id), None)
        radius = float(cross.corner_radius)
        if exit_ramp:
            hi = min(edge.length - radius - 6.0, (line if line is not None else edge.length) - RAMP_STOP_CLEAR)
        else:
            lo = radius + 10.0
    limits = _gore_limits(built, b, grid)
    walls = []
    for side in (1.0, -1.0):
        a, c = lo, hi
        limit = limits.get(side)
        if limit is not None:
            # Beside the highway: only once the two roads have parted far enough for a wall between them.
            tight = np.where(np.isfinite(limit) & (limit < offset + WALL_BASE + 0.5))[0]
            if len(tight):
                if exit_ramp:
                    a = max(a, float(grid.s[tight[-1]]) + 2.0)
                else:
                    c = min(c, float(grid.s[tight[0]]) - 2.0)
        for span in edge.spans:
            if span.start_s < c and span.end_s > a:
                a, c = (a, span.start_s) if span.start_s - a > c - span.end_s else (span.end_s, c)
        if c - a >= MIN_LENGTH:
            walls.append(Wall(edge.id, side, float(a), float(c), float(offset), WALL_HEIGHT, "ramp"))
    return walls


def plan_walls(built, convention: Convention = US, buildings=None, seed: Optional[int] = None) -> List[Wall]:
    """Choose this world's walls.  ``buildings`` is the ``(n, 2)`` map positions of its buildings, if any."""
    from scipy.spatial import cKDTree

    from .mesh import _EdgeGrid
    from .roadworks import network_seed

    network = built.network
    if network.template == "town" or network.template.startswith("track"):
        return []
    rng = np.random.default_rng([(network_seed(network) if seed is None else int(seed)) & 0x7FFFFFFF, 6113])
    tree = cKDTree(np.asarray(buildings, dtype=float).reshape(-1, 2)) if buildings is not None and len(buildings) else None
    grids = {b.edge.id: _EdgeGrid(b) for b in built.edges.values()}
    walls: List[Wall] = []

    # Ramps first: exits more often than entries.
    for key in sorted(network.junctions):
        junction = network.junctions[key]
        if junction.kind != "ramp":
            continue
        for leg in junction.legs:
            exit_ramp = leg.end == "start"
            if rng.random() < (RAMP_WALL_CHANCE if exit_ramp else ON_RAMP_WALL_CHANCE):
                walls += _ramp_walls(built, grids, junction, leg, exit_ramp)

    for key in sorted(built.edges):
        b = built.edges[key]
        edge, spec = b.edge, b.edge.spec
        if spec.road_class == "ramp":
            continue
        free = {side: _free_stretches(built, b, grids[key], side) for side in (1.0, -1.0)}
        offset = spec.half_width + SIDE_OFFSET
        found: List[Wall] = []
        # Either end of a bridge, carrying its parapet on along the road.
        for span in edge.spans:
            if span.kind != "bridge" or rng.random() > BRIDGE_WALL_CHANCE:
                continue
            for lo, hi in ((span.start_s - float(rng.uniform(22.0, 70.0)), span.start_s),
                           (span.end_s, span.end_s + float(rng.uniform(22.0, 70.0)))):
                for side in (1.0, -1.0):
                    fit = _fit(free[side], lo, hi)
                    # Only if it reaches the bridge: a wall that stops short of it protects nothing.
                    before, after = abs(fit[1] - span.start_s) < 1.0 if fit else False, abs(fit[0] - span.end_s) < 1.0 if fit else False
                    if before or after:
                        found.append(Wall(edge.id, side, fit[0], fit[1], offset, 0.9, "bridge", after, before))
        # Sections along the road.
        for _ in range(int(rng.poisson(edge.length / 500.0 * SECTION_RATE.get(spec.road_class, 0.5)))):
            length = float(rng.choice([rng.uniform(30.0, 80.0), rng.uniform(80.0, 180.0), rng.uniform(180.0, 320.0)]))
            lo = float(rng.uniform(0.0, max(1.0, edge.length - length)))
            sides = (1.0, -1.0) if rng.random() < 0.35 else ((1.0,) if rng.random() < 0.5 else (-1.0,))
            height = WALL_HEIGHT_TALL if rng.random() < 0.3 else WALL_HEIGHT
            for side in sides:
                fit = _fit(free[side], lo, lo + length)
                if fit is not None:
                    found.append(Wall(edge.id, side, fit[0], fit[1], offset, height, "side"))
        for wall in found:
            if tree is not None and _near_building(b, wall, tree):
                continue
            # One wall at a time on each side of a stretch.
            if any(w.edge == wall.edge and w.side == wall.side and w.start_s < wall.end_s + 4.0
                   and w.end_s > wall.start_s - 4.0 for w in walls):
                continue
            walls.append(wall)
    return walls


# ---------------------------------------------------------------------------
# What they look like


def _profile(height: float) -> List[Tuple[float, float]]:
    """A barrier's cross-section, ``(metres from its middle, height)``, from one foot over the top to the other."""
    top = 0.085 + 0.02 * (height - WALL_HEIGHT)
    half = [(WALL_BASE, -WALL_BURY), (WALL_BASE, 0.075), (0.18, 0.33), (top, height)]
    return [(-o, h) for o, h in half] + [(o, h) for o, h in reversed(half)]


def wall_mesh(b, grid, wall: Wall) -> Tuple[np.ndarray, np.ndarray]:
    """One wall as lit triangles (``x y z nx ny nz r g b a``) and as boxes to run into (``x z yaw half_len half_wid y0 y1``)."""
    count = max(2, int(np.ceil((wall.end_s - wall.start_s) / WALL_STEP)) + 1)
    stations = np.linspace(wall.start_s, wall.end_s, count)
    foot = grid_points(grid, stations, np.full(count, wall.side * wall.offset))
    across = b.edge.points_at(stations, wall.side * (wall.offset + 1.0)) - b.edge.points_at(stations, wall.side * wall.offset)
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
    # An end slopes up from the ground, unless it stands against a bridge's parapet.
    from_start = np.full(count, np.inf) if wall.square_start else stations - wall.start_s
    from_end = np.full(count, np.inf) if wall.square_end else wall.end_s - stations
    scale = np.clip(0.12 + 0.88 * np.minimum(from_start, from_end) / END_SLOPE, 0.12, 1.0)
    profile = _profile(wall.height)
    rings = []
    for o, h in profile:
        ring = foot.copy()
        ring[:, 0] += across[:, 0] * o
        ring[:, 2] += across[:, 1] * o
        ring[:, 1] += np.where(h > 0.0, h * scale, h)
        rings.append(ring)
    # Each cast section a shade of its own; the sloped foot a little dirtier than the face.
    section = np.floor(0.5 * (stations[:-1] + stations[1:]) / WALL_JOINT).astype(np.int64)
    shade = 0.93 + 0.11 * (((section * 2654435761 + int(wall.edge) * 97 + int(wall.side > 0)) % 1000) / 1000.0)
    parts = []
    mid = 0.5 * (foot[:-1] + foot[1:])
    core = mid + np.array([0.0, 0.3, 0.0])
    for k, (a, c) in enumerate(zip(rings[:-1], rings[1:])):
        dirt = 0.86 if k in (1, len(rings) - 3) else (0.93 if k in (0, len(rings) - 2) else 1.0)
        colour = np.clip(CONCRETE[None, :] * (shade * dirt)[:, None], 0.0, 1.0)
        parts.append(_strip(a, c, colour, core))
    for i, inside in ((0, foot[1]), (-1, foot[-2])):
        cap = np.array([r[i] for r in rings])
        half = len(cap) // 2
        for k in range(half - 1):
            quad = [cap[k], cap[k + 1], cap[-1 - k], cap[-2 - k]]
            parts.append(_strip(np.array([quad[0], quad[1]]), np.array([quad[2], quad[3]]), CONCRETE[None, :] * 0.9, inside[None, :]))
    run = foot[1:] - foot[:-1]
    top = np.maximum(scale[:-1], scale[1:]) * wall.height
    boxes = np.column_stack([
        mid[:, 0], mid[:, 2], np.arctan2(run[:, 0], run[:, 2]), 0.5 * np.hypot(run[:, 0], run[:, 2]) + 0.05,
        np.full(len(mid), WALL_BASE - 0.05), np.minimum(foot[:-1, 1], foot[1:, 1]) - WALL_BURY,
        np.maximum(foot[:-1, 1], foot[1:, 1]) + top,
    ])
    return np.vstack(parts), boxes


def _strip(a: np.ndarray, c: np.ndarray, colour: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Flat-shaded quads between two rows of points, facing away from ``core`` (a point inside, for each quad or all).

    One colour (``(1, 3)``) or one for each quad.
    """
    a0, a1, c0, c1 = a[:-1], a[1:], c[:-1], c[1:]
    normal = np.cross(c0 - a0, a1 - a0)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    inward = np.einsum("ij,ij->i", normal, 0.25 * (a0 + a1 + c0 + c1) - core) < 0.0
    normal[inward] *= -1.0
    # Light off the road and the sky fills in the side away from the sun: lean every face a little skywards.
    normal = normal + np.array([0.0, 0.55, 0.0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    pos = np.stack([a0, c0, a1, a1, c0, c1], axis=1).reshape(-1, 3)
    colour = np.broadcast_to(colour, (len(a0), 3))
    return np.hstack([pos, np.repeat(normal, 6, axis=0), np.repeat(colour, 6, axis=0), np.ones((len(pos), 1))])


def build_walls(built, walls: List[Wall]) -> Tuple[np.ndarray, np.ndarray]:
    """Every wall's triangles, and the boxes a car can hit."""
    from .mesh import _EdgeGrid

    grids: Dict[int, object] = {}
    meshes, boxes = [], []
    for wall in walls:
        b = built.edges[wall.edge]
        grid = grids.get(wall.edge)
        if grid is None:
            grid = grids[wall.edge] = _EdgeGrid(b)
        mesh, box = wall_mesh(b, grid, wall)
        good = np.isfinite(mesh).all(axis=1).reshape(-1, 3).all(axis=1)
        meshes.append(mesh[np.repeat(good, 3)])
        boxes.append(box[np.isfinite(box).all(axis=1)])
    if not meshes:
        return np.zeros((0, 10), dtype="f4"), np.zeros((0, 7))
    return np.vstack(meshes).astype("f4"), np.vstack(boxes)


__all__ = ["Wall", "WALL_HEIGHT", "build_walls", "plan_walls", "wall_mesh"]
