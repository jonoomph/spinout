"""Trees: a wood or two, small clumps, and single trees dotted about.

All of a world's trees are one static mesh, built with array maths from a
handful of template shapes, so thousands cost little to make and one draw
call to show.  None stands on or beside a road, or inside a building.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .assemble import BuiltNetwork
from .streetscape import LEAVES, TRUNK, _lathe

TREE_BUDGET = 900          # most trees in one world
ROAD_CLEAR = 7.0           # m kept between a trunk and the edge of any road
BUILDING_CLEAR = 3.0
EDGE_CLEAR = 4.0           # m from the edge of the map
# Leaves that have turned: yellows, golds, oranges, reds and a brown.
FALL = ((0.62, 0.50, 0.08), (0.70, 0.52, 0.10), (0.66, 0.34, 0.07), (0.60, 0.24, 0.06), (0.50, 0.12, 0.07),
        (0.56, 0.42, 0.10), (0.42, 0.24, 0.10), (0.68, 0.44, 0.06))
CONIFER = ((0.10, 0.30, 0.17), (0.08, 0.26, 0.16), (0.13, 0.33, 0.15))


def _templates() -> List[Tuple[np.ndarray, bool]]:
    """Unit trees (about 1 m crown radius, 1 m tall crowns): ``(triangles, is_conifer)``."""
    white = (1.0, 1.0, 1.0, 1.0)
    origin = (0.0, 0.0, 0.0)
    out = []
    for squash in (1.0, 0.8, 1.25):
        crown = [(0.0, 0.55), (0.75, 0.8), (1.0, 1.15 * squash), (0.7, 1.55 * squash), (0.0, 1.8 * squash)]
        out.append((np.vstack([_lathe(origin, [(0.13, 0.0), (0.09, 0.7)], 5, TRUNK), _lathe(origin, crown, 6, white)]), False))
    for tiers in (2, 3):
        parts = [_lathe(origin, [(0.1, 0.0), (0.07, 0.5)], 5, TRUNK)]
        for k in range(tiers):
            low = 0.35 + 0.55 * k
            parts.append(_lathe(origin, [(0.0, low), (0.8 - 0.2 * k, low), (0.0, low + 1.0)], 6, white))
        out.append((np.vstack(parts), True))
    return out


def tree_sites(terrain, built: BuiltNetwork, buildings: Optional[dict], rng, budget: int = TREE_BUDGET,
               ponds: Sequence = ()) -> np.ndarray:
    """Where trees stand: ``(n, 2)`` map positions, clear of roads and buildings."""
    width, height = terrain.width, terrain.height
    town = built.network.template == "town"
    area = width * height
    points = []
    # A wood or two: dense, with ragged edges.
    for _ in range(int(rng.integers(1, 4)) if not town else 1):
        centre = rng.uniform([0.1 * width, 0.1 * height], [0.9 * width, 0.9 * height])
        radius = float(rng.uniform(35.0, 85.0))
        count = int(min(0.34 * budget, math.pi * radius * radius / 38.0))
        r = radius * np.sqrt(rng.random(count)) * rng.uniform(0.75, 1.15, count)
        a = rng.uniform(0.0, 2.0 * math.pi, count)
        stretch = rng.uniform(0.6, 1.0)
        points.append(centre + np.column_stack([r * np.cos(a), r * np.sin(a) * stretch]))
    # Clumps of a few trees.
    for _ in range(int(area / 26000.0) + 6):
        centre = rng.uniform([0.0, 0.0], [width, height])
        count = int(rng.integers(3, 10))
        points.append(centre + rng.normal(0.0, float(rng.uniform(4.0, 9.0)), (count, 2)))
    # Single trees.
    points.append(rng.uniform([0.0, 0.0], [width, height], (int(area / 9000.0) + 20, 2)))
    pts = np.vstack(points)
    ok = (
        (pts[:, 0] > EDGE_CLEAR) & (pts[:, 0] < width - EDGE_CLEAR)
        & (pts[:, 1] > EDGE_CLEAR) & (pts[:, 1] < height - EDGE_CLEAR)
    )
    pts = pts[ok]

    # Clear of every road (through its whole width) and every building.
    centres = np.vstack([b.centers for b in built.edges.values()])
    reach = np.concatenate([
        np.full(len(b.centers), b.edge.spec.half_width + ROAD_CLEAR) for b in built.edges.values()
    ])
    dist, idx = cKDTree(centres).query(pts, k=min(6, len(centres)))
    pts = pts[~(dist < reach[idx]).any(axis=1)]
    instances = (buildings or {}).get("instances") or []
    if instances and len(pts):
        at = np.array([inst.center for inst in instances], dtype=float)
        size = np.array([0.5 * math.hypot(inst.width, inst.depth) + BUILDING_CLEAR for inst in instances])
        dist, idx = cKDTree(at).query(pts, k=min(4, len(at)))
        dist, idx = dist.reshape(len(pts), -1), idx.reshape(len(pts), -1)
        pts = pts[~(dist < size[idx]).any(axis=1)]
    # None in the water, though they may stand on the bank.
    for pond in ponds:
        if len(pts):
            pts = pts[np.hypot(pts[:, 0] - pond.x, pts[:, 1] - pond.z) > pond.radius * 1.3]
    # Trunks do not share a spot.
    if len(pts) > 1:
        pairs = cKDTree(pts).query_pairs(1.8, output_type="ndarray")
        drop = np.zeros(len(pts), dtype=bool)
        if len(pairs):
            drop[pairs[:, 1]] = True
        pts = pts[~drop]
    if len(pts) > budget:
        pts = pts[np.sort(rng.choice(len(pts), budget, replace=False))]
    return pts


def autumn_share(seed: int) -> float:
    """The share of leafy plants that have turned: the season of a world.

    Usually summer with the odd yellow tree, sometimes full autumn.
    """
    rng = np.random.default_rng(int(seed) + 6113)
    return float(rng.choice([0.05, 0.12, 0.45, 0.8], p=[0.4, 0.25, 0.2, 0.15]))


def build_trees(terrain, built: BuiltNetwork, buildings: Optional[dict] = None, seed: int = 0,
                budget: int = TREE_BUDGET, sites_out: Optional[list] = None, ponds: Sequence = ()) -> np.ndarray:
    """Every tree of a world as ``x y z nx ny nz r g b a`` triangles.

    ``sites_out``, if given, collects where each stands as ``("tree", x, y, z)``.
    """
    rng = np.random.default_rng(int(seed) + 4409)
    sites = tree_sites(terrain, built, buildings, rng, budget, ponds)
    if not len(sites):
        return np.zeros((0, 10), dtype="f4")
    ground = np.array([float(terrain._height_from_grid(float(x), float(z))) for x, z in sites]) - 0.2
    if sites_out is not None:
        sites_out.extend(("tree", float(x), float(y), float(z)) for (x, z), y in zip(sites, ground))
    templates = _templates()
    # Woods lean one way or the other: mostly leafy, or mostly conifer.
    conifer_share = float(rng.choice([0.15, 0.3, 0.7]))
    autumn = autumn_share(seed)
    kind = np.where(rng.random(len(sites)) < conifer_share, rng.integers(3, 5, len(sites)), rng.integers(0, 3, len(sites)))
    spread = rng.uniform(1.6, 3.2, len(sites))
    tall = rng.uniform(3.0, 6.5, len(sites))
    turn = rng.uniform(0.0, 2.0 * math.pi, len(sites))
    tint = rng.uniform(0.8, 1.12, len(sites))
    parts = []
    for k, (shape, conifer) in enumerate(templates):
        chosen = np.where(kind == k)[0]
        if not len(chosen):
            continue
        n, m = len(chosen), len(shape)
        palette = np.array(CONIFER if conifer else LEAVES)
        leaf = palette[rng.integers(len(palette), size=n)] * tint[chosen, None]
        if not conifer:
            # Leafy trees that have turned: a few in any wood, most of them in autumn.
            turned = rng.random(n) < autumn
            fall = np.array(FALL)[rng.integers(len(FALL), size=n)] * rng.uniform(0.85, 1.1, (n, 1))
            # Some are only part way there.
            part = rng.uniform(0.55, 1.0, (n, 1))
            leaf = np.where(turned[:, None], leaf * (1.0 - part) + fall * part, leaf)
        w = spread[chosen] * (0.62 if conifer else 1.0)
        h = tall[chosen] * (1.25 if conifer else 1.0) / 1.8
        cos, sin = np.cos(turn[chosen])[:, None], np.sin(turn[chosen])[:, None]
        x, y, z = shape[None, :, 0], shape[None, :, 1], shape[None, :, 2]
        out = np.empty((n, m, 10), dtype="f4")
        out[..., 0] = sites[chosen, 0, None] + (x * cos - z * sin) * w[:, None]
        out[..., 1] = ground[chosen, None] + y * h[:, None]
        out[..., 2] = sites[chosen, 1, None] + (x * sin + z * cos) * w[:, None]
        nx, nz = shape[None, :, 3], shape[None, :, 5]
        out[..., 3] = nx * cos - nz * sin
        out[..., 4] = shape[None, :, 4]
        out[..., 5] = nx * sin + nz * cos
        # Template leaves are white; trunks keep their own colour.
        is_leaf = (shape[:, 6] > 0.99) & (shape[:, 7] > 0.99)
        out[..., 6:9] = np.where(is_leaf[None, :, None], np.clip(leaf, 0.0, 1.0)[:, None, :], shape[None, :, 6:9])
        out[..., 9] = 1.0
        parts.append(out.reshape(-1, 10))
    return np.vstack(parts)


__all__ = ["autumn_share", "build_trees", "tree_sites", "TREE_BUDGET"]
