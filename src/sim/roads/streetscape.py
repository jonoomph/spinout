"""What stands beside the road in town, and the lights of a tunnel.

Town streets get paved sidewalks out to the building line (curving round each
corner), street lamps, trees, and the odd bench and litter bin.  Country roads
get none of it.  Everything here is for the eye only: nothing is solid.

``build_streetscape`` returns two triangle lists: lit geometry as
``x y z nx ny nz r g b a`` and glowing lamp faces as ``x y z r g b a``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assemble import TOWN_SIDEWALK, BuiltEdge, BuiltNetwork
from .mesh import _EdgeGrid, _corner_arcs, _edge_cuts, corner_rings

SIDEWALK_WIDTH = TOWN_SIDEWALK   # m from the kerb to the building line
KERB_HEIGHT = 0.14
PAVING_FALL = 0.012      # paving rises this much per metre away from the kerb, to drain
BACK_WALL = 1.2          # m of wall from the back of the paving down into the ground
SIDEWALK_STEP = 2.0      # m between cross-sections of a sidewalk
LAMP_SPACING = 34.0      # m between lamps on one side of a street
LAMP_HEIGHT = 6.4
TUNNEL_LIGHT_SPACING = 11.0
TUNNEL_LIGHT_CHANCE = 0.75

PAVING = (0.63, 0.62, 0.60, 1.0)
KERB = (0.50, 0.50, 0.49, 1.0)
METAL = (0.23, 0.25, 0.28, 1.0)
TRUNK = (0.36, 0.26, 0.17, 1.0)
WOOD = (0.47, 0.32, 0.19, 1.0)
BIN = (0.14, 0.27, 0.20, 1.0)
GLOW = (1.0, 0.93, 0.72, 1.0)
LEAVES = ((0.16, 0.42, 0.17), (0.20, 0.47, 0.19), (0.13, 0.36, 0.16), (0.27, 0.46, 0.16))


# ---------------------------------------------------------------------------
# Small solids


def _tris(points: np.ndarray, colour: Sequence[float]) -> np.ndarray:
    """Flat-shaded triangles from ``(n, 3, 3)`` corner positions."""
    points = np.asarray(points, dtype=float).reshape(-1, 3, 3)
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.maximum(length, 1e-9)
    # Flat ground reads best lit from above whichever way it was wound.
    out = np.empty((len(points) * 3, 10))
    out[:, :3] = points.reshape(-1, 3)
    out[:, 3:6] = np.repeat(normal, 3, axis=0)
    out[:, 6:] = colour
    return out


def _quad(a, b, c, d, colour) -> np.ndarray:
    """Two triangles over the quad ``a b c d`` given in order round its edge."""
    return _tris([[a, b, c], [a, c, d]], colour)


def _strip(left: np.ndarray, right: np.ndarray, colour) -> np.ndarray:
    """A ribbon between two rows of points, facing up."""
    a, b, c, d = left[:-1], right[:-1], right[1:], left[1:]
    tris = np.concatenate([np.stack([a, c, b], axis=1), np.stack([a, d, c], axis=1)])
    out = _tris(tris, colour)
    flip = out[:, 4] < 0.0
    out[flip, 3:6] *= -1.0
    return out


def _box(base, along, size: Tuple[float, float, float], colour) -> np.ndarray:
    """A box standing on ``base``: ``size`` is length (along), height, width."""
    base = np.asarray(base, dtype=float)
    a = np.array([along[0], 0.0, along[1]])
    a /= max(np.linalg.norm(a), 1e-9)
    w = np.array([-a[2], 0.0, a[0]])
    up = np.array([0.0, 1.0, 0.0])
    ha, hw = 0.5 * size[0] * a, 0.5 * size[2] * w
    low = [base - ha - hw, base + ha - hw, base + ha + hw, base - ha + hw]
    top = [p + up * size[1] for p in low]
    parts = [_quad(top[0], top[3], top[2], top[1], colour), _quad(low[0], low[1], low[2], low[3], colour)]
    for i in range(4):
        j = (i + 1) % 4
        parts.append(_quad(low[i], top[i], top[j], low[j], colour))
    return np.vstack(parts)


def _lathe(base, profile: Sequence[Tuple[float, float]], sides: int, colour, turn: float = 0.0) -> np.ndarray:
    """A solid of revolution on ``base``: ``profile`` is ``(radius, height)`` going up."""
    base = np.asarray(base, dtype=float)
    angle = turn + np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ring = np.column_stack([np.cos(angle), np.zeros(sides + 1), np.sin(angle)])
    tris = []
    for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
        low = base + ring * r0 + np.array([0.0, y0, 0.0])
        top = base + ring * r1 + np.array([0.0, y1, 0.0])
        for i in range(sides):
            if r0 > 1e-6:
                tris.append([low[i], top[i], low[i + 1]])
            if r1 > 1e-6:
                tris.append([low[i + 1], top[i], top[i + 1]])
    return _tris(np.array(tris), colour)


def _glow_quad(centre, along, length: float, width: float) -> np.ndarray:
    """A lit panel facing down, as ``x y z r g b a`` triangles."""
    centre = np.asarray(centre, dtype=float)
    a = np.array([along[0], 0.0, along[1]])
    a /= max(np.linalg.norm(a), 1e-9)
    w = np.array([-a[2], 0.0, a[0]])
    ha, hw = 0.5 * length * a, 0.5 * width * w
    p = [centre - ha - hw, centre + ha - hw, centre + ha + hw, centre - ha + hw]
    pts = np.array([p[0], p[1], p[2], p[0], p[2], p[3]])
    return np.hstack([pts, np.tile(GLOW, (6, 1))])


# ---------------------------------------------------------------------------
# Street furniture


def street_lamp(base, towards_road, rng) -> Tuple[np.ndarray, np.ndarray]:
    """A lamp post whose arm reaches out over the road."""
    base = np.asarray(base, dtype=float)
    t = np.array([towards_road[0], 0.0, towards_road[1]])
    t /= max(np.linalg.norm(t), 1e-9)
    height = LAMP_HEIGHT + float(rng.uniform(-0.5, 0.6))
    reach = float(rng.uniform(1.4, 2.2))
    parts = [_lathe(base, [(0.11, 0.0), (0.07, height)], 6, METAL)]
    arm = base + np.array([0.0, height - 0.06, 0.0]) + t * 0.5 * reach
    parts.append(_box(arm, (t[0], t[2]), (reach, 0.09, 0.09), METAL))
    head = base + np.array([0.0, height - 0.16, 0.0]) + t * reach
    parts.append(_box(head, (t[0], t[2]), (0.75, 0.13, 0.30), METAL))
    glow = _glow_quad(head - np.array([0.0, 0.012, 0.0]), (t[0], t[2]), 0.62, 0.22)
    return np.vstack(parts), glow


def street_tree(base, rng) -> np.ndarray:
    """A small street tree: a trunk and a faceted crown."""
    base = np.asarray(base, dtype=float)
    trunk = float(rng.uniform(1.9, 2.7))
    crown = float(rng.uniform(2.6, 4.2))
    girth = float(rng.uniform(1.1, 1.5))
    leaf = np.array(LEAVES[int(rng.integers(len(LEAVES)))]) * float(rng.uniform(0.85, 1.1))
    colour = (*np.clip(leaf, 0.0, 1.0), 1.0)
    profile = [
        (0.0, trunk - 0.4), (0.75 * girth, trunk + 0.12 * crown), (girth, trunk + 0.45 * crown),
        (0.7 * girth, trunk + 0.8 * crown), (0.0, trunk + crown),
    ]
    return np.vstack([
        _lathe(base, [(0.16, 0.0), (0.11, trunk)], 5, TRUNK),
        _lathe(base, profile, 7, colour, turn=float(rng.uniform(0.0, 1.0))),
    ])


def bench(base, facing) -> np.ndarray:
    """A slatted bench looking along ``facing``."""
    base = np.asarray(base, dtype=float)
    f = np.array([facing[0], 0.0, facing[1]])
    f /= max(np.linalg.norm(f), 1e-9)
    side = (-f[2], f[0])
    up = np.array([0.0, 1.0, 0.0])
    parts = [
        _box(base + up * 0.40, side, (1.6, 0.07, 0.46), WOOD),
        _box(base + up * 0.47 - f * 0.22, side, (1.6, 0.42, 0.06), WOOD),
    ]
    for end in (-0.65, 0.65):
        leg = base + np.array([side[0], 0.0, side[1]]) * end
        parts.append(_box(leg, side, (0.07, 0.40, 0.42), METAL))
    return np.vstack(parts)


def litter_bin(base) -> np.ndarray:
    return _lathe(base, [(0.24, 0.0), (0.28, 0.85), (0.2, 0.92)], 7, BIN)


# ---------------------------------------------------------------------------
# Sidewalks


def _ground(terrain, x: float, z: float) -> float:
    return float(terrain._height_from_grid(
        min(max(x, 0.0), terrain.width - 1e-6), min(max(z, 0.0), terrain.height - 1e-6)
    ))


def _on_map(terrain, x: float, z: float, margin: float = 1.0) -> bool:
    return margin < x < terrain.width - margin and margin < z < terrain.height - margin


def open_stretches(built: BuiltNetwork, b: BuiltEdge, side: float) -> List[Tuple[float, float]]:
    """Stations of ``b`` where a sidewalk can run on one side: clear of every corner."""
    edge = b.edge
    out, at = [], 0.0
    for lo, hi in sorted(_edge_cuts(built, b)[side]):
        if lo - at > 0.5:
            out.append((at, min(lo, edge.length)))
        at = max(at, hi)
    if edge.length - at > 0.5:
        out.append((at, edge.length))
    return out


def _kerb_foot(grid: _EdgeGrid, b: BuiltEdge, s: float, side: float) -> float:
    """Height of the road's edge, where the kerb stands, at one station."""
    y = float(grid.section(s, [side * b.edge.spec.half_width])[0, 1])
    return y if math.isfinite(y) else b.height_at(s)


def sidewalk_stretches(built: BuiltNetwork, b: BuiltEdge) -> List[Tuple[float, float, float, float]]:
    """Where ``b`` has a sidewalk: ``(side, from, to, width)`` of each stretch.

    Every street of a town has one on both sides.  Elsewhere a road has one
    if its spec says so, on the ground only: not on bridges or in tunnels.
    """
    spec = b.edge.spec
    town = built.network.template == "town"
    if not town and spec.sidewalk <= 0.0:
        return []
    out = []
    for side in (-1.0, 1.0):
        if not town and spec.sidewalk_side and side != float(spec.sidewalk_side):
            continue
        for lo, hi in open_stretches(built, b, side):
            if town:
                out.append((side, lo, hi, SIDEWALK_WIDTH))
                continue
            # Cut out bridges and tunnels, with a little room either end.
            pieces = [(lo + 2.0, hi - 2.0)]
            for span in b.edge.spans:
                a, c = span.start_s - 4.0, span.end_s + 4.0
                pieces = [q for p0, p1 in pieces for q in ((p0, min(p1, a)), (max(p0, c), p1))]
            out += [(side, p0, p1, float(spec.sidewalk)) for p0, p1 in pieces if p1 - p0 > 25.0]
    return out


def _sidewalk(grid: _EdgeGrid, b: BuiltEdge, side: float, lo: float, hi: float,
              width: float = SIDEWALK_WIDTH, ends: bool = False) -> List[np.ndarray]:
    """Kerb and paving along one side of a street between two stations.

    ``ends`` closes the two ends of the slab, for one that stops in the open.

    The paving is a level slab at kerb height that follows the road, not the
    ground: the ground is graded to lie beneath it (see ``_grade_terrain``),
    and a wall drops from its back edge to meet it.
    """
    edge = b.edge
    half = edge.spec.half_width
    stations = np.linspace(lo, hi, max(2, int(round((hi - lo) / SIDEWALK_STEP)) + 1))
    road = np.array([_kerb_foot(grid, b, float(s), side) for s in stations])
    near = edge.points_at(stations, side * half)
    back = edge.points_at(stations, side * (half + width))
    gutter = np.column_stack([near[:, 0], road, near[:, 1]])
    kerb = np.column_stack([near[:, 0], road + KERB_HEIGHT, near[:, 1]])
    far = np.column_stack([back[:, 0], road + KERB_HEIGHT + PAVING_FALL * width, back[:, 1]])
    foot = far - np.array([0.0, BACK_WALL, 0.0])
    parts = [_strip(gutter, kerb, KERB), _strip(kerb, far, PAVING), _strip(far, foot, KERB)]
    if ends:
        for i in (0, -1):
            parts.append(_quad(gutter[i], kerb[i], far[i], foot[i], KERB))
    return parts


def _corner(terrain, built: BuiltNetwork, b: BuiltEdge, grids: Dict[int, _EdgeGrid], arc: dict) -> List[np.ndarray]:
    """Paving round one corner of a junction, joining the two sidewalks that meet there.

    It starts from the very curve the road's corner is drawn to, so kerb and
    road edge are one line.
    """
    _, outer, foot, _ = corner_rings(terrain, built, b, grids, arc)
    top = foot + np.array([0.0, KERB_HEIGHT, 0.0])
    # Outwards from the road at each end of the curve.
    def away(k):
        v = foot[k, [0, 2]] - outer[k, [0, 2]]
        n = float(np.hypot(*v))
        return v / n if n > 1e-6 else None
    u0, u1 = away(0), away(-1)
    if u0 is None or u1 is None:
        return []
    rise = PAVING_FALL * SIDEWALK_WIDTH
    back0 = np.array([top[0, 0] + u0[0] * SIDEWALK_WIDTH, top[0, 1] + rise, top[0, 2] + u0[1] * SIDEWALK_WIDTH])
    back1 = np.array([top[-1, 0] + u1[0] * SIDEWALK_WIDTH, top[-1, 1] + rise, top[-1, 2] + u1[1] * SIDEWALK_WIDTH])
    # Where the backs of the two sidewalks cross.
    system = np.array([u0, u1])
    if abs(float(np.linalg.det(system))) > 0.2:
        xz = np.linalg.solve(system, [float(np.dot(u0, back0[[0, 2]])), float(np.dot(u1, back1[[0, 2]]))])
    else:
        xz = 0.5 * (back0[[0, 2]] + back1[[0, 2]])
    corner = np.array([xz[0], 0.5 * (back0[1] + back1[1]), xz[1]])
    fan = [[corner, top[k], top[k + 1]] for k in range(len(top) - 1)]
    fan += [[top[0], back0, corner], [top[-1], corner, back1]]
    paving = _tris(np.array(fan), PAVING)
    paving[paving[:, 4] < 0.0, 3:6] *= -1.0
    drop = np.array([0.0, BACK_WALL, 0.0])
    edge_line = np.array([back0, corner, back1])
    return [_strip(foot, top, KERB), paving, _strip(edge_line, edge_line - drop, KERB)]


SIGN_SIGHT = 18.0        # m before (or behind) a sign's face that no tree stands in
SIGN_BESIDE = 3.2        # m either side of it


def _hides_a_sign(spot, signs: Optional[np.ndarray]) -> bool:
    """Whether a tree at ``spot`` would stand over a sign or between it and the drivers it is for."""
    if signs is None or not len(signs):
        return False
    dx, dz = spot[0] - signs[:, 0], spot[2] - signs[:, 1]
    along = np.abs(dx * signs[:, 2] + dz * signs[:, 3])           # out from its face
    beside = np.abs(dx * signs[:, 3] - dz * signs[:, 2])
    return bool(((along < SIGN_SIGHT) & (beside < SIGN_BESIDE)).any())


def _furnish(terrain, grid: _EdgeGrid, b: BuiltEdge, side: float, lo: float, hi: float, rng, lit, glow,
             sites: Optional[list] = None, signs: Optional[np.ndarray] = None) -> None:
    """Lamps, trees, benches and bins along one stretch of sidewalk.

    ``sites`` collects where each stands, as ``(kind, x, y, z)``.  ``signs`` are the signs
    already standing (``x z`` and the way each faces): no tree is planted over one, or in
    front of it where its crown would hide it from the road.
    """
    sites = [] if sites is None else sites
    edge = b.edge
    half = edge.spec.half_width

    def stand(s: float, extra: float):
        x, z = edge.offset_point(s, side * (half + extra))
        if not _on_map(terrain, x, z, 3.0):
            return None
        return np.array([x, _kerb_foot(grid, b, s, side) + KERB_HEIGHT + PAVING_FALL * extra, z])

    at = lo + float(rng.uniform(4.0, 0.5 * LAMP_SPACING))
    while at < hi - 3.0:
        inward = -edge.left_at(at) * side
        base = stand(at, 0.7)
        if base is not None:
            verts, lamp = street_lamp(base, inward, rng)
            lit.append(verts)
            glow.append(lamp)
            sites.append(("lamp", *base))
            if rng.random() < 0.3:
                spot = stand(at + 1.6, 0.8)
                if spot is not None:
                    lit.append(litter_bin(spot))
                    sites.append(("bin", *spot))
        between = at + 0.5 * LAMP_SPACING + float(rng.uniform(-3.0, 3.0))
        if between < hi - 2.0:
            roll = rng.random()
            if roll < 0.7:
                spot = stand(between, float(rng.uniform(1.2, 1.7)))
                if spot is not None:
                    tree = street_tree(spot, rng)          # (drawn for either way: the rest of the street is the same)
                    if not _hides_a_sign(spot, signs):
                        lit.append(tree)
                        sites.append(("tree", *spot))
            if rng.random() < 0.25:
                spot = stand(between + float(rng.uniform(3.0, 6.0)), SIDEWALK_WIDTH - 1.6)
                if spot is not None and between + 6.0 < hi:
                    lit.append(bench(spot, inward))
                    sites.append(("bench", *spot))
        at += LAMP_SPACING + float(rng.uniform(-4.0, 4.0))


# ---------------------------------------------------------------------------
# Tunnels


def _tunnel_lights(b: BuiltEdge, rng, lit, glow) -> None:
    from .mesh import TUNNEL_CROWN

    for span in b.edge.spans:
        if span.kind != "tunnel" or rng.random() > TUNNEL_LIGHT_CHANCE:
            continue
        rows = (0.0,) if b.edge.spec.half_road < 5.0 else (-0.45 * b.edge.spec.half_road, 0.45 * b.edge.spec.half_road)
        spacing = TUNNEL_LIGHT_SPACING * float(rng.uniform(0.8, 1.25))
        for s in np.arange(span.start_s + 4.0, span.end_s - 3.0, spacing):
            direction = b.edge.direction_at(float(s))
            for offset in rows:
                x, z = b.edge.offset_point(float(s), offset)
                # Hung just under the arch, which is lower away from the middle.
                drop = 0.35 + (TUNNEL_CROWN - 2.4) * (1.0 - math.sqrt(max(1.0 - (offset / (b.edge.spec.half_width + 0.01)) ** 2, 0.0)))
                top = b.height_at(float(s)) + TUNNEL_CROWN - drop
                lit.append(_box((x, top - 0.14, z), direction, (1.5, 0.14, 0.34), METAL))
                glow.append(_glow_quad((x, top - 0.15, z), direction, 1.35, 0.26))


# ---------------------------------------------------------------------------


def sign_faces(signs) -> np.ndarray:
    """Where each roadside sign stands and the way its face lies: rows of ``x z nx nz``."""
    rows = []
    for sign in signs or ():
        if getattr(sign, "overhead", False):
            continue
        quad = np.asarray(sign.verts, dtype=float).reshape(-1, 5)[:, :3]
        normal = np.cross(quad[1] - quad[0], quad[2] - quad[0])
        flat = float(np.hypot(normal[0], normal[2]))
        if flat > 1e-9:
            rows.append((float(sign.position[0]), float(sign.position[2]), normal[0] / flat, normal[2] / flat))
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def build_streetscape(terrain, built: BuiltNetwork, seed: int = 0,
                      sites: Optional[list] = None, signs=None) -> Tuple[np.ndarray, np.ndarray]:
    """Sidewalks, street furniture and tunnel lights of a network.

    The same ``seed`` always gives the same streets.  ``sites``, if given,
    collects where each lamp, tree, bench and bin stands as ``(kind, x, y, z)``.
    ``signs`` are the signs standing along the roads (``furniture.signs``): the street's
    trees keep out of their way.
    """
    faces = sign_faces(signs)
    network = built.network
    rng = np.random.default_rng(int(seed) + 7717)
    lit: List[np.ndarray] = []
    glow: List[np.ndarray] = []
    for b in built.edges.values():
        _tunnel_lights(b, rng, lit, glow)
    if network.template == "town":
        grids = {b.edge.id: _EdgeGrid(b) for b in built.edges.values()}
        for b in built.edges.values():
            grid = grids[b.edge.id]
            for side in (-1.0, 1.0):
                for lo, hi in open_stretches(built, b, side):
                    lit += _sidewalk(grid, b, side, lo, hi)
                    _furnish(terrain, grid, b, side, lo, hi, rng, lit, glow, sites, faces)
            for arc in _corner_arcs(built, b):
                lit += _corner(terrain, built, b, grids, arc)
    else:
        # A plain sidewalk beside those country roads that have one.
        for b in built.edges.values():
            stretches = sidewalk_stretches(built, b)
            if stretches:
                grid = _EdgeGrid(b)
                for side, lo, hi, width in stretches:
                    lit += _sidewalk(grid, b, side, lo, hi, width, ends=True)
    lit_all = np.vstack(lit).astype("f4") if lit else np.zeros((0, 10), dtype="f4")
    if len(lit_all):
        good = np.isfinite(lit_all).all(axis=1).reshape(-1, 3).all(axis=1)
        lit_all = lit_all[np.repeat(good, 3)]
    glow_all = np.vstack(glow).astype("f4") if glow else np.zeros((0, 7), dtype="f4")
    return lit_all, glow_all


__all__ = ["build_streetscape", "open_stretches", "sidewalk_stretches", "street_lamp", "street_tree", "bench", "litter_bin"]
