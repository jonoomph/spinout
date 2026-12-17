"""Meshes for a built road network.

Everything that is drawn for the roads comes from here: pavement, shoulders
and verges, painted lines, junction corners and their paint (stop lines,
crosswalks), and the structures that carry a road over or through the land
(bridge parapets, piers, tunnel linings and portals).

The pavement is built with array operations over whole roads at a time, so a
network of several kilometres takes a fraction of a second.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from . import paint
from . import plan as cfg
from .assemble import RAMP_NOSE, DECK_DEPTH, BuiltEdge, BuiltNetwork
from .build import _relief_cell_vertices, _relief_cells
from .conventions import Convention, US
from .junctions import (
    CROSSWALK_GAP,
    CROSSWALK_WIDTH,
    STOP_LINE_WIDTH,
    approaches,
    has_crosswalk,
    mouth_half,
)
from .route import travel_lanes

CONCRETE = (0.62, 0.61, 0.58, 1.0)
CONCRETE_DARK = (0.42, 0.42, 0.41, 1.0)
PARAPET_HEIGHT = 0.9
PARAPET_WIDTH = 0.3
PIER_SPACING = 22.0
TUNNEL_WALL = 2.4     # m of straight wall before the arch
TUNNEL_CROWN = 5.8    # m from the road to the top of the arch
PORTAL_MARGIN = 5.0   # m of portal wall beside the opening
PORTAL_TOP = 2.5      # m of portal wall above the arch
PAINT_LIFT = cfg.LINE_EPS + 0.004
VERGE_MEETS = 0.05    # m above the ground at which a verge counts as having reached it
VERGE_MAX = 5.0       # m of verge at most beyond the shoulder
CORNER_VERGE = 1.2    # m of verge carried round a junction corner


def _quads(a, b, c, d, color) -> np.ndarray:
    """Coloured triangles for quads with corners ``a b c d`` (each ``(k, 3)``)."""
    a, b, c, d = (np.asarray(v, dtype=float).reshape(-1, 3) for v in (a, b, c, d))
    if not len(a):
        return np.zeros((0, 7))
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    col = np.tile(np.asarray(color, dtype=float)[:4], (len(pos), 1))
    return np.hstack([pos, col])


def _lit(a, b, c, d, color) -> np.ndarray:
    """Quads with flat normals: ``x y z nx ny nz r g b a``."""
    a, b, c, d = (np.asarray(v, dtype=float).reshape(-1, 3) for v in (a, b, c, d))
    if not len(a):
        return np.zeros((0, 10))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    # Level faces look up, so decks and ledges catch the sun.
    flip = normal[:, 1] < 0.0
    normal[flip] *= -1.0
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    nrm = np.repeat(normal, 6, axis=0)
    col = np.tile(np.asarray(color, dtype=float)[:4], (len(pos), 1))
    return np.hstack([pos, nrm, col])


class _EdgeGrid:
    """A road's cross-sections as arrays."""

    def __init__(self, b: BuiltEdge):
        profile = b.surface.profile
        info = profile["sample_info"]
        self.b = b
        self.offsets = np.asarray(profile["offsets"], dtype=float)
        self.s = np.array([float(i["s"]) for i in info])
        self.centers = np.array([i["center"] for i in info], dtype=float)
        self.normals = np.array([i["nrm2"] for i in info], dtype=float)
        self.dirs = np.array([i["dir2"] for i in info], dtype=float)
        self.heights = np.array([i["heights"] for i in info], dtype=float)
        self.span = np.array([{"bridge": 1, "tunnel": 2}.get(i.get("span"), 0) for i in info])
        n, m = self.heights.shape
        # Beyond the edge of the map there is no ground to measure: carry the
        # road's own height outwards there.
        bad = ~np.isfinite(self.heights)
        if bad.any():
            centre = np.array([float(i["center_surface"]) for i in info])
            centre = np.where(np.isfinite(centre), centre, np.nanmedian(centre[np.isfinite(centre)]))
            self.heights = np.where(bad, centre[:, None], self.heights)
        # Near a junction the road takes the shape of the one it joins.
        for (lo, hi, fade, plane), weight in zip(b.surface._conform, b.surface.conform_weight(self.s)):
            rows = np.where(weight > 0.0)[0]
            if not rows.size:
                continue
            x = self.centers[rows, 0, None] + self.normals[rows, 0, None] * self.offsets[None, :]
            z = self.centers[rows, 1, None] + self.normals[rows, 1, None] * self.offsets[None, :]
            target = plane(np.column_stack([x.ravel(), z.ravel()])).reshape(len(rows), m)
            self.heights[rows] += weight[rows, None] * (target - self.heights[rows])
        self.pos = np.empty((n, m, 3))
        self.pos[..., 0] = self.centers[:, 0, None] + self.normals[:, 0, None] * self.offsets[None, :]
        self.pos[..., 1] = self.heights
        self.pos[..., 2] = self.centers[:, 1, None] + self.normals[:, 1, None] * self.offsets[None, :]

    def height(self, offset: float) -> np.ndarray:
        """Surface height of every cross-section at one offset."""
        k = int(np.clip(np.searchsorted(self.offsets, offset, side="right") - 1, 0, len(self.offsets) - 2))
        span = self.offsets[k + 1] - self.offsets[k]
        f = 0.0 if span < 1e-9 else float(np.clip((offset - self.offsets[k]) / span, 0.0, 1.0))
        return self.heights[:, k] * (1.0 - f) + self.heights[:, k + 1] * f

    def section(self, s: float, offsets: Sequence[float]) -> np.ndarray:
        """World points ``(k, 3)`` of the cross-section at station ``s`` for some offsets."""
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2))
        span = self.s[i + 1] - self.s[i]
        f = 0.0 if span < 1e-9 else float(np.clip((s - self.s[i]) / span, 0.0, 1.0))
        centre = self.centers[i] * (1.0 - f) + self.centers[i + 1] * f
        normal = self.normals[i] * (1.0 - f) + self.normals[i + 1] * f
        normal = normal / max(float(np.hypot(*normal)), 1e-9)
        out = np.empty((len(offsets), 3))
        for k, offset in enumerate(offsets):
            y = self.height(float(offset))
            out[k] = (centre[0] + normal[0] * offset, y[i] * (1.0 - f) + y[i + 1] * f, centre[1] + normal[1] * offset)
        return out

    def line(self, offset: float, lift: float = 0.0) -> np.ndarray:
        """World points along the road at one offset: ``(n, 3)``."""
        out = np.empty((len(self.s), 3))
        out[:, 0] = self.centers[:, 0] + self.normals[:, 0] * offset
        out[:, 1] = self.height(offset) + lift
        out[:, 2] = self.centers[:, 1] + self.normals[:, 1] * offset
        return out


def _gore_limits(built: BuiltNetwork, b: BuiltEdge, grid: _EdgeGrid) -> Dict[float, np.ndarray]:
    """How far out the shoulder and verge of ``b`` may reach beside a ramp, by side.

    For each cross-section, the largest offset allowed on that side (infinite
    where no ramp is near): half-way across the gap between the lane edges of
    ``b`` and of the ramp, or of the road its ramp belongs to.
    """
    network = built.network
    pairs = []  # (ramp, through road)
    for junction in network.junctions.values():
        if junction.kind != "ramp":
            continue
        for leg in junction.legs:
            if b.edge.id in (junction.major, leg.edge):
                pairs.append((built.edges[leg.edge], built.edges[junction.major]))
    out: Dict[float, np.ndarray] = {}
    for ramp, major in pairs:
        r_edge, m_edge = ramp.edge, major.edge
        r_half, m_half = r_edge.spec.half_road, m_edge.spec.half_road
        stations = np.linspace(0.0, r_edge.length, max(2, int(r_edge.length / 2.0)))
        mid = 0.5 * r_edge.length
        # The ramp's edge that faces the through road.
        r_side = min((1.0, -1.0), key=lambda sd: abs(m_edge.locate(r_edge.offset_point(mid, sd * r_half))[1]))
        located = np.array([m_edge.locate(p) for p in r_edge.points_at(stations, r_side * r_half)])
        gap = np.abs(located[:, 1]) - m_half
        m_reach = float(np.abs(grids_reach(major)))
        near = gap < m_reach + float(np.abs(grids_reach(ramp))) + 2.0
        if near.sum() < 2:
            continue
        half_gap = 0.5 * np.maximum(gap, 0.0)
        if b is ramp:
            side, limit = r_side, np.full(len(grid.s), np.inf)
            rows = (grid.s >= stations[near].min()) & (grid.s <= stations[near].max())
            limit[rows] = r_half + np.interp(grid.s[rows], stations, half_gap)
        else:
            side = 1.0 if float(np.median(located[near, 1])) > 0.0 else -1.0
            order = np.argsort(located[near, 0])
            s_m, g_m = located[near, 0][order], half_gap[near][order]
            limit = np.full(len(grid.s), np.inf)
            rows = (grid.s >= s_m[0]) & (grid.s <= s_m[-1])
            limit[rows] = m_half + np.interp(grid.s[rows], s_m, g_m)
        out[side] = np.minimum(out[side], limit) if side in out else limit
    return out


def grids_reach(b: BuiltEdge) -> float:
    """Half the full width of a road's mesh, verge included."""
    return float(np.abs(np.asarray(b.surface.profile["offsets"], dtype=float)).max()) - b.edge.spec.half_road


def _corner_arcs(built: BuiltNetwork, b: BuiltEdge) -> List[dict]:
    """The rounded corners at the ends of ``b`` where it meets a through road.

    Each corner is a quarter circle from ``b``'s lane edge, ``radius`` back
    from its end, round to the through road's lane edge.
    """
    arcs = []
    edge = b.edge
    half = edge.spec.half_road
    for jid, at, direction in ((edge.start_junction, 0.0, -1.0), (edge.end_junction, edge.length, 1.0)):
        if jid is None:
            continue
        junction = built.network.junctions[jid]
        if junction.kind != "cross" or junction.corner_radius <= 0.0:
            continue
        radius = float(junction.corner_radius)
        major = built.edges[junction.major]
        s_back = float(np.clip(at - direction * radius, 0.0, edge.length))
        for side in (1.0, -1.0):
            end = edge.offset_point(at, side * (half + radius))
            s_major, off_major = major.edge.locate(end)
            arcs.append({
                "at": at, "direction": direction, "radius": radius, "side": side, "s_back": s_back,
                "major": major, "s_major": float(s_major), "major_side": 1.0 if off_major > 0.0 else -1.0,
            })
    return arcs


def _edge_cuts(built: BuiltNetwork, b: BuiltEdge) -> Dict[float, List[Tuple[float, float]]]:
    """Stretches ``(from, to)`` of ``b`` whose shoulder and verge give way to junction corners, by side."""
    cuts: Dict[float, List[Tuple[float, float]]] = {1.0: [], -1.0: []}
    # Its own ends, from where each corner starts to curve.
    for arc in _corner_arcs(built, b):
        lo, hi = sorted((arc["s_back"], arc["at"]))
        lo, hi = (lo, hi + 5.0) if arc["direction"] > 0 else (lo - 5.0, hi)
        cuts[arc["side"]].append((lo, hi))
    # Side roads joining it: between the two corners of each mouth.
    for junction in built.network.junctions_on(b.edge.id):
        if junction.kind != "cross":
            continue
        for leg in junction.legs:
            mine = [a for a in _corner_arcs(built, built.edges[leg.edge]) if a["major"] is b]
            end_at = 0.0 if leg.end == "start" else built.edges[leg.edge].edge.length
            mine = [a for a in mine if abs(a["at"] - end_at) < 1e-6]
            if len(mine) == 2:
                lo, hi = sorted(a["s_major"] for a in mine)
                cuts[mine[0]["major_side"]].append((lo, hi))
    # A ramp's pointed end takes the place of the shoulder and verge beside it.
    for zone in _nose_zones(built, b):
        lo, hi = sorted((zone["s"], zone["s"] + zone["away"] * zone["length"]))
        cuts[zone["side"]].append((lo, hi))
    return cuts


def _on_deck(b: BuiltEdge, points: np.ndarray) -> np.ndarray:
    """Which ``x y z`` points lie on the pavement of ``b`` (paved corners included)."""
    from scipy.spatial import cKDTree

    tree = getattr(b, "_tree", None)
    if tree is None:
        tree = b._tree = cKDTree(b.centers)
    spec = b.edge.spec
    flares = b.surface._flares
    reach = spec.half_width + max((f[2] for f in flares), default=0.0) + 1.5
    dist, idx = tree.query(points[:, [0, 2]], distance_upper_bound=reach)
    out = np.zeros(len(points), dtype=bool)
    near = np.where(np.isfinite(dist))[0]
    if not len(near):
        return out
    k = idx[near]
    rel = points[near][:, [0, 2]] - b.centers[k]
    d = b.dirs[k]
    along = b.s[k] + rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]
    offset = np.abs(rel[:, 1] * d[:, 0] - rel[:, 0] * d[:, 1])
    limit = np.full(len(near), spec.half_width)
    for at, direction, radius in flares:
        back = (at - along) * direction
        inside = (back >= 0.0) & (back <= radius)
        extra = radius - np.sqrt(np.maximum(radius * radius - (radius - back) ** 2, 0.0))
        limit = np.where(inside, np.maximum(limit, spec.half_road + extra), limit)
    total = float(b.s[-1])
    ok = (offset <= limit) & (along >= -0.3) & (along <= total + 0.3)
    ok &= np.abs(b.surface_y[k] - points[near][:, 1]) < 2.0
    out[near[ok]] = True
    return out


def _ground_at(terrain, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Ground height at many points at once (bilinear over the height grid)."""
    heights = terrain.heights
    u = np.clip(np.asarray(x, dtype=float) / terrain.cell_size_x, 0.0, heights.shape[0] - 1.001)
    v = np.clip(np.asarray(z, dtype=float) / terrain.cell_size_z, 0.0, heights.shape[1] - 1.001)
    i, k = u.astype(int), v.astype(int)
    fu, fv = u - i, v - k
    return (
        (heights[i, k] * (1 - fu) + heights[i + 1, k] * fu) * (1 - fv)
        + (heights[i, k + 1] * (1 - fu) + heights[i + 1, k + 1] * fu) * fv
    )


def _trim_verge(terrain, b: BuiltEdge, grid: _EdgeGrid, pos: np.ndarray, keep: np.ndarray) -> None:
    """End each verge where it comes down to the ground.

    A road's cross-section is measured far out to either side, and beyond the
    foot of its embankment it only repeats the ground.  Drawn, that strip
    would lie in the ground's own surface and show through it in patches, so
    it is left out; the last cell kept is tucked just under the ground.
    """
    half_width = b.edge.spec.half_width
    ground = _ground_at(terrain, pos[..., 0], pos[..., 2])
    above = pos[..., 1] - ground
    n = len(grid.s)
    rows = np.arange(n)
    for side in (1.0, -1.0):
        cols = np.where(grid.offsets * side > half_width + 1e-6)[0]
        if len(cols) < 2:
            continue
        cols = cols[np.argsort(np.abs(grid.offsets[cols]))]           # outwards
        meets = above[:, cols] <= VERGE_MEETS
        # Far enough at the latest: ground lowered later (round a junction)
        # never meets it.
        meets[:, np.abs(grid.offsets[cols]) - half_width >= VERGE_MAX] = True
        meets[:, -1] = True
        last = meets.argmax(axis=1)                                   # per row, index into cols
        edge_col = cols[last]
        pos[rows, edge_col, 1] = np.minimum(pos[rows, edge_col, 1], ground[rows, edge_col] - 0.02)
        reach = np.maximum(last[:-1], last[1:])
        for k in range(len(cols) - 1):
            cell = min(cols[k], cols[k + 1])
            keep[:, cell] &= k < reach
        # The cell between the shoulder and the first verge column stays.


def _pavement(terrain, built: BuiltNetwork, b: BuiltEdge, grid: _EdgeGrid, road_col, skirt_col, part_index: int,
              shoulder_col=None, relief_col=None):
    """Deck, shoulder and verge triangles of one road, plus its pothole cells.

    ``relief_col``, if given, is the colour of a pothole or bump in the lanes at an offset.
    """
    if shoulder_col is None:
        shoulder_col = _shoulder_colour(road_col, skirt_col)
    spec = b.edge.spec
    half = spec.half_road
    deck_limit = spec.half_width + 1e-6
    reach = np.abs(grid.offsets)
    a, c = reach[:-1], reach[1:]
    lane = (a <= half + 1e-6) & (c <= half + 1e-6)
    shoulder = ((a <= deck_limit) | (c <= deck_limit)) & ~lane
    verge = ~lane & ~shoulder
    n, m = grid.heights.shape
    keep = np.ones((n - 1, m - 1), dtype=bool)

    # Bridges have air beside them and tunnels have walls.
    in_span = (grid.span[:-1] > 0) & (grid.span[1:] > 0)
    keep[np.ix_(in_span, verge)] = False

    pos = grid.pos.copy()
    _trim_verge(terrain, b, grid, pos, keep)
    if built.network.template == "town":
        keep[:, verge] = False  # sidewalks stand there instead

    # Shoulder and verge stop exactly where a junction's corners take over:
    # a cross-section there is cut part-way along rather than dropped whole.
    trimmed = {"deck": [], "skirt": []}
    col_mid = 0.5 * (grid.offsets[:-1] + grid.offsets[1:])
    for side, intervals in _edge_cuts(built, b).items():
        cols = np.where(~lane & (col_mid * side > 0.0))[0]
        for lo, hi in intervals:
            for i in np.where((grid.s[1:] > lo) & (grid.s[:-1] < hi))[0]:
                s0, s1 = grid.s[i], grid.s[i + 1]
                was = cols[keep[i, cols]]
                keep[i, cols] = False
                pieces = []
                if s0 < lo - 1e-6:
                    pieces.append((0.0, (lo - s0) / (s1 - s0)))
                if s1 > hi + 1e-6:
                    pieces.append(((hi - s0) / (s1 - s0), 1.0))
                for f0, f1 in pieces:
                    near = pos[i, :] + (pos[i + 1, :] - pos[i, :]) * f0
                    far = pos[i, :] + (pos[i + 1, :] - pos[i, :]) * f1
                    if f1 - f0 < 0.02:
                        continue
                    for j in was:
                        kind, colour = ("deck", shoulder_col) if shoulder[j] else ("skirt", skirt_col)
                        trimmed[kind].append(_quads(near[j], near[j + 1], far[j], far[j + 1], colour))

    # Between a ramp and the road it leaves or joins, each one's shoulder and
    # verge reach only to the middle of the gap: where the two lanes touch
    # there is none, and it opens out smoothly as they part.
    limits = _gore_limits(built, b, grid)
    if limits:
        for side, limit in limits.items():
            cols = np.where((grid.offsets * side > half + 1e-6))[0]
            order = np.argsort(np.abs(grid.offsets))
            reach_sorted = np.abs(grid.offsets)[order]
            for i in np.where(np.isfinite(limit) & (limit < reach_sorted[-1]))[0]:
                clamped = np.minimum(np.abs(grid.offsets[cols]), max(limit[i], half))
                # Positions at the clamped offsets, read off this cross-section.
                section = grid.pos[i][order]
                keep_side = (grid.offsets[order] * side >= -1e-6)
                for axis in range(3):
                    pos[i, cols, axis] = np.interp(clamped, reach_sorted[keep_side], section[keep_side, axis])

    relief_parts: List[np.ndarray] = []
    if b.features:
        cells = _relief_cells(b.surface, b.features, grid.s, grid.offsets)
        for (i, j), spacing in cells.items():
            if not keep[i, j]:
                continue
            keep[i, j] = False
            if not lane[j]:
                colour = shoulder_col if shoulder[j] else skirt_col
            elif relief_col is None:
                colour = road_col
            else:
                colour = relief_col(0.5 * (grid.offsets[j] + grid.offsets[j + 1]))
            relief_parts.append(
                _relief_cell_vertices(
                    b.surface,
                    (grid.pos[i, j].tolist(), grid.pos[i, j + 1].tolist(),
                     grid.pos[i + 1, j].tolist(), grid.pos[i + 1, j + 1].tolist()),
                    (grid.s[i], grid.s[i + 1]),
                    (grid.offsets[j], grid.offsets[j + 1]),
                    grid.dirs[i],
                    grid.dirs[i + 1],
                    spacing,
                    colour,
                )
            )

    def cells_of(columns, colour):
        mask = keep & columns[None, :]
        i, j = np.where(mask)
        # Cells squeezed to nothing in a gore are left out.
        wide = np.linalg.norm(pos[i, j] - pos[i, j + 1], axis=1) + np.linalg.norm(pos[i + 1, j] - pos[i + 1, j + 1], axis=1) > 1e-4
        i, j = i[wide], j[wide]
        return _quads(pos[i, j], pos[i, j + 1], pos[i + 1, j], pos[i + 1, j + 1], colour)

    deck = np.vstack([cells_of(lane, road_col), cells_of(shoulder, shoulder_col)] + trimmed["deck"])
    skirt = np.vstack([cells_of(verge, skirt_col)] + trimmed["skirt"])
    relief = np.concatenate(relief_parts) if relief_parts else np.zeros((0, 10))
    return deck, skirt, relief


def _shoulder_colour(road_col, skirt_col):
    road = np.asarray(road_col, dtype=float)
    skirt = np.asarray(skirt_col, dtype=float)
    out = 0.5 * (road[:3] + skirt[:3])
    return [float(out[0]), float(out[1]), float(out[2]), 1.0]


def edge_lines(spec) -> List[Tuple[float, Sequence[float], bool, str]]:
    """Painted lines of a road: ``(offset, colour, dashed, which gaps apply)``."""
    half, lanes, width = spec.half_road, spec.lanes, spec.lane_width
    lines = []
    left_colour = cfg.YELLOW_COL if spec.one_way else cfg.WHITE_COL
    lines.append((-half, cfg.WHITE_COL, False, "right"))
    for k in range(1, lanes):
        off = -half + k * width
        yellow = False
        if not spec.one_way:
            if lanes % 2 == 0:
                yellow = abs(off) < 1e-3
            else:
                mid = -half + (lanes // 2) * width
                yellow = abs(off - mid) < 1e-3 or abs(off - mid - width) < 1e-3
        lines.append((off, cfg.YELLOW_COL if yellow else cfg.WHITE_COL, not yellow, "centre"))
    lines.append((half, left_colour, False, "left"))
    return lines


def _patch(b: BuiltEdge, s0: float, s1: float, o0: float, o1: float, colour, lift: float = PAINT_LIFT) -> np.ndarray:
    """A painted rectangle on a road between two stations and two offsets."""
    pts = []
    for s, o in ((s0, o0), (s0, o1), (s1, o0), (s1, o1)):
        s = min(max(s, 0.0), b.edge.length)
        xz = b.edge.offset_point(s, o)
        pts.append([xz[0], b.surface_height(s, o) + lift, xz[1]])
    return _quads([pts[0]], [pts[1]], [pts[2]], [pts[3]], colour)


def _band(b: BuiltEdge, s0: float, s1: float, o0: float, o1: float, colour) -> List[np.ndarray]:
    """A painted band across the road, split at the crown so it follows the surface."""
    lo, hi = min(o0, o1), max(o0, o1)
    cuts = [lo] + ([0.0] if lo < 0.0 < hi else []) + [hi]
    return [_patch(b, s0, s1, a, c, colour) for a, c in zip(cuts[:-1], cuts[1:])]


def junction_paint(built: BuiltNetwork, convention: Convention = US, worn: bool = False) -> np.ndarray:
    """Stop lines and crosswalks of every junction; with ``worn``, each junction's paint as old as it is."""
    from .roadworks import network_seed

    network = built.network
    parts: List[np.ndarray] = []
    seed = network_seed(network) if worn else 0
    for junction in network.junctions.values():
        if junction.kind != "cross":
            continue
        condition = paint.junction_condition(junction.id, seed) if worn else 1.0
        white = [*paint.paint_colour(False, np.array([condition]))[0], condition]
        for approach in approaches(network, junction):
            b = built.edges[approach.edge]
            spec = b.edge.spec
            d = approach.direction
            if approach.control is not None:
                lanes = travel_lanes(spec, d, convention)
                lo = (min(lanes) - 0.5 * spec.lane_width) * d
                hi = (max(lanes) + 0.5 * spec.lane_width) * d
                parts += _band(b, approach.line_s, approach.line_s + d * STOP_LINE_WIDTH, lo, hi, white)
            if has_crosswalk(junction):
                near = approach.corner_s - d * CROSSWALK_GAP
                far = near - d * CROSSWALK_WIDTH
                half = spec.half_road
                count = max(2, int(round(2.0 * half / 1.2)))
                pitch = 2.0 * half / count
                for k in range(count):
                    centre = -half + (k + 0.5) * pitch
                    parts.append(_patch(b, far, near, centre - 0.3, centre + 0.3, white))
    return np.vstack(parts) if parts else np.zeros((0, 7))


def corner_rings(terrain, built: BuiltNetwork, b: BuiltEdge, grids: Dict[int, _EdgeGrid], arc: dict):
    """The lines one junction corner is drawn between, each ``(k, 3)`` from the side road round to the through road:
    the side road's lane edge, the curve of the pavement, the outside of the shoulder, the outside of the verge."""
    edge = b.edge
    spec = edge.spec
    half = spec.half_road
    grid = grids[edge.id]
    at, direction, radius, side = arc["at"], arc["direction"], arc["radius"], arc["side"]
    major = arc["major"]
    major_grid, major_spec, major_side = grids[major.edge.id], major.edge.spec, arc["major_side"]
    count = max(8, int(radius * 0.5 * math.pi / 0.6))
    angle = np.linspace(0.0, 0.5 * math.pi, count)
    t = angle / (0.5 * math.pi)
    back, extra = radius * (1.0 - np.sin(angle)), radius * (1.0 - np.cos(angle))
    stations = np.clip(at - direction * back, 0.0, edge.length)
    inner = edge.points_at(stations, side * half)
    outer = edge.points_at(stations, side * (half + extra))
    centre = np.asarray(edge.offset_point(arc["s_back"], side * (half + radius)), dtype=float)
    toward = centre[None, :] - outer
    toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-9)

    y = np.array([b.surface_height(s, side * half) for s in stations]) + cfg.ROAD_EPS
    # The fillet lies in the surface the wheels feel: near the mouth
    # that is the through road's plane, which may slope across it.
    y_out = y.copy()
    for k, e in enumerate(extra):
        tip = edge.points_at(stations[k:k + 1], side * (half + max(e - 0.05, 0.0)))[0]
        hit = b.surface.sample(float(tip[0]), float(tip[1]), False)
        if hit is not None:
            y_out[k] = hit[0] + cfg.ROAD_EPS

    # The cross-sections the bands start from and end at.
    mine = grid.section(arc["s_back"], [side * half, side * spec.half_width, side * float(np.abs(grid.offsets).max())])
    theirs = major_grid.section(
        arc["s_major"],
        [major_side * major_spec.half_road, major_side * major_spec.half_width,
         major_side * float(np.abs(major_grid.offsets).max())],
    )
    widths = []
    for sec in (mine, theirs):
        widths.append((float(np.hypot(*(sec[1] - sec[0])[[0, 2]])), float(np.hypot(*(sec[2] - sec[1])[[0, 2]]))))
    shoulder_w = widths[0][0] + (widths[1][0] - widths[0][0]) * t
    verge_w = widths[0][1] + (widths[1][1] - widths[0][1]) * t
    # Never past the middle of the curve: the verge gives way first.
    shoulder_w = np.minimum(shoulder_w, radius - 1.2)
    verge_w = np.clip(verge_w, 0.0, np.minimum(CORNER_VERGE, radius - 1.0 - shoulder_w))
    kerb = outer + toward * shoulder_w[:, None]
    far = outer + toward * (shoulder_w + verge_w)[:, None]
    # Heights run from one cross-section's to the other's.
    lerp = lambda a0, a1: a0 + (a1 - a0) * t
    y_kerb = y_out + lerp(mine[1, 1] - y_out[0], theirs[1, 1] - y_out[-1])
    # ...but stay clear of the ground where it stands higher than that.
    under = np.array([_ground(terrain, float(p[0]), float(p[1])) for p in kerb]) + 0.03
    y_kerb = np.minimum(y_out, np.maximum(y_kerb, under))
    ground = np.array([_ground(terrain, float(p[0]), float(p[1])) for p in far]) + 0.02
    y_far = np.minimum(ground, y_kerb)
    ends = np.minimum(1.0, np.minimum(t, 1.0 - t) * 6.0)[:, None]  # ease onto each road's own verge
    y_far = y_far * ends[:, 0] + lerp(mine[2, 1], theirs[2, 1]) * (1.0 - ends[:, 0])
    y_far = np.minimum(y_far, y_kerb)
    return (
        np.column_stack([inner[:, 0], y, inner[:, 1]]),
        np.column_stack([outer[:, 0], y_out, outer[:, 1]]),
        np.column_stack([kerb[:, 0], y_kerb, kerb[:, 1]]),
        np.column_stack([far[:, 0], y_far, far[:, 1]]),
    )


def _corners(terrain, built: BuiltNetwork, b: BuiltEdge, grids: Dict[int, _EdgeGrid], road_col, skirt_col, shoulder_col=None):
    """Paved corners where a side road meets a through road.

    Round each corner run three bands: the pavement itself, then the shoulder
    and the verge, which begin as the side road's own and end as the through
    road's, so the edge of the road is one unbroken sweep.  Returns ``(deck,
    skirt)``; the shoulder is part of the deck, as it is along a road.
    """
    deck, skirt = [], []
    edge = b.edge
    half = edge.spec.half_road
    if shoulder_col is None:
        shoulder_col = _shoulder_colour(road_col, skirt_col)
    for arc in _corner_arcs(built, b):
        i3, o3, k3, f3 = corner_rings(terrain, built, b, grids, arc)
        deck.append(_quads(i3[:-1], o3[:-1], i3[1:], o3[1:], road_col))
        deck.append(_quads(o3[:-1], k3[:-1], o3[1:], k3[1:], shoulder_col))
        skirt.append(_quads(k3[:-1], f3[:-1], k3[1:], f3[1:], skirt_col))
    # A side road ends square, the through road's lane edge may curve or lie
    # at a slant: pave whatever sliver is left between them, corners included.
    seen = set()
    for arc in _corner_arcs(built, b):
        if arc["at"] in seen:
            continue
        seen.add(arc["at"])
        major, reach = arc["major"], half + arc["radius"]
        across = np.linspace(-reach, reach, max(6, int(reach)))
        sill = edge.points_at(np.full(len(across), arc["at"]), across)
        back = edge.points_at(np.full(len(across), arc["at"] - arc["direction"] * 0.3), across)
        along = np.array([major.edge.locate(p)[0] for p in sill])
        lane_edge = major.edge.points_at(along, arc["major_side"] * (major.edge.spec.half_road - 0.3))
        lift = cfg.ROAD_EPS + 0.002
        s3 = np.column_stack([back[:, 0], major.plane_heights(back) + lift, back[:, 1]])
        e3 = np.column_stack([lane_edge[:, 0], major.plane_heights(lane_edge) + lift, lane_edge[:, 1]])
        deck.append(_quads(s3[:-1], e3[:-1], s3[1:], e3[1:], road_col))
    stack = lambda parts: np.vstack(parts) if parts else np.zeros((0, 7))
    return stack(deck), stack(skirt)


def _nose_zones(built: BuiltNetwork, major: BuiltEdge) -> List[dict]:
    """Where ramps' pavement runs on, narrowing, beside ``major`` past their tips."""
    zones = []
    for junction in built.network.junctions_on(major.edge.id):
        if junction.kind != "ramp":
            continue
        for leg in junction.legs:
            edge = built.edges[leg.edge].edge
            at, inward = (0.0, 1.0) if leg.end == "start" else (edge.length, -1.0)
            half = edge.spec.half_width
            corners = [major.edge.locate(edge.offset_point(at, o)) for o in (-half, half)]
            s_tip = 0.5 * (corners[0][0] + corners[1][0])
            outer = max((c[1] for c in corners), key=abs)
            side = 1.0 if outer > 0 else -1.0
            s_body = major.edge.locate(edge.point_at(at + inward * min(8.0, edge.length)))[0]
            away = -1.0 if s_body > s_tip else 1.0
            length = min(RAMP_NOSE, s_tip if away < 0 else major.edge.length - s_tip)
            if length < 4.0 or abs(outer) <= major.edge.spec.half_width:
                continue
            zones.append({
                "s": s_tip, "away": away, "length": length, "outer": outer, "side": side,
                "shoulder": edge.spec.half_width - edge.spec.half_road,
            })
    return zones


def _ramp_noses(terrain, built: BuiltNetwork, major: BuiltEdge, grids: Dict[int, _EdgeGrid], road_col, skirt_col,
                shoulder_col=None, look=None):
    """The pointed ends of the ramps that join or leave ``major``.

    A ramp itself ends square; this carries its lane on along the through
    road, narrowing to nothing as a real taper does, with the shoulder, verge
    and edge line following it round.  The through road's own shoulder and
    verge are left out there (see ``_edge_cuts``).  Returns ``(deck, skirt,
    lines)``.
    """
    deck, skirt, lines = [], [], []
    spec = major.edge.spec
    grid = grids[major.edge.id]
    if shoulder_col is None:
        shoulder_col = _shoulder_colour(road_col, skirt_col)
    # The edge line is painted (and worn) as the through road's own are.
    edge_line = look is None or look.layout in ("full", "edges")
    condition = 1.0 if look is None else look.condition
    line_col = [*paint.paint_colour(False, np.array([condition]))[0], condition]
    for zone in _nose_zones(built, major):
        side = zone["side"]
        count = max(6, int(zone["length"] / 2.0))
        f = np.linspace(0.0, 1.0, count)          # 0 at the ramp, 1 at the point
        stations = zone["s"] + zone["away"] * zone["length"] * f
        # Lane edge, shoulder edge and verge edge: the ramp's at one end, the
        # through road's at the other.
        ramp_lane = abs(zone["outer"]) - zone["shoulder"]
        # (At the point the verge is the through road's own again: no wider than that ever
        # is, not out to the edge of everything the road was measured over.)
        widest = min(float(np.abs(grid.offsets).max()), spec.half_width + VERGE_MAX)
        tip = grid.section(float(stations[-1]), [side * spec.half_road, side * spec.half_width, side * widest])
        lane_o = ramp_lane + (spec.half_road - ramp_lane) * f
        kerb_o = abs(zone["outer"]) + (spec.half_width - abs(zone["outer"])) * f
        far_o = kerb_o + CORNER_VERGE + (widest - spec.half_width - CORNER_VERGE) * f ** 4

        def ring(offsets):
            return np.array([major.edge.offset_point(s, side * o) for s, o in zip(stations, offsets)])

        inner = major.edge.points_at(stations, side * (spec.half_road - 0.05))
        lane, kerb, far = ring(lane_o), ring(kerb_o), ring(far_o)
        y_in = major.plane_heights(inner) + cfg.ROAD_EPS
        y_lane = major.plane_heights(lane) + cfg.ROAD_EPS
        drop = zone["shoulder"] * 0.04 + (y_lane[-1] - tip[1, 1] - zone["shoulder"] * 0.04) * f
        y_kerb = y_lane - np.maximum(drop, 0.0)
        ground = np.array([_ground(terrain, float(p[0]), float(p[1])) for p in far]) + 0.02
        y_far = np.minimum(ground, y_kerb)
        y_far = y_far + (min(tip[2, 1], y_kerb[-1]) - y_far) * f ** 4
        i3 = np.column_stack([inner[:, 0], y_in, inner[:, 1]])
        l3 = np.column_stack([lane[:, 0], y_lane, lane[:, 1]])
        k3 = np.column_stack([kerb[:, 0], y_kerb, kerb[:, 1]])
        f3 = np.column_stack([far[:, 0], y_far, far[:, 1]])
        deck.append(_quads(i3[:-1], l3[:-1], i3[1:], l3[1:], road_col))
        deck.append(_quads(l3[:-1], k3[:-1], l3[1:], k3[1:], shoulder_col))
        skirt.append(_quads(k3[:-1], f3[:-1], k3[1:], f3[1:], skirt_col))
        # The edge line runs on unbroken from the through road onto the ramp.
        if not edge_line:
            continue
        half_line = 0.5 * (cfg.LINE_WIDTH if look is None else look.width)
        a, b = ring(lane_o - half_line), ring(lane_o + half_line)
        lift = cfg.LINE_EPS - cfg.ROAD_EPS
        a3 = np.column_stack([a[:, 0], y_lane + lift, a[:, 1]])
        b3 = np.column_stack([b[:, 0], y_lane + lift, b[:, 1]])
        lines.append(_quads(a3[:-1], b3[:-1], a3[1:], b3[1:], line_col))
    stack = lambda parts: np.vstack(parts) if parts else np.zeros((0, 7))
    return stack(deck), stack(skirt), stack(lines)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    idx = np.where(mask)[0]
    if not idx.size:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return [(int(a), int(e)) for a, e in zip(starts, ends) if e > a]


def _ground(terrain, x: float, z: float) -> float:
    return float(terrain._height_from_grid(
        min(max(x, 0.0), terrain.width - 1e-6), min(max(z, 0.0), terrain.height - 1e-6)
    ))


def _parapet_gaps(built: BuiltNetwork, b: BuiltEdge, grid: _EdgeGrid, side: float) -> np.ndarray:
    """Where ``b``'s parapet on ``side`` is left out, one flag per row of ``grid``: where a road
    joins or leaves it there (a ramp's own lane and the taper running on past its tip), so the
    wall never stands across a lane.
    """
    spec = b.edge.spec
    gaps = np.zeros(len(grid.s), dtype=bool)
    for zone in _nose_zones(built, b):
        if zone["side"] != side:
            continue
        lo, hi = sorted((zone["s"], zone["s"] + zone["away"] * zone["length"]))
        gaps |= (grid.s >= lo - 1.0) & (grid.s <= hi + 1.0)
    line = grid.line(side * (spec.half_width + 0.5 * PARAPET_WIDTH))
    for junction in built.network.junctions_on(b.edge.id):
        for leg in junction.legs:
            if leg.edge == b.edge.id or leg.edge not in built.edges:
                continue
            other = built.edges[leg.edge].edge
            reach = other.spec.half_width + PARAPET_WIDTH
            path = other.points_at(np.arange(0.0, other.length + 2.0, 2.0))
            near = np.flatnonzero(cKDTree(path).query(line[:, [0, 2]])[0] < reach + 2.0)
            for i in near:
                p = (float(line[i, 0]), float(line[i, 2]))
                st, off = other.locate(p)
                foot = other.offset_point(st, off)
                if abs(off) < reach and math.hypot(p[0] - foot[0], p[1] - foot[1]) < 0.5:
                    gaps[i] = True
    return gaps


def parapet_boxes(built: BuiltNetwork) -> np.ndarray:
    """The boxes a car runs into along every bridge's two parapets: ``x z yaw half_len half_wid y0 y1``.

    As solid as a wall beside the road (they were only drawn, and a car went through one and
    off the bridge); the foot goes well down, so nothing passes under it either.
    """
    boxes = []
    for b in built.edges.values():
        if not np.any(b.span_code == 1):
            continue
        grid = _EdgeGrid(b)
        for i0, i1 in _runs(grid.span == 1):
            if i1 <= i0:
                continue
            rows = slice(i0, i1 + 1)
            for side in (1.0, -1.0):
                mid = grid.line(side * (b.edge.spec.half_width + 0.5 * PARAPET_WIDTH))[rows]
                gap = _parapet_gaps(built, b, grid, side)[rows]
                keep = ~(gap[1:] | gap[:-1])
                if not keep.any():
                    continue
                mid0, mid1 = mid[:-1][keep], mid[1:][keep]
                run = mid1 - mid0
                centre = 0.5 * (mid1 + mid0)
                boxes.append(np.column_stack([
                    centre[:, 0], centre[:, 2], np.arctan2(run[:, 0], run[:, 2]),
                    0.5 * np.hypot(run[:, 0], run[:, 2]) + 0.05, np.full(len(run), 0.5 * PARAPET_WIDTH),
                    np.minimum(mid0[:, 1], mid1[:, 1]) - DECK_DEPTH,
                    np.maximum(mid0[:, 1], mid1[:, 1]) + PARAPET_HEIGHT,
                ]))
    if not boxes:
        return np.zeros((0, 7))
    out = np.vstack(boxes)
    return out[np.isfinite(out).all(axis=1)]


def _bridge(terrain, built: BuiltNetwork, b: BuiltEdge, grid: _EdgeGrid, i0: int, i1: int) -> List[np.ndarray]:
    """Parapets, deck edge, underside, abutments and piers of one bridge."""
    parts: List[np.ndarray] = []
    spec = b.edge.spec
    limit = spec.half_width
    rows = slice(i0, i1 + 1)
    up = np.array([0.0, 1.0, 0.0])
    bottoms = []
    for side in (1.0, -1.0):
        inner = grid.line(side * limit)[rows]
        outer = grid.line(side * (limit + PARAPET_WIDTH))[rows]
        outer[:, 1] = inner[:, 1]
        top_in, top_out = inner + up * PARAPET_HEIGHT, outer + up * PARAPET_HEIGHT
        bottom = outer - up * DECK_DEPTH
        parts.append(_lit(top_out[:-1], bottom[:-1], top_out[1:], bottom[1:], CONCRETE))
        # The wall itself, broken where a road joins or leaves (as its boxes are).
        gap = _parapet_gaps(built, b, grid, side)[rows]
        for a, e in _runs(~(np.concatenate((gap[1:] | gap[:-1], [True])))):
            e += 1
            w = slice(a, e + 1)
            parts.append(_lit(inner[w][:-1], top_in[w][:-1], inner[w][1:], top_in[w][1:], CONCRETE))
            parts.append(_lit(top_in[w][:-1], top_out[w][:-1], top_in[w][1:], top_out[w][1:], CONCRETE))
            # The wall's two ends, so it is not hollow seen from the road leading on.
            for i in (a, e):
                parts.append(_lit([inner[i]], [top_in[i]], [outer[i]], [top_out[i]], CONCRETE))
        bottoms.append(bottom)
    parts.append(_lit(bottoms[0][:-1], bottoms[1][:-1], bottoms[0][1:], bottoms[1][1:], CONCRETE_DARK))
    # Abutment walls where the bridge meets the ground.
    for i in (0, -1):
        a, c = bottoms[0][i], bottoms[1][i]
        ga = np.array([a[0], min(_ground(terrain, a[0], a[2]), a[1]) - 1.0, a[2]])
        gc = np.array([c[0], min(_ground(terrain, c[0], c[2]), c[1]) - 1.0, c[2]])
        parts.append(_lit([a], [c], [ga], [gc], CONCRETE))
    # Piers, except where a road passes underneath.
    length = grid.s[i1] - grid.s[i0]
    count = int(length // PIER_SPACING)
    for k in range(1, count + 1):
        s = grid.s[i0] + length * k / (count + 1)
        i = int(np.clip(np.searchsorted(grid.s, s), i0, i1))
        centre, normal, along = grid.centers[i], grid.normals[i], grid.dirs[i]
        deck_y = float(grid.height(0.0)[i]) - DECK_DEPTH
        for side in (0.55, -0.55) if spec.lanes > 2 else (0.0,):
            p = centre + normal * side * spec.half_road
            below = built.surface.query(p[0], p[1], False)
            clear = all(
                (lambda q: q is None or q[0] > deck_y - 2.0)(
                    built.surface.query(p[0] + along[0] * t, p[1] + along[1] * t, False)
                )
                for t in (-3.0, 0.0, 3.0)
            )
            del below
            if not clear:
                continue
            base = _ground(terrain, p[0], p[1]) - 0.5
            if deck_y - base < 0.6:
                continue
            hx, hz = along * 0.6, normal * (0.9 if spec.lanes > 2 else 0.35 * spec.half_width)
            corners = [p - hx - hz, p + hx - hz, p + hx + hz, p - hx + hz]
            for q0, q1 in zip(corners, corners[1:] + corners[:1]):
                parts.append(_lit(
                    [[q0[0], base, q0[1]]], [[q1[0], base, q1[1]]],
                    [[q0[0], deck_y, q0[1]]], [[q1[0], deck_y, q1[1]]], CONCRETE,
                ))
    return parts


def _tunnel_section(half: float) -> np.ndarray:
    """Outline of the bore: ``(offset, height above the road)`` from one wall round to the other."""
    theta = np.linspace(math.pi, 0.0, 11)
    arch = np.column_stack([half * np.cos(theta), TUNNEL_WALL + (TUNNEL_CROWN - TUNNEL_WALL) * np.sin(theta)])
    return np.vstack([[-half, -0.3], arch, [half, -0.3]])


def _tunnel(terrain, b: BuiltEdge, grid: _EdgeGrid, i0: int, i1: int) -> List[np.ndarray]:
    """Lining and portal walls of one tunnel."""
    parts: List[np.ndarray] = []
    spec = b.edge.spec
    half = spec.half_width + 0.05
    section = _tunnel_section(half)
    rows = np.arange(i0, i1 + 1)
    centre_y = grid.height(0.0)[rows]

    def ring(offset, rise):
        return np.column_stack([
            grid.centers[rows, 0] + grid.normals[rows, 0] * offset,
            centre_y + rise,
            grid.centers[rows, 1] + grid.normals[rows, 1] * offset,
        ])

    lines = [ring(o, h) for o, h in section]
    for a, c in zip(lines[:-1], lines[1:]):
        parts.append(_lit(a[:-1], c[:-1], a[1:], c[1:], CONCRETE_DARK))
    # Portal walls: the opening's outline joined to a rectangle around it.
    wide, top = half + PORTAL_MARGIN, TUNNEL_CROWN + PORTAL_TOP
    outer = []
    for o, h in section:
        if h <= TUNNEL_WALL + 1e-6:
            outer.append((math.copysign(wide, o), h))
        else:
            scale = min(wide / max(abs(o), 1e-6), top / max(h, 1e-6))
            outer.append((o * scale, h * scale))
    for i in (i0, i1):
        c, nrm, y = grid.centers[i], grid.normals[i], float(grid.height(0.0)[i])

        def at(o, h):
            return [c[0] + nrm[0] * o, y + h, c[1] + nrm[1] * o]

        for (o0, h0), (o1, h1), (p0, q0), (p1, q1) in zip(section[:-1], section[1:], outer[:-1], outer[1:]):
            parts.append(_lit([at(o0, h0)], [at(o1, h1)], [at(p0, q0)], [at(p1, q1)], CONCRETE))
    return parts


def tunnel_holes(terrain, built: BuiltNetwork) -> Optional[np.ndarray]:
    """Terrain cells to leave out so a tunnel mouth is open.

    Only cells that would hang inside the bore are removed (those at the
    portals, where the ground climbs from the cutting to the hill); the hill
    above the tunnel stays whole.
    """
    mask = None
    for b in built.edges.values():
        for span in b.edge.spans:
            if span.kind != "tunnel":
                continue
            if mask is None:
                mask = np.zeros((terrain.res_x - 1, terrain.res_z - 1), dtype=bool)
            csx, csz = terrain.cell_size_x, terrain.cell_size_z
            cell = max(csx, csz)
            half = b.edge.spec.half_width + 0.5 * cell
            # Cells whose centre lies over the bore and that dip into it.
            ix, iz = np.meshgrid(np.arange(terrain.res_x - 1), np.arange(terrain.res_z - 1), indexing="ij")
            centres = np.column_stack([(ix.ravel() + 0.5) * csx, (iz.ravel() + 0.5) * csz])
            inside = (b.s >= span.start_s - 0.5 * cell) & (b.s <= span.end_s + 0.5 * cell)
            if not inside.any():
                continue
            from scipy.spatial import cKDTree

            pts = b.centers[inside]
            dist, idx = cKDTree(pts).query(centres, distance_upper_bound=half)
            near = np.where(np.isfinite(dist))[0]
            top = (b.surface_y[inside])[idx[near]] + TUNNEL_CROWN + 0.4
            h = terrain.heights
            cx, cz = ix.ravel()[near], iz.ravel()[near]
            lowest = np.minimum.reduce([h[cx, cz], h[cx + 1, cz], h[cx, cz + 1], h[cx + 1, cz + 1]])
            dip = lowest < top
            mask[cx[dip], cz[dip]] = True
    return mask


def build_network_vertices(
    terrain,
    built: BuiltNetwork,
    *,
    road_color=cfg.ROAD_COL,
    skirt_color=None,
    convention: Convention = US,
    marks: bool = True,
    painted: bool = True,
    trail: Optional[str] = None,
    snow: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """All road meshes of a network.

    Returns flat ``float32`` arrays: ``deck``, ``skirt``, ``marks`` (patches,
    sealed cracks and old lines, unless ``marks`` is off), ``edging`` (the
    ragged edges of pavement and shoulder) and ``lines`` (none at all unless
    ``painted``) as ``x y z r g b a``; ``relief`` (potholes and bumps) as ``x y
    z r g b a nx ny nz``; ``structures`` (bridges, tunnels) as ``x y z nx ny nz
    r g b a``.  In ``lines`` and ``marks`` alpha is how worn the paint is, in
    ``edging`` how much of the ground is covered (see :mod:`.paint`).

    ``trail`` (a kind in :mod:`.trails`) makes every road a trail: the deck and
    shoulder are the ground's own colour, and ``treads`` holds its wheel tracks
    and worn ground (alpha as in ``edging``) in place of any edging.

    ``snow`` (from :func:`.snow.plan_snow`) puts snow on the roads: ``snow`` holds
    it, drawn over everything else on them, ``ice`` any ice over that, and the
    banks of snow beside them are in ``structures``.
    """
    from .roadworks import network_seed

    if skirt_color is None:
        skirt_color = road_color
    road_col = list(road_color)[:4]
    skirt_col = list(skirt_color)[:4]
    town = built.network.template == "town"
    if town:
        # Streets run kerb to kerb: no grass shoulder or verge, just gutter.
        skirt_col = [0.80 * c for c in road_col[:3]] + [1.0]
    decks, skirts, lines, reliefs, structures, edging = [], [], [], [], [], []
    index = {id(part): i for i, part in enumerate(built.surface.parts)}
    grids = {b.edge.id: _EdgeGrid(b) for b in built.edges.values()}
    seed = network_seed(built.network)
    looks = paint.looks(built, seed, unpainted=not painted)
    treads, snowy, ice = [], [], []
    relief_col = None
    if trail is not None:
        from . import trails

        # Nothing is paved: the road is the ground, and its tracks lie on it.
        road_col = list(skirt_col)
    for b in built.edges.values():
        grid = grids[b.edge.id]
        look = looks[b.edge.id]
        shoulder_col = skirt_col if trail is not None else paint.shoulder_colour(look, road_col, skirt_col)
        if trail is not None:
            relief_col = trails.relief_colour(trail, skirt_col, b.edge.spec)
        deck, skirt, relief = _pavement(terrain, built, b, grid, road_col, skirt_col, index[id(b.surface)], shoulder_col,
                                        relief_col)
        corner_deck, corner_skirt = _corners(terrain, built, b, grids, road_col, skirt_col, shoulder_col)
        if town:
            corner_skirt = np.zeros((0, 7))  # the sidewalk takes its place
        nose_deck, nose_skirt, nose_lines = _ramp_noses(terrain, built, b, grids, road_col, skirt_col, shoulder_col, look)
        lines.append(nose_lines)
        decks += [deck, corner_deck, nose_deck]
        skirts += [skirt, corner_skirt, nose_skirt]
        reliefs.append(relief)
        lines.append(paint.line_mesh(b, grid, look, seed))
        if trail is not None:
            treads.append(trails.tread_mesh(b, grid, trail, skirt_col, seed))
        elif not town:
            edging.append(paint.edge_mesh(built, b, grid, look, road_col, skirt_col, seed, terrain,
                                          cuts=_edge_cuts(built, b), limits=_gore_limits(built, b, grid)))
        if snow is not None and b.edge.id in snow:
            from .snow import bank_mesh, ice_mesh, snow_mesh

            snowy.append(snow_mesh(b, grid, snow[b.edge.id], seed))
            ice.append(ice_mesh(b, grid, snow[b.edge.id], seed))
            structures.append(bank_mesh(b, grid, snow[b.edge.id], seed, terrain))
        for i0, i1 in _runs(grid.span == 1):
            structures += _bridge(terrain, built, b, grid, i0, i1)
        for i0, i1 in _runs(grid.span == 2):
            structures += _tunnel(terrain, b, grid, i0, i1)
    if painted:
        plain = all(look.plain for look in looks.values())
        lines.append(junction_paint(built, convention, worn=not plain))
    worn = []
    if marks:
        from .surface_marks import build_surface_marks

        worn.append(build_surface_marks(built, grids, road_col))

    def flat(parts, width):
        parts = [p for p in parts if len(p)]
        if not parts:
            return np.zeros(0, dtype="f4")
        return np.vstack(parts).astype("f4").ravel()

    return {
        "deck": flat(decks, 7),
        "skirt": flat(skirts, 7),
        "marks": flat(worn, 7),
        "edging": flat(edging, 7),
        "treads": flat(treads, 7),
        "snow": flat(snowy, 7),
        "ice": flat(ice, 7),
        "lines": flat(lines, 7),
        "relief": flat(reliefs, 10),
        "structures": flat(structures, 10),
        "driveline": np.zeros(0, dtype="f4"),
    }


__all__ = ["build_network_vertices", "corner_rings", "edge_lines", "junction_paint", "tunnel_holes"]
