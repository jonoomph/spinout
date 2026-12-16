"""What years of repairs leave on a road: patches, sealed cracks and old lines.

All of it is flat colour lying on the pavement, under the painted lines:

* patches of newer asphalt, from a square a metre across to a whole lane (or
  every lane) relaid for up to a quarter of a mile;
* utility cuts: a narrow trench dug across a lane or the whole road and filled;
* cracks sealed with tar, wandering along the road and running across it;
* old lane lines beside the real ones, either worn nearly away or painted
  over in black.

None of it changes how the road drives.  The same roads always get the same
marks, and no other random draw is disturbed.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from . import plan as cfg
from .build import _relief_cells

MARK_LIFT = 0.012          # m above the pavement; the painted lines are at LINE_EPS
LONG_PATCH_MAX = 400.0     # m: a quarter of a mile
TAR = (0.075, 0.075, 0.085)
TAR_WIDTH = (0.07, 0.13)   # m
END_CLEAR = 6.0            # m of clean road at each end of a road
RAMP_END_CLEAR = 30.0      # ...and of a ramp, where it runs beside the road it leaves


def grid_points(grid, s, o, lift: float = 0.0) -> np.ndarray:
    """World ``x y z`` on a road's surface at stations ``s`` and offsets ``o`` (arrays of one shape)."""
    s, o = np.asarray(s, dtype=float), np.asarray(o, dtype=float)
    i = np.clip(np.searchsorted(grid.s, s, side="right") - 1, 0, len(grid.s) - 2)
    j = np.clip(np.searchsorted(grid.offsets, o, side="right") - 1, 0, len(grid.offsets) - 2)
    fs = np.clip((s - grid.s[i]) / np.maximum(grid.s[i + 1] - grid.s[i], 1e-9), 0.0, 1.0)
    fo = np.clip((o - grid.offsets[j]) / np.maximum(grid.offsets[j + 1] - grid.offsets[j], 1e-9), 0.0, 1.0)
    h = grid.heights
    y = (h[i, j] * (1 - fo) + h[i, j + 1] * fo) * (1 - fs) + (h[i + 1, j] * (1 - fo) + h[i + 1, j + 1] * fo) * fs
    centre = grid.centers[i] * (1 - fs)[..., None] + grid.centers[i + 1] * fs[..., None]
    normal = grid.normals[i] * (1 - fs)[..., None] + grid.normals[i + 1] * fs[..., None]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    return np.stack([centre[..., 0] + normal[..., 0] * o, y + lift, centre[..., 1] + normal[..., 1] * o], axis=-1)


class _Surface:
    """Points on a road's pavement at any station and offset."""

    def __init__(self, b, grid, limits: Optional[dict] = None):
        self.b, self.grid = b, grid
        # Beside a ramp the shoulder is squeezed (see ``mesh._gore_limits``): nothing is drawn beyond it.
        self.limits = limits or {}
        self.relief = np.zeros((len(grid.s), len(grid.offsets)), dtype=bool)
        if b.features:
            for i, j in _relief_cells(b.surface, b.features, grid.s, grid.offsets):
                self.relief[i, j] = True

    def cell(self, s, o):
        grid = self.grid
        i = np.clip(np.searchsorted(grid.s, s, side="right") - 1, 0, len(grid.s) - 2)
        j = np.clip(np.searchsorted(grid.offsets, o, side="right") - 1, 0, len(grid.offsets) - 2)
        return i, j

    def points(self, s, o, lift: float = MARK_LIFT) -> np.ndarray:
        """World ``x y z`` at stations ``s`` and offsets ``o`` (arrays of one shape)."""
        return grid_points(self.grid, s, o, lift)

    def clear(self, s, o) -> np.ndarray:
        """Whether the pavement at each point is plain: not broken into a pothole or bump."""
        o = np.asarray(o, dtype=float)
        i, j = self.cell(np.asarray(s, dtype=float), o)
        ok = ~self.relief[i, j]
        for side, limit in self.limits.items():
            ok &= (o * side <= 0.0) | (np.abs(o) < np.minimum(limit[i], limit[i + 1]) - 0.1)
        return ok


def _tris(a, b, c, d, colour) -> np.ndarray:
    a, b, c, d = (np.asarray(v, dtype=float).reshape(-1, 3) for v in (a, b, c, d))
    if not len(a):
        return np.zeros((0, 7))
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    # Alpha, if given, is how worn a mark is (see ``paint``): sealant and old paint wear through too.
    alpha = float(colour[3]) if len(colour) > 3 else 1.0
    return np.hstack([pos, np.tile([*colour[:3], alpha], (len(pos), 1))])


def rectangle(surface: _Surface, s0: float, s1: float, o0: float, o1: float, colour) -> np.ndarray:
    """A patch between two stations and two offsets, lying in the pavement cell by cell."""
    grid = surface.grid
    s0, s1 = max(min(s0, s1), float(grid.s[0])), min(max(s0, s1), float(grid.s[-1]))
    o0, o1 = min(o0, o1), max(o0, o1)
    if s1 - s0 < 0.05 or o1 - o0 < 0.03:
        return np.zeros((0, 7))
    stations = np.concatenate(([s0], grid.s[(grid.s > s0 + 1e-6) & (grid.s < s1 - 1e-6)], [s1]))
    offsets = np.concatenate(([o0], grid.offsets[(grid.offsets > o0 + 1e-6) & (grid.offsets < o1 - 1e-6)], [o1]))
    ss, oo = np.meshgrid(stations, offsets, indexing="ij")
    pts = surface.points(ss, oo)
    keep = surface.clear(0.5 * (ss[:-1, :-1] + ss[1:, 1:]), 0.5 * (oo[:-1, :-1] + oo[1:, 1:]))
    return _tris(pts[:-1, :-1][keep], pts[:-1, 1:][keep], pts[1:, :-1][keep], pts[1:, 1:][keep], colour)


def ribbon(surface: _Surface, s: Sequence[float], o: Sequence[float], width, colour, step: float = 0.7) -> np.ndarray:
    """A band of ``width`` along the line through ``(s, o)``, which may wander or run across the road."""
    s, o = np.asarray(s, dtype=float), np.asarray(o, dtype=float)
    if len(s) < 2:
        return np.zeros((0, 7))
    # Cut into pieces no longer than the pavement's own cells.
    run = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(s), np.diff(o)))))
    if run[-1] < 0.05:
        return np.zeros((0, 7))
    at = np.linspace(0.0, run[-1], max(2, int(np.ceil(run[-1] / step)) + 1))
    s, o = np.interp(at, run, s), np.interp(at, run, o)
    width = np.interp(at, run, np.broadcast_to(np.asarray(width, dtype=float), run.shape))
    ds, do = np.gradient(s), np.gradient(o)
    norm = np.maximum(np.hypot(ds, do), 1e-9)
    ns, no = -do / norm * 0.5 * width, ds / norm * 0.5 * width
    lo, hi = float(surface.grid.s[0]), float(surface.grid.s[-1])
    left = surface.points(np.clip(s + ns, lo, hi), o + no)
    right = surface.points(np.clip(s - ns, lo, hi), o - no)
    keep = surface.clear(0.5 * (s[:-1] + s[1:]), 0.5 * (o[:-1] + o[1:]))
    return _tris(left[:-1][keep], right[:-1][keep], left[1:][keep], right[1:][keep], colour)


def _shade(road_col, factor: float, tint: float = 0.0):
    """The road's colour made darker or lighter, ``tint`` pulling it towards blue-black tar."""
    base = np.asarray(road_col[:3], dtype=float) * factor
    return tuple(np.clip(base * (1.0 - tint) + np.asarray(TAR) * tint, 0.0, 1.0))


def _patch_colour(rng, road_col):
    """Fresh black asphalt, a patch a few years old, or an old one bleached paler than the road."""
    roll = rng.random()
    if roll < 0.45:
        return _shade(road_col, float(rng.uniform(0.34, 0.50)), 0.25)
    if roll < 0.85:
        return _shade(road_col, float(rng.uniform(0.62, 0.84)))
    return _shade(road_col, float(rng.uniform(1.07, 1.16)))


def _lane_edges(spec) -> np.ndarray:
    return -spec.half_road + np.arange(spec.lanes + 1) * spec.lane_width


def _small_patches(surface, spec, rng, road_col, lo, hi, density) -> List[np.ndarray]:
    parts = []
    edges = _lane_edges(spec)
    for _ in range(int(rng.poisson((hi - lo) / 110.0 * density))):
        s = float(rng.uniform(lo, hi))
        lane = int(rng.integers(spec.lanes))
        colour = _patch_colour(rng, road_col)
        kind = rng.random()
        if kind < 0.22:
            # A utility cut: a trench across one lane, or the whole road.
            length = float(rng.uniform(0.5, 1.3))
            o0, o1 = (edges[0], edges[-1]) if rng.random() < 0.45 else (edges[lane], edges[lane + 1])
            o0, o1 = o0 + 0.05, o1 - 0.05
        else:
            length = float(rng.uniform(1.2, 4.0) if kind < 0.75 else rng.uniform(4.0, 14.0))
            width = float(rng.uniform(0.7, spec.lane_width))
            if rng.random() < 0.4:
                width = spec.lane_width           # the full lane, line to line
            o0 = edges[lane] + float(rng.uniform(0.0, spec.lane_width - width))
            o1 = o0 + width
        parts.append(rectangle(surface, s, s + length, o0, o1, colour))
        if kind >= 0.22 and rng.random() < 0.3:
            # Patched twice: a second, newer square overlapping the first.
            shift = float(rng.uniform(0.4, 0.8)) * length
            parts.append(rectangle(surface, s + shift, s + shift + float(rng.uniform(1.0, 3.0)),
                                   o0 + float(rng.uniform(-0.3, 0.3)), min(o0 + float(rng.uniform(0.8, 2.0)), edges[-1]),
                                   _patch_colour(rng, road_col)))
    return parts


def _long_patches(surface, spec, rng, road_col, lo, hi, density) -> List[np.ndarray]:
    """A lane, one direction's lanes, or the whole road relaid for a long stretch."""
    parts = []
    edges = _lane_edges(spec)
    if hi - lo < 60.0:
        return parts
    for _ in range(int(rng.poisson(min((hi - lo) / 600.0, 2.0) * density))):
        length = float(min(rng.choice([rng.uniform(25.0, 80.0), rng.uniform(80.0, 220.0), rng.uniform(220.0, LONG_PATCH_MAX)]),
                           hi - lo - 10.0))
        s = float(rng.uniform(lo, hi - length))
        roll = rng.random()
        if roll < 0.5 or spec.lanes == 1:
            lane = int(rng.integers(spec.lanes))
            o0, o1 = edges[lane], edges[lane + 1]
        elif roll < 0.75 and spec.lanes >= 4:
            half = spec.lanes // 2
            o0, o1 = (edges[0], edges[half]) if rng.random() < 0.5 else (edges[half], edges[-1])
        else:
            # Every lane, and sometimes the shoulders with them.
            reach = spec.half_width if rng.random() < 0.4 else spec.half_road
            o0, o1 = -reach, reach
        colour = _shade(road_col, float(rng.uniform(0.55, 0.86)), float(rng.uniform(0.0, 0.2)))
        if rng.random() < 0.15:
            colour = _shade(road_col, float(rng.uniform(1.06, 1.14)))
        parts.append(rectangle(surface, s, s + length, o0, o1, colour))
    return parts


def _tar(surface, spec, rng, lo, hi, density) -> List[np.ndarray]:
    """Clusters of sealed cracks: some run with the road, some across it."""
    parts = []
    edges = _lane_edges(spec)
    for _ in range(int(rng.poisson((hi - lo) / 95.0 * density))):
        length = float(rng.uniform(12.0, 70.0))
        s0 = float(rng.uniform(lo, max(lo + 1.0, hi - length)))
        s1 = min(s0 + length, hi)
        colour = (*(np.asarray(TAR) * float(rng.uniform(0.8, 1.5))), float(rng.uniform(0.75, 1.0)))
        o_lo, o_hi = edges[0] + 0.2, edges[-1] - 0.2
        if spec.lanes > 1 and rng.random() < 0.55:
            lane = int(rng.integers(spec.lanes))            # one lane's worth
            o_lo, o_hi = edges[lane] + 0.15, edges[lane + 1] - 0.15
        for _ in range(int(rng.integers(1, 4))):
            # Along the road: a slow random walk, often down a wheel track or a lane joint.
            a = float(rng.uniform(s0, s0 + 0.4 * (s1 - s0)))
            c = float(rng.uniform(a + 5.0, s1 + 1.0))
            stations = np.arange(a, min(c, hi), 0.7)
            if len(stations) < 3:
                continue
            walk = np.cumsum(rng.normal(0.0, 0.055, len(stations)))
            walk -= np.linspace(0.0, walk[-1] * float(rng.uniform(0.3, 1.0)), len(stations))
            offsets = np.clip(float(rng.uniform(o_lo, o_hi)) + walk, edges[0] + 0.1, edges[-1] - 0.1)
            width = float(rng.uniform(*TAR_WIDTH)) * (1.0 + 0.35 * np.sin(np.linspace(0.0, rng.uniform(3.0, 12.0), len(stations))))
            parts.append(ribbon(surface, stations, offsets, width, colour))
        for _ in range(int(rng.integers(0, 6))):
            # Across the road: lane line to lane line, a little crooked.
            at = float(rng.uniform(s0, s1))
            across = np.arange(o_lo, o_hi + 1e-6, 0.5)
            if len(across) < 3:
                continue
            stations = at + np.cumsum(rng.normal(0.0, 0.07, len(across))) + (across - o_lo) * float(rng.uniform(-0.12, 0.12))
            parts.append(ribbon(surface, np.clip(stations, lo, hi), across, float(rng.uniform(*TAR_WIDTH)), colour, step=0.35))
    return parts


def _ghost_lines(surface, spec, rng, road_col, lo, hi, density) -> List[np.ndarray]:
    """Lines from an older layout: beside the real ones, faded or blacked out."""
    from .mesh import edge_lines

    parts = []
    if hi - lo < 50.0:
        return parts
    lines = edge_lines(spec)
    period = cfg.DASH_LENGTH + cfg.GAP_LENGTH
    for _ in range(int(rng.poisson(min((hi - lo) / 420.0, 2.5) * density))):
        length = float(min(rng.uniform(40.0, 320.0), hi - lo - 4.0))
        s0 = float(rng.uniform(lo, hi - length))
        blacked = rng.random() < 0.5
        # When a road is re-striped every line moves the same way.
        shift = float(rng.uniform(0.22, 1.1)) * (1.0 if rng.random() < 0.5 else -1.0)
        # Sometimes the old lines drift back to the new over the stretch: a lane shift that was undone.
        end_shift = shift * (float(rng.uniform(0.0, 0.5)) if rng.random() < 0.3 else 1.0)
        chosen = lines if rng.random() < 0.45 else [lines[int(rng.integers(len(lines)))]]
        phase = float(rng.uniform(0.0, period))
        for off, colour, dashed, _ in chosen:
            if blacked:
                tone, width = _shade(road_col, float(rng.uniform(0.30, 0.48)), 0.3), cfg.LINE_WIDTH + float(rng.uniform(0.04, 0.10))
                tone = (*tone, float(rng.uniform(0.7, 1.0)))
            else:
                keep = float(rng.uniform(0.08, 0.24))
                tone = (*(np.asarray(road_col[:3]) * (1.0 - keep) + np.asarray(colour[:3]) * keep), float(rng.uniform(0.35, 0.65)))
                width = cfg.LINE_WIDTH * float(rng.uniform(0.75, 1.0))
            stations = np.arange(s0, s0 + length, 0.7)
            offsets = off + shift + (end_shift - shift) * (stations - s0) / max(length, 1e-6)
            inside = np.abs(offsets) < spec.half_road + 0.5 * spec.shoulder
            draw = inside & (((stations + phase) % period) < cfg.DASH_LENGTH if dashed else True)
            if not blacked:
                # Worn right through in places.
                gaps = np.interp(stations, np.arange(s0, s0 + length + 9.0, 9.0),
                                 rng.random(int(length / 9.0) + 2))
                draw &= gaps > float(rng.uniform(0.2, 0.55))
            idx = np.where(draw)[0]
            if not len(idx):
                continue
            for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                if len(run) >= 2:
                    parts.append(ribbon(surface, stations[run], offsets[run], width, tone))
    return parts


def road_marks(built, b, grid, road_col, seed: int) -> np.ndarray:
    """Patches, sealed cracks and old lines of one road: ``x y z r g b a`` triangles."""
    edge, spec = b.edge, b.edge.spec
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(edge.id), 4409])
    clear = RAMP_END_CLEAR if spec.road_class == "ramp" else END_CLEAR
    lo, hi = clear, edge.length - clear
    if hi - lo < 15.0:
        return np.zeros((0, 7))
    # Each road has its own history: some are new, some are more patch than road.
    age = float(rng.choice([0.0, 0.35, 0.8, 1.3, 2.0], p=[0.12, 0.25, 0.30, 0.22, 0.11]))
    if age <= 0.0:
        return np.zeros((0, 7))
    town = built.network.template == "town"
    from .mesh import _gore_limits

    surface = _Surface(b, grid, _gore_limits(built, b, grid))
    parts: List[np.ndarray] = []
    # Largest first, so a small patch shows on top of a relaid lane.
    parts += _long_patches(surface, spec, rng, road_col, lo, hi, age)
    parts += _small_patches(surface, spec, rng, road_col, lo, hi, age * (1.6 if town else 1.0))
    parts += _tar(surface, spec, rng, lo, hi, age)
    if spec.road_class != "ramp":
        parts += _ghost_lines(surface, spec, rng, road_col, lo, hi, min(age, 1.3))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


def build_surface_marks(built, grids: dict, road_col, seed: Optional[int] = None) -> np.ndarray:
    """Every road's marks.  ``grids`` is each edge's cross-sections, as the pavement was built from."""
    from .roadworks import network_seed

    if built.network.template.startswith("track") or getattr(built.network, "drive", None) is not None:
        # A scenario track or a test world has only what its level puts there: an old patch
        # down a lane looked like something lying in it.
        return np.zeros((0, 7))
    seed = network_seed(built.network) if seed is None else int(seed)
    parts = [road_marks(built, b, grids[b.edge.id], road_col, seed) for b in built.edges.values()]
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


__all__ = ["LONG_PATCH_MAX", "MARK_LIFT", "build_surface_marks", "grid_points", "rectangle", "ribbon", "road_marks"]
