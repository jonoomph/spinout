"""Dirt and gravel trails: two wheel tracks worn into the ground, nothing paved.

A trail is a road of its own kind (``ROAD_TYPES`` in ``environment.py``): a
driveway, a farm track, a service or back road.  One lane, slow, with poor
grip, and no paint; what traffic there is goes the drive's own way.  It is drawn as the ground it runs over,
and on that ground:

* the two tracks the wheels have worn, a car's track apart: bare dirt, or gravel
  pressed into the earth, a hand or two wide, with ragged edges where the
  grass (or sand, or snow) meets them, the odd stretch half grown over;
* between and about them, patches of bare or stony ground, thinning out at
  the trail's sides so that it has no edge drawn with a ruler.

Both lie on the road's surface as the ragged edges of a paved road do (see
:mod:`.paint`): alpha is how much of the ground is covered, and the shader
frays it.  When it rains, water stands in the tracks and nowhere else
(``wetroad.py``).

What a trail's grip is, wet and dry, is set beside the other road types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np

from .paint import CHANNEL_B, DIRT, GRAVEL, wander

TRAIL_TYPES = ("dirt_trail", "gravel_trail")
# The layouts a trail can have: one road through the country (no junctions, towns or highways).
TRAIL_TEMPLATES = (("country", 1.0),)

TRACK_HALF = 0.82          # m from a lane's middle to each wheel track: half a car's track (1.53 to 1.75 m)
TRACK_WIDTH = (0.42, 0.62) # m: how wide the bare part of a track is, narrow to wide
TRACK_STEP = 0.07          # m between samples across a track (the shader frays it finer)
ROWS = 2                   # every so many of the road's cross-sections along it
WORN_LIFT = 0.007          # m above the surface: the worn ground under the tracks...
TRACK_LIFT = 0.009         # ...and the tracks over it
END_FADE = 4.0             # m over which the tracks fade in at each end of a road


@dataclass(frozen=True)
class TrailKind:
    """How one kind of trail looks and is laid out.

      track: colour of the wheel tracks (mixed a little with the ground's)
      ground_mix: how much of the ground's colour is in the tracks
      worn: how much of the ground between and beside the tracks is bare, on average
      lane_width / shoulder: metres, low to high.  The shoulder is firm ground the colour of
        the ground about it: room to put two wheels on the grass and go round something.
      speed_mph: posted limits, low to high
      wear: ``(bump_amp, hole_amp)`` ranges for the surface's bumps and holes
    """

    track: Tuple[float, float, float]
    ground_mix: float
    worn: float
    lane_width: Tuple[float, float]
    shoulder: Tuple[float, float]
    speed_mph: Tuple[int, int]
    wear: Tuple[Tuple[float, float], Tuple[float, float]]


KINDS: Dict[str, TrailKind] = {
    "dirt_trail": TrailKind(track=DIRT, ground_mix=0.15, worn=0.35, lane_width=(3.0, 3.6), shoulder=(1.2, 1.8),
                            speed_mph=(10, 20), wear=((0.04, 0.09), (0.03, 0.07))),
    "gravel_trail": TrailKind(track=GRAVEL, ground_mix=0.10, worn=0.5, lane_width=(3.2, 3.8), shoulder=(1.2, 1.8),
                              speed_mph=(15, 25), wear=((0.03, 0.08), (0.02, 0.06))),
}


def is_trail(road_type: Optional[str]) -> bool:
    return road_type in KINDS


def wear(road_type: str, rng) -> Tuple[float, float]:
    """``(bump_amp, hole_amp)`` for a trail's surface, drawn from its kind's ranges."""
    bumps, holes = KINDS[road_type].wear
    return float(rng.uniform(*bumps)), float(rng.uniform(*holes))


def lay_out(network, road_type: str) -> None:
    """Make every road of ``network`` a trail of ``road_type``: one lane, slow, no sidewalk.

    The roads keep their paths; only their cross-sections change.  Drawn from a generator of its own, so the rest of the world is as it was.
    """
    kind = KINDS[road_type]
    rng = np.random.default_rng([int(network.total_length() * 10.0) & 0x7FFFFFFF, len(network.edges), 8807])
    lane_width = float(rng.uniform(*kind.lane_width))
    for key in sorted(network.edges):
        edge = network.edges[key]
        spec = edge.spec
        lo, hi = kind.speed_mph
        edge.spec = replace(
            spec,
            road_class="rural",
            lanes=1,
            # Traffic keeps to one direction, the drive's own: in one shared lane nobody can pass
            # anyone coming the other way, and they would stand nose to nose.  (No sign says so:
            # a trail has no junctions, where those stand.)
            one_way=True,
            lane_width=lane_width,
            shoulder=float(rng.uniform(*kind.shoulder)),
            embankment=min(spec.embankment, float(rng.uniform(0.0, 0.12))),
            cross_pitch=math.radians(float(rng.uniform(1.5, 3.0))),
            ditch_depth=min(spec.ditch_depth, 0.4),
            speed_mph=int(rng.integers(lo // 5, hi // 5 + 1)) * 5,
            sidewalk=0.0,
        )


def track_colour(road_type: str, ground_col) -> list:
    kind = KINDS[road_type]
    t = kind.ground_mix
    return [float(a) * (1.0 - t) + float(b) * t for a, b in zip(kind.track, ground_col[:3])] + [1.0]


def track_offsets(spec) -> np.ndarray:
    """The middle of each wheel track across a road, two to a lane, from right to left [m].

    A car's track apart, about the middle of each lane, where the driving line runs.
    """
    half = spec.half_road
    centres = -half + (np.arange(spec.lanes) + 0.5) * spec.lane_width
    return np.sort(np.concatenate([centres - TRACK_HALF, centres + TRACK_HALF]))


def relief_colour(road_type: str, ground_col, spec):
    """The colour of a pothole or bump at an offset: the track's in a track, the ground's elsewhere."""
    track = track_colour(road_type, ground_col)
    centres = track_offsets(spec)
    ground = list(ground_col[:3]) + [1.0]
    return lambda offset: track if np.min(np.abs(centres - offset)) < 0.35 else ground


def _strip(surface, holes, stations, offsets, alpha, colour, lift) -> np.ndarray:
    """Quads over ``stations`` x ``offsets`` (both per point, ``(n, m)``) on the road's surface.

    They rise and fall over its bumps; ``holes`` (cells of the road's grid) are left out, and
    drawn whole in the track's colour or the ground's (``relief_colour``).
    """
    ss = np.broadcast_to(stations[:, None], offsets.shape)
    pts = surface.points(ss, offsets, lift)
    pts[..., 1] += surface.b.surface.feature_heights(ss, offsets)[0]
    keep = (alpha[:-1, :-1] + alpha[1:, :-1] + alpha[:-1, 1:] + alpha[1:, 1:]) > 0.02
    if holes is not None:
        i, j = surface.cell(0.5 * (ss[:-1, :-1] + ss[1:, 1:]), 0.5 * (offsets[:-1, :-1] + offsets[1:, 1:]))
        keep &= ~holes[i, j]
    rgba = np.concatenate([np.broadcast_to(np.asarray(colour[:3], dtype=float), alpha.shape + (3,)),
                           alpha[..., None]], axis=-1)
    i, j = np.where(keep)
    a, b, c, d = pts[i, j], pts[i, j + 1], pts[i + 1, j], pts[i + 1, j + 1]
    ca, cb, cc, cd = rgba[i, j], rgba[i, j + 1], rgba[i + 1, j], rgba[i + 1, j + 1]
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    col = np.stack([ca, cb, cc, cc, cb, cd], axis=1).reshape(-1, 4)
    return np.hstack([pos, col])


def _ramp(u, points, values):
    return np.interp(u, points, values, left=0.0, right=0.0)


def tread_mesh(b, grid, road_type: str, ground_col, seed: int) -> np.ndarray:
    """The wheel tracks of one trail and the worn ground about them: ``x y z r g b a``.

    Alpha is how much of the ground is covered, as in a paved road's ragged edges; the worn
    ground is on the second noise pattern (alpha 2 and over), the tracks on the first, so
    that ``wetroad.py`` can tell the tracks (where water stands) from the rest.
    """
    from .surface_marks import _Surface

    kind = KINDS[road_type]
    spec = b.edge.spec
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 6143])
    from .build import _relief_cells

    surface = _Surface(b, grid)
    holes = None
    potholes = [f for f in (b.features or ()) if f.get("kind") == "pothole"]
    if potholes:
        holes = np.zeros((len(grid.s), len(grid.offsets)), dtype=bool)
        for i, j in _relief_cells(b.surface, potholes, grid.s, grid.offsets):
            holes[i, j] = True
    rows = np.unique(np.append(np.arange(0, len(grid.s), ROWS), len(grid.s) - 1))
    stations = grid.s[rows]
    if len(stations) < 2:
        return np.zeros((0, 7))
    fade = np.clip(np.minimum(stations - stations[0], stations[-1] - stations) / END_FADE, 0.0, 1.0)
    track_rgb = track_colour(road_type, ground_col)
    worn_rgb = [float(a) * 0.55 + float(c) * 0.45 for a, c in zip(track_rgb[:3], ground_col[:3])]
    parts = []

    # The worn ground: patchy over the whole trail, thinning out past its lanes.
    half = spec.half_road
    edge = half + 0.15 + 0.5 * wander(rng, stations, 17.0)
    u = np.linspace(-1.0, 1.0, 2 * int(math.ceil((half + 0.7) / 0.25)) + 1)
    offsets = u[None, :] * (edge[:, None] + 0.15)
    bare = kind.worn * (0.55 + 0.9 * wander(rng, stations, 29.0))[:, None]
    profile = np.clip((edge[:, None] + 0.15 - np.abs(offsets)) / 0.75, 0.0, 1.0)
    alpha = np.clip(bare * profile, 0.0, 1.0) * fade[:, None]
    if alpha.max() > 0.02:
        parts.append(_strip(surface, holes, stations, offsets, alpha + CHANNEL_B, worn_rgb, WORN_LIFT))

    # The wheel tracks: wandering a little across, wider and narrower, here and there grown over.
    half_track = int(math.ceil(1.6 * 0.5 * TRACK_WIDTH[1] / TRACK_STEP))
    u = np.arange(-half_track, half_track + 1) * TRACK_STEP
    # Both wheels of a car follow one line: the tracks wander across together, each a little on its own.
    together = 0.14 * (wander(rng, stations, 23.0) - 0.5)
    for centre in track_offsets(spec):
        drift = together + 0.04 * (wander(rng, stations, 6.0) - 0.5)
        width = TRACK_WIDTH[0] + (TRACK_WIDTH[1] - TRACK_WIDTH[0]) * wander(rng, stations, 19.0)
        cover = np.clip(0.55 + 0.9 * wander(rng, stations, 31.0), 0.0, 1.0)
        hw = 0.5 * width[:, None]
        offsets = centre + drift[:, None] + u[None, :]
        # Whole in the middle, fraying out to nothing a little past the track's half-width.
        a = np.clip((1.5 * hw - np.abs(u[None, :])) / (0.95 * hw), 0.0, 1.0)
        a = a * cover[:, None] * fade[:, None]
        if a.max() > 0.02:
            parts.append(_strip(surface, holes, stations, offsets, a, track_rgb, TRACK_LIFT))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


__all__ = ["KINDS", "TRAIL_TEMPLATES", "TRAIL_TYPES", "TrailKind", "is_trail", "lay_out", "relief_colour", "track_colour",
           "track_offsets", "tread_mesh", "wear"]
