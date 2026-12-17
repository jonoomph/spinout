"""How each road is painted, and how its edges meet the ground.

Every road gets a :class:`Look`, fixed by the world's roads and its own id:

* which lines it has: all of them, the centre (or lane) lines only, the edge
  lines only, or none at all (gravel roads never have any);
* how the centre of a two-way road is marked: one solid yellow line, a double
  yellow, a dashed yellow, or solid on one side and dashed on the other.  On a
  two-lane country road this changes along the road, as passing zones do:
  double yellow on bends and near junctions, often dashed on the straights.  A
  centre turn lane is bounded by a solid and a dashed line on each side;
* how worn the paint is, from bright and new to nearly gone, changing along
  the road, line to line and dash to dash, with the odd stretch re-striped;
* what the shoulder is made of (paved, gravel, dirt, or the old mix), and how
  ragged its edges are: the pavement crumbling into the shoulder, gravel
  spilling onto the grass and grass growing back over the gravel, wavy and
  mixed rather than ruled straight.

Wear is carried in each vertex's alpha and drawn by the road shader (its
``paint_mode``): for paint, 1 is a whole line and less is paint worn thinner
and scuffed through in patches; for the edges, alpha is how much of the ground
there is covered, and the shader breaks it up with noise into a ragged,
speckled boundary.  An edge band whose alpha is 2 or more (less 2) uses a
second noise pattern, so two bands over one spot do not fray in step.

None of it changes how a road drives.  Scenario tracks and the hand-made test
worlds keep plain new lines and clean edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import plan as cfg

# Fresh paint, as it looks on screen; it dulls towards the second colour as it ages.
WHITE = (0.97, 0.97, 0.95)
WHITE_OLD = (0.80, 0.80, 0.76)
YELLOW = (0.99, 0.78, 0.10)
YELLOW_OLD = (0.82, 0.73, 0.45)
DOUBLE_GAP = 0.10          # m between the two lines of a double yellow
SHARP_BEND = 90.0          # m: a bend tighter than this within SIGHT of a place is no place to pass
SIGHT = 30.0               # m
MIN_PASSING = 100.0        # m: the shortest passing zone
GRAVEL = (0.60, 0.57, 0.52)
DIRT = (0.46, 0.38, 0.29)
CHANNEL_B = 2.0            # added to an edge band's alpha: the second noise pattern

LAYOUTS = ("full", "centre", "edges", "none")
CENTRES = ("solid", "double", "dashed", "solid_dashed", "dashed_solid")
SHOULDERS = ("paved", "gravel", "dirt", "mixed")
# How worn: (name, lowest, highest) condition.
CONDITIONS = (("new", 0.97, 1.0), ("good", 0.80, 0.92), ("faded", 0.58, 0.74),
              ("worn", 0.40, 0.55), ("ghost", 0.16, 0.32))


@dataclass(frozen=True)
class Look:
    """How one road is painted and edged.

      layout: which lines are painted (see ``LAYOUTS``)
      centre: how a two-way road's centre is marked where it is not zoned
      zoned: the centre changes along the road with the passing zones
      condition: the paint's state, 1 new to 0 gone, on average
      spread: how much the condition wanders along the road
      restripe: ``(from, to)`` stations painted again recently, or None
      width: width of a line [m]
      shoulder: what the shoulder is made of (see ``SHOULDERS``)
      ragged: how untidy the edges are, 0 clean to 1 overgrown
      plain: drawn as a new road with clean edges (tracks and test worlds)
    """

    layout: str = "full"
    centre: str = "solid"
    zoned: bool = False
    condition: float = 1.0
    spread: float = 0.0
    restripe: Optional[Tuple[float, float]] = None
    width: float = cfg.LINE_WIDTH
    shoulder: str = "mixed"
    ragged: float = 0.0
    plain: bool = False


PLAIN = Look(plain=True)
# Set by the review page to show one look on every road: a Look, or a function of the BuiltEdge.
OVERRIDE = None


def _pick(rng, table):
    names, weights = zip(*table)
    return names[int(rng.choice(len(names), p=np.asarray(weights) / np.sum(weights)))]


def _condition(rng, table) -> Tuple[str, float]:
    name = _pick(rng, table)
    lo, hi = next((lo, hi) for n, lo, hi in CONDITIONS if n == name)
    return name, float(rng.uniform(lo, hi))


# Per road class: layouts, centre styles, conditions and shoulders, with their weights.
# Most roads have paint plainly there (new, good or a little faded), some heavily worn; how
# many have none, or paint all but gone, goes by their lanes (BARE_BY_LANES), not these.
_VISIBLE = (("new", 0.25), ("good", 0.27), ("faded", 0.18), ("worn", 0.20))
_TABLES = {
    "highway": dict(layout=(("full", 1.0),), centre=(("double", 0.6), ("solid", 0.4)),
                    condition=(("new", 0.30), ("good", 0.35), ("faded", 0.17), ("worn", 0.15), ("ghost", 0.03)),
                    shoulder=(("paved", 0.8), ("gravel", 0.2)), width=(0.14, 0.20)),
    "ramp": dict(layout=(("full", 1.0),), centre=(("solid", 1.0),),
                 condition=(("new", 0.30), ("good", 0.35), ("faded", 0.17), ("worn", 0.15), ("ghost", 0.03)),
                 shoulder=(("paved", 0.75), ("gravel", 0.25)), width=(0.14, 0.20)),
    "arterial": dict(layout=(("full", 0.80), ("centre", 0.14), ("edges", 0.02), ("none", 0.04)),
                     centre=(("double", 0.65), ("solid", 0.35)),
                     condition=_VISIBLE + (("ghost", 0.06),),
                     shoulder=(("paved", 0.5), ("gravel", 0.3), ("mixed", 0.2)), width=(0.11, 0.16)),
    "rural": dict(layout=(("full", 0.55), ("centre", 0.30), ("edges", 0.10), ("none", 0.05)),
                  centre=(("double", 0.45), ("solid", 0.2), ("dashed", 0.35)),
                  condition=_VISIBLE + (("ghost", 0.05),),
                  shoulder=(("paved", 0.2), ("gravel", 0.35), ("dirt", 0.2), ("mixed", 0.25)), width=(0.10, 0.13)),
    "street": dict(layout=(("full", 0.40), ("centre", 0.54), ("none", 0.06)),
                   centre=(("double", 0.5), ("solid", 0.2), ("dashed", 0.3)),
                   condition=_VISIBLE + (("ghost", 0.05),),
                   shoulder=(("paved", 0.4), ("gravel", 0.3), ("dirt", 0.3)), width=(0.10, 0.15)),
}


#: The share of roads of so many lanes with no paint, or paint all but gone (half each); none
#: at all of four lanes or more, and no highway or ramp.
BARE_BY_LANES = {1: 0.10, 2: 0.10, 3: 0.01}
#: An unpainted world (gravel) leaves roads this many lanes or fewer bare; wider ones keep
#: their paint, as a road that wide is striped whatever it is made of.
UNPAINTED_LANES = 2


def _without(table, bare: str):
    return tuple((name, weight) for name, weight in table if name != bare)


def choose_look(b, seed: int, *, town: bool = False, unpainted: bool = False) -> Look:
    """The look of road ``b`` in a world whose roads give ``seed``.  Same roads, same looks.

    How likely a road is to have no paint, or paint all but gone, goes by its lanes (see
    :data:`BARE_BY_LANES`); ``unpainted`` leaves bare only roads of :data:`UNPAINTED_LANES`
    lanes or fewer.
    """
    spec = b.edge.spec
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 7717])
    table = _TABLES.get(spec.road_class, _TABLES["rural"])
    layout = _pick(rng, _without(table["layout"], "none"))
    centre = _pick(rng, table["centre"])
    zoned = spec.road_class == "rural" and spec.lanes == 2 and not spec.one_way
    name, condition = _condition(rng, _without(table["condition"], "ghost"))
    # Bare, or nearly: from a stream of its own, so the rest of the look is the same either way.
    bare = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 7718])
    if spec.road_class not in ("highway", "ramp") and bare.random() < BARE_BY_LANES.get(int(spec.lanes), 0.0):
        if bare.random() < 0.5:
            layout = "none"
        else:
            lo, hi = next((lo, hi) for n, lo, hi in CONDITIONS if n == "ghost")
            name, condition = "ghost", float(bare.uniform(lo, hi))
    if unpainted and spec.lanes <= UNPAINTED_LANES:
        layout = "none"
    spread = {"new": 0.02, "good": 0.06, "faded": 0.10, "worn": 0.12, "ghost": 0.08}[name]
    restripe = None
    if condition < 0.75 and rng.random() < 0.3 and b.edge.length > 120.0:
        length = float(rng.uniform(60.0, min(450.0, 0.7 * b.edge.length)))
        start = float(rng.uniform(0.0, b.edge.length - length))
        restripe = (start, start + length)
    shoulder = "mixed" if town else _pick(rng, table["shoulder"])
    # Roads with old paint tend to have untidy edges, but not always.
    ragged = float(np.clip(rng.uniform(0.2, 0.9) + 0.35 * (0.7 - condition), 0.05, 1.0))
    return Look(layout=layout, centre=centre, zoned=zoned, condition=condition, spread=spread, restripe=restripe,
                width=float(rng.uniform(*table["width"])), shoulder=shoulder, ragged=ragged)


def looks(built, seed: Optional[int] = None, *, unpainted: bool = False) -> Dict[int, Look]:
    """Every road's look, by edge id."""
    from .roadworks import network_seed

    network = built.network
    plain = network.template.startswith("track") or getattr(network, "drive", None) is not None
    seed = network_seed(network) if seed is None else int(seed)
    out = {}
    for edge_id, b in built.edges.items():
        if OVERRIDE is not None:
            out[edge_id] = OVERRIDE(b) if callable(OVERRIDE) else OVERRIDE
        elif plain:
            out[edge_id] = replace(PLAIN, layout="none" if unpainted else "full")
        else:
            out[edge_id] = choose_look(b, seed, town=network.template == "town", unpainted=unpainted)
    return out


# ---------------------------------------------------------------------------
# Smooth randomness along a road


def wander(rng, s: np.ndarray, scale: float) -> np.ndarray:
    """A smooth random curve in ``[0, 1]`` over stations ``s``, changing every ``scale`` metres or so."""
    s = np.asarray(s, dtype=float)
    if not len(s):
        return s
    lo = float(s.min()) - scale
    knots = rng.random(int((float(s.max()) - lo) / scale) + 3)
    x = (s - lo) / scale
    i = np.clip(x.astype(int), 0, len(knots) - 2)
    f = x - i
    f = f * f * (3.0 - 2.0 * f)
    return knots[i] * (1.0 - f) + knots[i + 1] * f


def _hash(k: np.ndarray, salt: int) -> np.ndarray:
    """A fixed random number in ``[0, 1)`` for each integer ``k``."""
    k = np.asarray(k, dtype=np.int64)
    x = (k * 2654435761 + salt * 40503) & 0xFFFFFFFF
    x = (x ^ (x >> 15)) * 2246822519 & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 3266489917 & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) / float(0x1000000)


def condition_along(look: Look, rng, s: np.ndarray) -> np.ndarray:
    """The paint's condition at each station: the road's own, wandering, new where it was re-striped."""
    s = np.asarray(s, dtype=float)
    c = look.condition + look.spread * (2.0 * wander(rng, s, 70.0) - 1.0) + 0.5 * look.spread * (2.0 * wander(rng, s, 17.0) - 1.0)
    if look.restripe is not None:
        a, z = look.restripe
        inside = np.clip(np.minimum(s - a, z - s) / 3.0, 0.0, 1.0)
        c = c + (0.985 - c) * inside
    return np.clip(c, 0.05, 1.0)


def paint_colour(yellow: bool, condition: np.ndarray) -> np.ndarray:
    """``(n, 3)`` colour of paint in each condition: new is bright, old pale and dull."""
    new, old = (YELLOW, YELLOW_OLD) if yellow else (WHITE, WHITE_OLD)
    age = np.clip((1.0 - np.asarray(condition, dtype=float)) / 0.6, 0.0, 1.0)[:, None]
    return np.asarray(new)[None, :] * (1.0 - age) + np.asarray(old)[None, :] * age


# ---------------------------------------------------------------------------
# Painted lines


@dataclass
class Stroke:
    """One painted line: ``offset`` across the road, dashed or not, its colour and which gaps apply."""

    offset: float
    yellow: bool
    dashed: bool
    gaps: str
    width: float
    salt: int
    # Where along the road it is painted at all (None: everywhere).
    where: Optional[np.ndarray] = None


def _centre_zones(b, look: Look, rng, stations: np.ndarray) -> np.ndarray:
    """The centre style at each station of a two-lane road with passing zones."""
    edge = b.edge
    styles = np.full(len(stations), "double", dtype=object)
    if not look.zoned:
        styles[:] = look.centre
        return styles
    # How sharply the road bends within sight of each station.
    probe = np.arange(0.0, edge.length + 1.0, 5.0)
    heading = np.unwrap(np.array([math.atan2(*edge.direction_at(float(s))[::-1]) for s in probe]))
    bend = np.abs(np.gradient(heading, probe))
    window = int(round(SIGHT / 5.0))
    sight = np.array([bend[max(0, k - window):k + window + 1].max() for k in range(len(bend))])
    curvy = np.interp(stations, probe, sight) > 1.0 / SHARP_BEND
    # Zones of a few hundred metres, each its own marking.
    edges_at = np.concatenate(([0.0], np.cumsum(rng.uniform(120.0, 420.0, int(edge.length / 120.0) + 2))))
    zone = np.searchsorted(edges_at, stations, side="right") - 1
    pick = np.array(["dashed", "dashed", "solid_dashed", "dashed_solid", "double", "double", "solid"], dtype=object)
    choice = pick[(_hash(np.arange(len(edges_at)), int(edge.id) + 11) * len(pick)).astype(int)]
    styles[:] = choice[np.clip(zone, 0, len(choice) - 1)]
    # No passing on bends, nor within sight of either end (where junctions are).
    near_end = (stations < 60.0) | (stations > edge.length - 60.0)
    styles[curvy | near_end] = "double"
    # A passing zone too short to pass in is not marked as one.
    passing = styles != "double"
    idx = np.where(passing)[0]
    for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else ():
        if stations[run[-1]] - stations[run[0]] < MIN_PASSING:
            styles[run] = "double"
    return styles


def strokes(b, look: Look, rng, stations: np.ndarray) -> List[Stroke]:
    """The lines painted on road ``b``, by its look."""
    from .mesh import edge_lines

    spec = b.edge.spec
    out: List[Stroke] = []
    if look.layout == "none":
        return out
    w = look.width
    centre_lane = not spec.one_way and spec.lanes % 2 == 1 and spec.lanes >= 3
    mid_lo = -spec.half_road + (spec.lanes // 2) * spec.lane_width
    styles = None
    for k, (off, colour, dashed, gap_key) in enumerate(edge_lines(spec)):
        edge = gap_key in ("left", "right")
        if edge and look.layout == "centre":
            continue
        if not edge and look.layout == "edges":
            continue
        yellow = colour is cfg.YELLOW_COL or tuple(colour[:3]) == tuple(cfg.YELLOW_COL[:3])
        if not yellow or edge:
            out.append(Stroke(off, yellow, dashed, gap_key, w, k))
            continue
        if centre_lane:
            # A centre turn lane: solid on the outside, dashed towards the turn lane.
            inward = 1.0 if abs(off - mid_lo) < 1e-3 else -1.0
            half = 0.5 * (DOUBLE_GAP + w)
            out.append(Stroke(off - inward * half, True, False, gap_key, w, 10 * k + 1))
            out.append(Stroke(off + inward * half, True, True, gap_key, w, 10 * k + 2))
            continue
        if styles is None:
            styles = _centre_zones(b, look, rng, stations)
        half = 0.5 * (DOUBLE_GAP + w)
        # The line nearer the right-hand (negative offset) side governs traffic on that side.
        for name, at, solid_in, dashed_in in (
            ("single", off, ("solid",), ("dashed",)),
            ("low", off - half, ("double", "solid_dashed"), ("dashed_solid",)),
            ("high", off + half, ("double", "dashed_solid"), ("solid_dashed",)),
        ):
            solid = np.isin(styles, solid_in)
            dash = np.isin(styles, dashed_in)
            salt = 10 * k + len(name)
            if solid.any():
                out.append(Stroke(at, True, False, gap_key, w, salt, solid))
            if dash.any():
                out.append(Stroke(at, True, True, gap_key, w, salt + 5, dash))
    return out


def line_mesh(b, grid, look: Look, seed: int) -> np.ndarray:
    """Painted lines of one road: ``x y z r g b a`` triangles, alpha the paint's condition."""
    from .surface_marks import grid_points

    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 3371])
    period = cfg.DASH_LENGTH + cfg.GAP_LENGTH
    lo, hi = float(grid.s[0]), float(grid.s[-1])
    # Stations: the road's own cross-sections, and the ends of every dash, so dashes are their true length.
    first = math.floor(lo / period) * period
    starts = np.arange(first, hi + period, period)
    cuts = np.concatenate((starts, starts + cfg.DASH_LENGTH))
    stations = np.unique(np.concatenate((grid.s, cuts[(cuts > lo) & (cuts < hi)])))
    base = condition_along(look, rng, stations)
    parts = []
    for stroke in strokes(b, look, rng, stations):
        mid = 0.5 * (stations[:-1] + stations[1:])
        on = np.ones(len(mid), dtype=bool)
        if stroke.where is not None:
            on &= stroke.where[:-1] & stroke.where[1:]
        if stroke.dashed:
            on &= (mid % period) < cfg.DASH_LENGTH
        for g0, g1, style in b.line_gaps.get(stroke.gaps, ()):
            inside = (mid >= g0) & (mid <= g1)
            if style == "dotted":
                on = np.where(inside, (mid % 4.0) < 1.2, on)
            else:
                on &= ~inside
        if not on.any():
            continue
        # Each line wears a little differently, and so does each dash.
        c = base + 0.05 * (2.0 * _hash(np.array([stroke.salt]), int(b.edge.id))[0] - 1.0) * (1.0 - look.condition)
        if stroke.dashed:
            dash = np.floor(stations / period).astype(np.int64)
            c = c + 0.14 * (2.0 * _hash(dash, stroke.salt + 97) - 1.0) * (1.0 - c)
        c = np.clip(c, 0.05, 1.0)
        colour = paint_colour(stroke.yellow, c)
        half = 0.5 * stroke.width
        o_left = np.full(len(stations), stroke.offset - half)
        o_right = np.full(len(stations), stroke.offset + half)
        left = grid_points(grid, stations, o_left, cfg.LINE_EPS)
        right = grid_points(grid, stations, o_right, cfg.LINE_EPS)
        if b.features:
            lift, _ = b.surface.feature_heights(np.column_stack([stations, stations]), np.column_stack([o_left, o_right]))
            left[:, 1] += lift[:, 0]
            right[:, 1] += lift[:, 1]
        rgba = np.column_stack([colour, c])
        i = np.where(on)[0]
        parts.append(_strip(left, right, rgba, rgba, i))
    return np.vstack(parts) if parts else np.zeros((0, 7))


def _strip(left, right, rgba_left, rgba_right, i) -> np.ndarray:
    """Quads ``i`` of a strip between two rows of points, each vertex its own colour."""
    a, b, c, d = left[i], right[i], left[i + 1], right[i + 1]
    ca, cb, cc, cd = rgba_left[i], rgba_right[i], rgba_left[i + 1], rgba_right[i + 1]
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    col = np.stack([ca, cb, cc, cc, cb, cd], axis=1).reshape(-1, 4)
    return np.hstack([pos, col])


def junction_condition(junction_id: int, seed: int) -> float:
    """How worn a junction's stop lines and crosswalks are."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(junction_id), 5501])
    return _condition(rng, (("new", 0.2), ("good", 0.35), ("faded", 0.27), ("worn", 0.14), ("ghost", 0.04)))[1]


# ---------------------------------------------------------------------------
# Shoulders and their edges


def _mix(a, b, t):
    return tuple(float(x) * (1.0 - t) + float(y) * t for x, y in zip(a[:3], b[:3]))


def shoulder_colour(look: Look, road_col, skirt_col):
    """The colour of a road's shoulder: its own material, a little of the ground about it."""
    if look.shoulder == "paved":
        rgb = tuple(0.96 * float(c) for c in road_col[:3])
    elif look.shoulder == "gravel":
        rgb = _mix(GRAVEL, skirt_col, 0.18)
    elif look.shoulder == "dirt":
        rgb = _mix(DIRT, skirt_col, 0.30)
    else:
        rgb = _mix(road_col, skirt_col, 0.5)
    return [*rgb, 1.0]


def _band(surface, ground, stations, offsets, alpha, colour, lift, *, second: bool = False, beyond: float = np.inf) -> np.ndarray:
    """A strip over ``stations`` x ``offsets`` (``alpha`` per point, 0 to 1) lying on the road's surface.

    Past ``beyond`` (outwards) it lies on the ground where that is higher than
    the road's own verge; ``second`` puts the strip on the second noise pattern.
    """
    ss, oo = np.meshgrid(stations, offsets, indexing="ij")
    pts = surface.points(ss, oo, lift)
    if ground is not None:
        out = np.abs(oo) > beyond
        pts[..., 1] = np.where(out, np.maximum(pts[..., 1], ground(pts[..., 0], pts[..., 2]) + lift), pts[..., 1])
    keep = (alpha[:-1, :-1] + alpha[1:, :-1] + alpha[:-1, 1:] + alpha[1:, 1:]) > 0.02
    keep &= surface.clear(0.5 * (ss[:-1, :-1] + ss[1:, 1:]), 0.5 * (oo[:-1, :-1] + oo[1:, 1:]))
    # Every vertex of a strip on the second pattern is lifted by CHANNEL_B, the empty ones too,
    # or the alpha would not interpolate across a triangle.
    alpha = alpha + (CHANNEL_B if second else 0.0)
    rgba = np.concatenate([np.broadcast_to(np.asarray(colour[:3], dtype=float), alpha.shape + (3,)), alpha[..., None]], axis=-1)
    i, j = np.where(keep)
    a, b, c, d = pts[i, j], pts[i, j + 1], pts[i + 1, j], pts[i + 1, j + 1]
    ca, cb, cc, cd = rgba[i, j], rgba[i, j + 1], rgba[i + 1, j], rgba[i + 1, j + 1]
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    col = np.stack([ca, cb, cc, cc, cb, cd], axis=1).reshape(-1, 4)
    return np.hstack([pos, col])


def _ramp(o, at0, a0, at1, a1):
    """Alpha going from ``a0`` at ``at0`` to ``a1`` at ``at1`` (per station), zero outside."""
    lo, hi = np.minimum(at0, at1), np.maximum(at0, at1)
    f = np.clip((o - at0) / np.where(np.abs(at1 - at0) < 1e-6, 1e-6, at1 - at0), 0.0, 1.0)
    out = a0 + (a1 - a0) * f
    return np.where((o >= lo - 1e-6) & (o <= hi + 1e-6), out, 0.0)


EDGE_LIFT = 0.008
EDGE_STEP = 0.3           # m between samples across an edge band (the shader frays it finer)
EDGE_ROWS = 2             # every so many of the road's cross-sections along it


def edge_mesh(built, b, grid, look: Look, road_col, skirt_col, seed: int, terrain=None, cuts=None, limits=None) -> np.ndarray:
    """The ragged edges of one road's pavement and shoulder: ``x y z r g b a``, alpha how much is covered.

    Per side: the pavement crumbling out into a gravel or dirt shoulder, the
    shoulder biting back into it, the shoulder's material spilling onto the
    verge, the ground growing back over the shoulder, and here and there a
    patch of bare earth where cars pull off.  Left out on bridges and in
    tunnels, where a junction's corners or a ramp's point take over, beside a
    sidewalk, and on tracks and test worlds.
    """
    from .surface_marks import _Surface

    if look.plain:
        return np.zeros((0, 7))
    spec = b.edge.spec
    e, h = spec.half_road, spec.half_width
    shoulder = h - e
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 9203])
    surface = _Surface(b, grid, limits)
    rows = np.unique(np.append(np.arange(0, len(grid.s), EDGE_ROWS), len(grid.s) - 1))
    stations = grid.s[rows]
    # Fade everything out towards the ends, a span, and wherever the edge is cut.
    fade = np.clip(np.minimum(stations - stations[0], stations[-1] - stations) / 6.0, 0.0, 1.0)
    span = grid.span > 0
    if span.any():
        near = np.convolve(span.astype(float), np.ones(15), mode="same") > 0
        fade = np.where(near[rows], 0.0, fade)
    ground = None
    if terrain is not None:
        from .mesh import _ground_at

        ground = lambda x, z: _ground_at(terrain, x, z)  # noqa: E731
    offsets = np.abs(grid.offsets)

    def across(lo, hi):
        """Samples across a band from ``lo`` to ``hi`` (outwards), with the road's own creases in it."""
        lo, hi = float(np.min(lo)), float(np.max(hi))
        inner = np.concatenate((np.arange(lo, hi, EDGE_STEP), [e, h], offsets[(offsets > lo) & (offsets < hi)]))
        return np.unique(np.concatenate(([lo, hi], inner[(inner >= lo) & (inner <= hi)])))

    shoulder_rgb = shoulder_colour(look, road_col, skirt_col)
    dirt_rgb = _mix(DIRT, skirt_col, 0.35)
    rag = look.ragged
    parts = []

    def band(side, lo, hi, alpha_of, colour, **kw):
        u = across(lo, hi)[None, :]
        alpha = alpha_of(u)
        if alpha.max() > 0.02:
            parts.append(_band(surface, ground, stations, side * u[0], alpha, colour, kw.pop("lift", EDGE_LIFT), beyond=h, **kw))

    for side in (1.0, -1.0):
        if spec.sidewalk > 0.0 and spec.sidewalk_side in (0, int(side)):
            continue
        side_fade = fade.copy()
        for lo, hi in (cuts or {}).get(side, ()):
            gap = np.maximum(lo - stations, stations - hi)       # < 0 inside the cut
            side_fade = np.minimum(side_fade, np.clip(gap / 5.0, 0.0, 1.0))
        limit = (limits or {}).get(side)
        if limit is not None:
            squeezed = np.isfinite(limit) & (limit < h + 2.5)
            near = np.convolve(squeezed.astype(float), np.ones(21), mode="same") > 0
            side_fade = np.where(near[rows], 0.0, side_fade)
        if not (side_fade > 0.0).any():
            continue
        w = [wander(rng, stations, scale)[:, None] for scale in (9.0, 23.0, 41.0, 13.0, 31.0)]
        f = side_fade[:, None]
        crumbly = look.shoulder != "paved" or shoulder < 0.12
        if crumbly:
            # The pavement's edge crumbling outwards...
            out = e + (0.08 + 0.45 * w[0]) * (0.4 + 0.6 * rag)
            if shoulder >= 0.12:
                out = np.minimum(out, h - 0.05)
            band(side, e - 0.02, out, lambda u: _ramp(u, e - 0.02, 1.0, out, 0.0) * f, road_col)
            # ...and the shoulder (or the ground, where there is none) eating into it.
            into = e - (0.08 + 0.25 * w[1]) * (0.4 + 0.6 * rag)
            bite = (0.2 + 0.45 * w[2]) * rag
            colour = shoulder_rgb if shoulder >= 0.12 else skirt_col
            band(side, into, e, lambda u: _ramp(u, into, 0.0, e, bite) * f, colour, second=True)
        spill = h + (0.15 + 1.4 * w[3]) * (0.3 + 0.7 * rag)
        if shoulder >= 0.12 or not crumbly:
            # The shoulder's material spilling onto the verge.
            spill_rgb = shoulder_rgb if look.shoulder != "paved" else _mix(GRAVEL, dirt_rgb, 0.5)
            start = (0.55 if look.shoulder != "paved" else 0.35) + 0.35 * w[1]
            band(side, h - 0.02, spill, lambda u: _ramp(u, h - 0.02, start, spill, 0.0) * f, spill_rgb)
        # The ground growing back over the edge of the shoulder (or of the pavement), and
        # thinning out again over the spill.
        top = h if shoulder >= 0.12 else e
        if look.shoulder == "paved" and shoulder >= 0.12:
            creep = top - (0.05 + 0.3 * w[4]) * rag
            at_edge = (0.15 + 0.35 * w[2]) * rag
        else:
            creep = top - np.minimum((0.15 + 1.0 * w[4]) * (0.3 + 0.7 * rag), max(shoulder, 0.25) * 0.95)
            at_edge = 0.25 + 0.45 * rag * w[2]
        full = spill + 0.3
        band(side, creep, full + 0.6,
             lambda u: np.maximum.reduce([_ramp(u, creep, 0.0, top, at_edge), _ramp(u, top, at_edge, full, 1.0),
                                          _ramp(u, full, 1.0, full + 0.6, 0.0)]) * f,
             skirt_col, second=True)
        # Bare earth here and there, where cars pull off or water runs.
        spots = np.clip((wander(rng, stations, 11.0) - (0.86 - 0.12 * rag)) / 0.08, 0.0, 1.0)[:, None]
        if (spots > 0).any():
            peak = top + 0.35
            band(side, top - 0.6, top + 1.8,
                 lambda u: np.maximum(_ramp(u, top - 0.6, 0.0, peak, 0.9), _ramp(u, peak, 0.9, top + 1.8, 0.0)) * spots * f,
                 dirt_rgb, lift=EDGE_LIFT + 0.002)
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


__all__ = ["CONDITIONS", "LAYOUTS", "Look", "PLAIN", "choose_look", "condition_along", "edge_mesh",
           "junction_condition", "line_mesh", "looks", "paint_colour", "shoulder_colour", "strokes", "wander"]
