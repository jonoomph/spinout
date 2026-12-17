"""Snow on the roads of a snowy world: on them, in their tracks, and heaped beside them.

Where the ground is snow, every road gets a :class:`SnowRoad`: a kind, and how
much snow lies on it and how far the wheels have worn through it, both
changing along the road.  The kinds:

  plowed   a thin, grey, salted skin with the pavement showing through, and
           banks thrown up along both sides by the plow
  packed   driven hard and white, the tracks polished into it, low banks
  fresh    new snow over everything, tracks faint or not yet made, no banks
  bare     cleared and drying; snow left only at the edges and down the middle

Along any road there are stretches with more and with less: where it has
drifted, where the sun has cleared it, where nobody has driven yet.

The wheel tracks are wet: slush, shining even on a dry day, holding water when
it rains (``wetroad.py``); the snow itself is dry.  Lines and marks are under
the snow; it is drawn over them.  Snow takes grip away, by how much lies where
the wheels run (see :func:`SnowRoad.grip`).  A pothole the snow covers is
filled with it, level with the road (:func:`fill_holes`).  The banks are soft: a wheel that
runs into one rides partway up it, sinks through the rest, slips on it and is
held back by the snow it ploughs (see :meth:`SnowRoad.bank_at`), so a car that
drifts into a bank is slowed and pulled round into it.  No bank lies on another
road: not across a ramp where it runs beside the highway, nor at a junction.

Some snowy worlds (``FROZEN_SHARE``) are frozen as well: the bridges are glazed
with ice from end to end (they freeze first, with cold air under them too),
sheets of it lie across the road where meltwater ran and froze again, and here
and there a packed road's tracks are polished to ice.  Ice is glassy to look at,
a mirror seen along the road, and has hardly any grip at all.

The same roads always get the same snow, and nothing else drawn for the
world is disturbed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..fast import interp
from . import plan as cfg
from .paint import CHANNEL_B, wander
from .trails import track_offsets

# How often each kind is drawn for a road.
KINDS = (("plowed", 0.40), ("packed", 0.33), ("fresh", 0.12), ("bare", 0.15))
# Set by a review page to give every road one kind.
OVERRIDE: Optional[str] = None
# Grip on each kind, as a share of dry asphalt's (a peak tyre friction of about 0.85), where it
# lies over the whole tyre.  From published figures: packed snow brakes at about 0.35 and holds
# about 0.38 sideways; new, soft snow 0.2 to 0.3; slush over pavement a little better than
# packed snow; ice about 0.1.
GRIP = {"plowed": 0.50, "packed": 0.42, "fresh": 0.30, "bare": 0.50}
ICE_GRIP = 0.14
SLUSH_GRIP = 0.7                # pavement where the snow is worn through: wet, as wet asphalt at best
FROZEN_SHARE = 0.2              # of snowy worlds that are frozen as well
SHEETS_KM = 2.5                 # sheets of ice a kilometre on a frozen road...
POLISHED_KM = 2.0               # ...and stretches of tracks polished to ice, on a packed or plowed one
BRIDGE_ICE_REACH = 4.0          # m of the road either side of a bridge iced with it
ICE_LIFT_OVER = 0.004           # m over the snow
ICE_FRAY = 0.5                  # m over which a sheet's edge frays into the road
# Ranges along a road, low to high: snow cover (0 none, 1 all), and how far the tracks are worn.
COVER = {"plowed": (0.15, 0.55), "packed": (0.7, 1.0), "fresh": (0.88, 1.0), "bare": (0.0, 0.25)}
WORN = {"plowed": (0.7, 1.0), "packed": (0.55, 0.95), "fresh": (0.25, 0.75), "bare": (0.8, 1.0)}
# How far worn tracks go down to the pavement: a plowed road's do, a packed road's are snow
# pressed hard and polished, more often than not.
EXPOSE = {"plowed": 0.95, "packed": 0.45, "fresh": 0.6, "bare": 0.95}
MIDDLE = {"plowed": 0.25, "packed": 0.1, "fresh": 0.0, "bare": 0.45}   # snow left down the middle
BANK = {"plowed": (0.30, 0.85), "packed": (0.12, 0.40), "fresh": (0.0, 0.0), "bare": (0.08, 0.45)}
WHITE = {"plowed": (0.80, 0.80, 0.81), "packed": (0.86, 0.87, 0.90), "fresh": (0.95, 0.96, 0.98),
         "bare": (0.88, 0.88, 0.90)}
SLUSH = (0.50, 0.49, 0.48)    # grey-brown, with grit and salt in it
BANK_DIRTY = (0.66, 0.64, 0.62)

ROWS = 3                       # every so many of the road's cross-sections along it
STEP_FINE, STEP = 0.12, 0.4   # m between samples across: in and by the tracks, and elsewhere
TRACK_HALF_WIDTH = 0.30        # m: half the width a tyre clears
SNOW_LIFT = cfg.LINE_EPS + 0.012   # m above the pavement: over the paint and the marks
SLUSH_LIFT = SNOW_LIFT + 0.002
# A wheel in a bank (see ``SnowRoad.bank_at``) rides up on this share of the bank's height, and
# no higher; the rest it sinks through, and ploughs (see ``BANK_DRAG`` in ``physics.py``).
BANK_SUPPORT = 0.35
BANK_SUPPORT_MAX = 0.22
BANK_ROWS = 2
BANK_ACROSS = 9


@dataclass
class SnowRoad:
    """The snow on one road, along it (``stations``)."""

    kind: str
    stations: np.ndarray
    cover: np.ndarray        # 0 to 1: how much of the road is under snow
    worn: np.ndarray         # 0 to 1: how far the tracks are worn through it
    bank: np.ndarray         # m: how high the banks are (each side its own)
    bank_left: np.ndarray
    drift: np.ndarray        # m: how the tracks wander across
    # m from the centreline to each bank's foot, and its width, right then left (as ``bank``).
    bank_start: Optional[np.ndarray] = None
    bank_width: Optional[np.ndarray] = None
    # Ice on it (only in a frozen world): ``(from, to, right, left)`` station and offset ranges.
    sheets: List[tuple] = field(default_factory=list)

    def at(self, s, values) -> np.ndarray:
        return np.interp(np.asarray(s, dtype=float), self.stations, values)

    def under_wheels(self, s) -> np.ndarray:
        """How much snow there is where the wheels run, 0 to 1."""
        return self.at(s, self.cover * (1.0 - 0.9 * EXPOSE[self.kind] * self.worn))

    def grip(self, s, road_grip: float, offset=None, ice: bool = True) -> np.ndarray:
        """Grip at stations ``s`` (and offsets, if given) on a road whose own (bare) grip is ``road_grip``.

        ``ice`` False leaves out the ice on it.
        """
        s = np.asarray(s, dtype=float)
        snow = self.under_wheels(s)
        under = min(GRIP[self.kind], road_grip)
        bare = min(SLUSH_GRIP, road_grip)
        mu = bare * (1.0 - snow) + under * snow
        if not ice or not self.sheets:
            return mu
        iced = self.iced(s, offset)
        return np.where(iced, min(ICE_GRIP, road_grip), mu)

    def bank_at(self, s: float, offset: float) -> Tuple[float, float]:
        """The bank at one point beside the road: ``(how high its snow stands, how high it
        holds a wheel up)``, in metres; ``(0, 0)`` where there is none.

        Snow in a bank is loose: a wheel sinks most of the way through it and ploughs it
        aside.  It rides up on the packed part, ``BANK_SUPPORT`` of its height and never
        more than ``BANK_SUPPORT_MAX``, rising and falling smoothly across it (the face
        the plow cut gives way under a wheel, though it is drawn steep).
        """
        if self.bank_start is None:
            return 0.0, 0.0
        i = 0 if offset < 0.0 else 1
        stations = self.stations
        start = float(interp(s, stations, self.bank_start[i]))
        width = float(interp(s, stations, self.bank_width[i]))
        u = (abs(offset) - start) / max(width, 1e-6)
        if u <= 0.0 or u >= 1.0:
            return 0.0, 0.0
        tall = float(interp(s, stations, self.bank_left if i else self.bank))
        if tall < 0.02:
            return 0.0, 0.0
        snow = tall * math.sin(math.pi * u ** 0.7) ** 0.8
        hold = min(BANK_SUPPORT * tall, BANK_SUPPORT_MAX) * math.sin(math.pi * u) ** 2
        return snow, hold

    def alpha(self, spec, s, offset, tracks: bool = False):
        """How thickly the snow covers the road at stations ``s`` and offsets ``offset`` (arrays of
        one shape): 0 none (the pavement shows), 1 all.  With ``tracks``, also how near each point
        is to a wheel track (1 in it, 0 clear of it)."""
        from .trails import track_offsets

        s, oo = np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(offset, dtype=float))
        cover, worn, drift = self.at(s, self.cover), self.at(s, self.worn), self.at(s, self.drift)
        near = np.zeros(oo.shape)
        for c in track_offsets(spec):
            d = np.abs(oo - (c + drift)) / TRACK_HALF_WIDTH
            near = np.maximum(near, np.clip(1.0 - d, 0.0, 1.0) ** 0.6)
        # Snow lies thicker towards the edges, where nothing drives and the plow leaves it.
        edge = np.clip((np.abs(oo) - (spec.half_road - 0.5)) / 0.9, 0.0, 1.0)
        # ...and down the middle of a two-way road, between the tracks of its two directions.
        middle = 0.0 if spec.one_way else np.clip(1.0 - np.abs(oo - drift) / 0.55, 0.0, 1.0) * MIDDLE[self.kind]
        alpha = np.clip(cover + 0.45 * edge * (0.4 + cover) + middle, 0.0, 1.0) * (1.0 - EXPOSE[self.kind] * worn * near)
        # Beyond the road the ground is snow anyway: the snow on it fades into it.
        alpha = alpha * np.clip((spec.half_width + 0.5 - np.abs(oo)) / 0.3, 0.0, 1.0)
        alpha = alpha * np.clip(np.minimum(s - self.stations[0], self.stations[-1] - s) / 2.0, 0.0, 1.0)
        return (alpha, near) if tracks else alpha

    def iced(self, s, offset=None) -> np.ndarray:
        """Whether there is ice at stations ``s`` (anywhere across, or at ``offset``)."""
        s = np.asarray(s, dtype=float)
        out = np.zeros(s.shape, dtype=bool)
        for s0, s1, o0, o1 in self.sheets:
            inside = (s >= s0) & (s <= s1)
            if offset is not None:
                o = np.asarray(offset, dtype=float)
                inside &= (o >= o0) & (o <= o1)
            out |= inside
        return out


class Snow(dict):
    """The snow on every road of a world, by edge id, and whether the world is frozen."""

    frozen: bool = False


def plan_snow(built, seed: int, frozen: Optional[bool] = None) -> Snow:
    """The snow on every road of a network, by edge id.  ``frozen`` left out, it is drawn."""
    from .mesh import _edge_cuts

    out = Snow()
    names, weights = zip(*KINDS)
    weights = np.asarray(weights) / np.sum(weights)
    # Roads of a world tend to be alike: one kind for most of them, some their own.
    world_rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 3307])
    usual = str(world_rng.choice(names, p=weights))
    out.frozen = bool(world_rng.random() < FROZEN_SHARE) if frozen is None else bool(frozen)
    for edge_id in sorted(built.edges):
        b = built.edges[edge_id]
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(edge_id), 3301])
        kind = usual if rng.random() < 0.7 else str(rng.choice(names, p=weights))
        kind = OVERRIDE or kind
        if b.edge.spec.road_class in ("highway", "ramp") and kind == "fresh":
            kind = "plowed"                   # the plows keep to the big roads first
        s = np.asarray(b.s, dtype=float)
        stations = np.linspace(0.0, float(s[-1]), max(2, int(math.ceil(float(s[-1]) / 2.0)) + 1))

        def ranged(table, scale):
            lo, hi = table[kind]
            return lo + (hi - lo) * wander(rng, stations, scale)

        cover = ranged(COVER, 60.0)
        # Stretches with more: drifts, shade.  And with less: sun, a gap in the trees.
        more = np.clip((wander(rng, stations, 35.0) - 0.78) / 0.12, 0.0, 1.0)
        less = np.clip((wander(rng, stations, 45.0) - 0.80) / 0.12, 0.0, 1.0)
        cover = np.clip(cover + 0.5 * more - 0.6 * less, 0.0, 1.0)
        worn = ranged(WORN, 40.0)
        if kind == "fresh":
            # The odd fresh road has no track at all yet.
            worn = worn * float(rng.random() > 0.12)
        lo, hi = BANK[kind]
        bank = [lo + (hi - lo) * wander(rng, stations, 25.0) * (0.75 + 0.5 * wander(rng, stations, 7.0))
                for _ in range(2)]
        # Gaps in the banks where a junction's corners are, over bridges and in tunnels.
        for i, side in enumerate((-1.0, 1.0)):
            for a, z in _edge_cuts(built, b).get(side, ()):
                gap = np.maximum(a - 3.0 - stations, stations - z - 3.0)
                bank[i] = bank[i] * np.clip(gap / 4.0, 0.0, 1.0)
        spans = [(sp.start_s, sp.end_s) for sp in b.edge.spans]
        for a, z in spans:
            gap = np.maximum(a - 4.0 - stations, stations - z - 4.0)
            for i in range(2):
                bank[i] = bank[i] * np.clip(gap / 4.0, 0.0, 1.0)
        ends = np.clip(np.minimum(stations, stations[-1] - stations) / 6.0, 0.0, 1.0)
        if built.network.template == "town":
            bank = [np.zeros_like(stations), np.zeros_like(stations)]
        drift = 0.12 * (wander(rng, stations, 21.0) - 0.5)
        # Where each bank starts, a little off the pavement, and how wide it is: wide as it is
        # tall and more.  (A draw of its own, so the rest of the snow is as it was.)
        lumps = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(edge_id), 3327])
        start, width = [], []
        for i in range(2):
            start.append(b.edge.spec.half_width + 0.05 + 0.35 * wander(lumps, stations, 15.0))
            width.append(0.7 + 2.2 * bank[i] * ends + 0.4 * wander(lumps, stations, 11.0))
            # No bank on another road: beside a ramp, where it runs along the highway before
            # it parts from it, or at a corner where a side road comes in.
            bank[i] = bank[i] * _clear_of_other_roads(built, b, stations, (-1.0, 1.0)[i], start[i], width[i])
        road = SnowRoad(kind, stations, cover, worn, bank[0] * ends, bank[1] * ends, drift,
                        np.array(start), np.array(width))
        if out.frozen:
            road.sheets = _ice_sheets(b, kind, np.random.default_rng([int(seed) & 0x7FFFFFFF, int(edge_id), 3331]))
        out[edge_id] = road
    return out


def _clear_of_other_roads(built, b, stations, side: float, start, width) -> np.ndarray:
    """1 where a bank on ``side`` of ``b`` (its foot ``start`` out, ``width`` wide) lies on no
    other road's pavement, falling to 0 a few metres before it would, as at a junction's corner.
    """
    from .mesh import _on_deck

    y = np.interp(stations, b.s, b.surface_y)
    blocked = np.zeros(len(stations), dtype=bool)
    near = []
    lo, hi = b.centers.min(axis=0) - 15.0, b.centers.max(axis=0) + 15.0
    for other in built.edges.values():
        if other is b:
            continue
        reach = other.edge.spec.half_width + 5.0
        o_lo, o_hi = other.centers.min(axis=0) - reach, other.centers.max(axis=0) + reach
        if np.all(o_lo <= hi) and np.all(lo <= o_hi):
            near.append(other)
    if not near:
        return np.ones(len(stations))
    for u in np.linspace(0.0, 1.0, 6):
        xz = b.edge.points_at(stations, side * (start + width * u))
        pts = np.column_stack([xz[:, 0], y, xz[:, 1]])
        for other in near:
            blocked |= _on_deck(other, pts)
    if not blocked.any():
        return np.ones(len(stations))
    at = stations[blocked]
    k = np.clip(np.searchsorted(at, stations), 1, len(at)) - 1
    gap = np.minimum(np.abs(stations - at[k]), np.abs(stations - at[np.minimum(k + 1, len(at) - 1)]))
    return np.clip((gap - 3.0) / 4.0, 0.0, 1.0)


def _ice_sheets(b, kind: str, rng) -> List[tuple]:
    """Where a frozen road has ice: its bridges, sheets across it, and polished tracks."""
    from .trails import track_offsets

    spec = b.edge.spec
    length = float(b.edge.length)
    half, edge = spec.half_road, spec.half_width
    sheets = []
    for span in b.edge.spans:
        if span.kind == "bridge":
            sheets.append((max(span.start_s - BRIDGE_ICE_REACH, 0.0), min(span.end_s + BRIDGE_ICE_REACH, length),
                           -edge, edge))
    km = length / 1000.0
    lanes = -half + np.arange(spec.lanes + 1) * spec.lane_width
    for _ in range(int(rng.poisson(SHEETS_KM * km))):
        long = float(rng.uniform(6.0, 30.0))
        s0 = float(rng.uniform(20.0, max(length - long - 20.0, 21.0)))
        # Most cover a lane or two; some the whole road, where water ran right across it.
        if rng.random() < 0.35 or spec.lanes == 1:
            o0, o1 = -edge, edge
        else:
            k = int(rng.integers(spec.lanes))
            n = int(rng.integers(1, min(2, spec.lanes - k) + 1))
            o0, o1 = float(lanes[k]) - 0.3, float(lanes[k + n]) + 0.3
        sheets.append((s0, min(s0 + long, length), o0, o1))
    if kind in ("packed", "plowed"):
        tracks = track_offsets(spec)
        for _ in range(int(rng.poisson(POLISHED_KM * km))):
            long = float(rng.uniform(10.0, 45.0))
            s0 = float(rng.uniform(20.0, max(length - long - 20.0, 21.0)))
            k = 2 * int(rng.integers(spec.lanes))
            sheets.append((s0, min(s0 + long, length), float(tracks[k]) - 0.35, float(tracks[k + 1]) + 0.35))
    return sheets


def lay_banks(built, snow: Optional[Dict[int, SnowRoad]]) -> None:
    """Give each road's surface its snow, so the wheels meet its banks; none, with no snow."""
    for edge_id, b in built.edges.items():
        b.surface.snow = snow.get(edge_id) if snow else None
        b.surface.last_bank = (0.0, 0.0)


def fill_holes(built, snow: Optional[Dict[int, SnowRoad]]) -> None:
    """Fill with snow the potholes it covers: packed in level with the road, they are no holes,
    neither drawn, felt nor known of (``holes.under_snow``).  With no snow, every one is back."""
    from ..holes import under_snow

    for edge_id, b in built.edges.items():
        every = b.__dict__.setdefault("all_features", list(b.features or ()))
        road = snow.get(edge_id) if snow else None
        keep = [f for f in every if road is None or f["kind"] != "pothole" or not under_snow(b, road, f)]
        if len(keep) != len(b.features or ()):
            b.features = keep
            b.surface.set_features(keep)


def stamp_grip(terrain, built, snow: Dict[int, SnowRoad], road_grip: float) -> None:
    """Write the grip of the snowy roads into the terrain's road friction map.

    The map's cells are a few metres across: where roads share one (a bridge over a road, a
    junction) the slipperiest counts.
    """
    cells, grips = [], []
    for edge_id, road in snow.items():
        b = built.edges[edge_id]
        spec = b.edge.spec
        offsets = np.linspace(-spec.half_width, spec.half_width, max(6, spec.lanes * 3 + 3))
        ss, oo = np.meshgrid(b.s, offsets, indexing="ij")
        mus = road.grip(ss, road_grip, oo).ravel()
        normals = np.column_stack([-b.dirs[:, 1], b.dirs[:, 0]])
        pts = (b.centers[:, None, :] + normals[:, None, :] * offsets[None, :, None]).reshape(-1, 2)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] <= terrain.width) & (pts[:, 1] >= 0) & (pts[:, 1] <= terrain.height)
        ix = np.clip((pts[ok, 0] / terrain.cell_size_x).astype(int), 0, terrain.res_x - 1)
        iz = np.clip((pts[ok, 1] / terrain.cell_size_z).astype(int), 0, terrain.res_z - 1)
        cells.append(np.column_stack([ix, iz]))
        grips.append(mus[ok])
    if not cells:
        return
    cells, grips = np.vstack(cells), np.concatenate(grips)
    order = np.argsort(-grips, kind="stable")        # the slipperiest written last
    terrain.road_friction[cells[order, 0], cells[order, 1]] = grips[order]


def lowest_grip(snow: Dict[int, SnowRoad], built, road_grip: float, share: float = 0.1) -> float:
    """The grip a driver should plan for: what the slipperiest tenth of the roads give, ice aside.

    (Ice is planned for where it lies: see ``planner.py``.)
    """
    if not snow:
        return road_grip
    mus = np.concatenate([road.grip(built.edges[k].s, road_grip, ice=False) for k, road in snow.items()])
    return float(np.quantile(mus, share))


def _across(spec, centres) -> np.ndarray:
    """Offsets across a road for its snow: fine in and by the tracks, coarse elsewhere."""
    reach = spec.half_width + 0.5
    coarse = np.arange(-reach, reach + 1e-6, STEP)
    fine = [c + np.arange(-1.5 * TRACK_HALF_WIDTH - 0.15, 1.5 * TRACK_HALF_WIDTH + 0.15 + 1e-6, STEP_FINE) for c in centres]
    extra = [np.array([-spec.half_width, spec.half_width, -spec.half_road, spec.half_road])]
    out = np.unique(np.round(np.concatenate([coarse] + fine + extra), 3))
    return out[(out >= -reach) & (out <= reach)]


def _quads(pts, rgba, keep) -> np.ndarray:
    i, j = np.where(keep)
    a, b, c, d = pts[i, j], pts[i, j + 1], pts[i + 1, j], pts[i + 1, j + 1]
    ca, cb, cc, cd = rgba[i, j], rgba[i, j + 1], rgba[i + 1, j], rgba[i + 1, j + 1]
    pos = np.stack([a, b, c, c, b, d], axis=1).reshape(-1, 3)
    col = np.stack([ca, cb, cc, cc, cb, cd], axis=1).reshape(-1, 4)
    return np.hstack([pos, col])


def snow_mesh(b, grid, road: SnowRoad, seed: int) -> np.ndarray:
    """The snow lying on one road, and the slush in its tracks: ``x y z r g b a``.

    The snow is on the second noise pattern (alpha 2 and over, how much of the road it
    covers) and the slush on the first, as the edges of a road are (see :mod:`.paint`).
    ``wetroad.py`` reads the snow's alpha: where it is thin, the road is wet.
    """
    from .surface_marks import _Surface

    spec = b.edge.spec
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 3313])
    surface = _Surface(b, grid)
    rows = np.unique(np.append(np.arange(0, len(grid.s), ROWS), len(grid.s) - 1))
    stations = grid.s[rows]
    if len(stations) < 2:
        return np.zeros((0, 7))
    centres = track_offsets(spec)
    across = _across(spec, centres)
    ss, oo = np.meshgrid(stations, across, indexing="ij")
    pts = surface.points(ss, oo, SNOW_LIFT)
    pts[..., 1] += b.surface.feature_heights(ss, oo)[0]

    cover = road.at(stations, road.cover)[:, None]
    worn = road.at(stations, road.worn)[:, None]
    alpha, near = road.alpha(spec, ss, oo, tracks=True)
    ends = np.clip(np.minimum(stations - stations[0], stations[-1] - stations) / 2.0, 0.0, 1.0)[:, None]
    # Clean white away from the tracks, greyer and grittier by them (less so on new snow).
    white = np.asarray(WHITE[road.kind])
    grit = (0.25 if road.kind == "fresh" else 0.7) * np.clip(near * 1.6, 0.0, 1.0) * worn
    grit = grit * (0.6 + 0.4 * wander(rng, stations, 9.0))[:, None]
    rgb = white[None, None, :] * (1.0 - grit[..., None]) + np.asarray(SLUSH)[None, None, :] * grit[..., None]
    rgba = np.concatenate([rgb, (alpha + CHANNEL_B)[..., None]], axis=-1)
    keep = (alpha[:-1, :-1] + alpha[1:, :-1] + alpha[:-1, 1:] + alpha[1:, 1:]) > 0.02
    parts = [_quads(pts, rgba, keep)]

    # Slush in the tracks: clumps of it, where the tracks are worn through snow that is there.
    slush = 0.6 * np.clip(cover * 1.5, 0.0, 1.0) * worn * (0.4 + 0.6 * wander(rng, stations, 13.0))[:, None]
    s_alpha = slush * np.clip(near * 1.4 - 0.2, 0.0, 1.0) * ends
    if s_alpha.max() > 0.02:
        s_pts = pts.copy()
        s_pts[..., 1] += SLUSH_LIFT - SNOW_LIFT
        s_rgba = np.concatenate([np.broadcast_to(np.asarray(SLUSH), alpha.shape + (3,)), s_alpha[..., None]], axis=-1)
        s_keep = (s_alpha[:-1, :-1] + s_alpha[1:, :-1] + s_alpha[:-1, 1:] + s_alpha[1:, 1:]) > 0.02
        parts.append(_quads(s_pts, s_rgba, s_keep))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


ICE_CLEAR = (0.27, 0.30, 0.35)     # ice over pavement: dark, the road seen through it
ICE_WHITE = (0.74, 0.78, 0.84)     # over snow: grey-white glaze


def ice_mesh(b, grid, road: SnowRoad, seed: int) -> np.ndarray:
    """The ice on one road: ``x y z r g b a``, alpha (2 and over) how much of the road it covers."""
    from .surface_marks import grid_points

    if not road.sheets:
        return np.zeros((0, 7))
    spec = b.edge.spec
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 3343])
    reach = spec.half_width + 0.3
    lo_s, hi_s = float(grid.s[0]), float(grid.s[-1])
    parts = []
    for s0, s1, o0, o1 in road.sheets:
        a0, a1 = max(s0 - ICE_FRAY, lo_s), min(s1 + ICE_FRAY, hi_s)
        b0, b1 = max(o0 - ICE_FRAY, -reach), min(o1 + ICE_FRAY, reach)
        if a1 - a0 < 0.5 or b1 - b0 < 0.3:
            continue
        stations = np.linspace(a0, a1, max(2, int(math.ceil((a1 - a0) / 0.7)) + 1))
        offsets = np.linspace(b0, b1, max(2, int(math.ceil((b1 - b0) / 0.25)) + 1))
        ss, oo = np.meshgrid(stations, offsets, indexing="ij")
        pts = grid_points(grid, ss, oo, SNOW_LIFT + ICE_LIFT_OVER)
        pts[..., 1] += b.surface.feature_heights(ss, oo)[0]
        # Whole inside, fraying out at its ends and sides, thinner here and there.
        along = np.clip(np.minimum(ss - s0, s1 - ss) / ICE_FRAY + 0.5, 0.0, 1.0)
        across = np.clip(np.minimum(oo - o0, o1 - oo) / ICE_FRAY + 0.5, 0.0, 1.0)
        thin = 0.75 + 0.35 * wander(rng, stations, 5.0)[:, None]
        alpha = np.clip(along * across * thin, 0.0, 1.0)
        over_snow = np.clip(road.at(stations, road.cover) * 1.3 - 0.3, 0.0, 1.0)[:, None]
        rgb = (np.asarray(ICE_CLEAR)[None, None, :] * (1.0 - over_snow[..., None])
               + np.asarray(ICE_WHITE)[None, None, :] * over_snow[..., None])
        rgb = np.broadcast_to(rgb, alpha.shape + (3,))
        rgba = np.concatenate([rgb, (alpha + CHANNEL_B)[..., None]], axis=-1)
        keep = (alpha[:-1, :-1] + alpha[1:, :-1] + alpha[:-1, 1:] + alpha[1:, 1:]) > 0.02
        parts.append(_quads(pts, rgba, keep))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 7))


def bank_mesh(b, grid, road: SnowRoad, seed: int, terrain=None) -> np.ndarray:
    """The banks of snow along both sides of one road: lit, ``x y z nx ny nz r g b a``."""
    from .surface_marks import grid_points

    spec = b.edge.spec
    rows = np.unique(np.append(np.arange(0, len(grid.s), BANK_ROWS), len(grid.s) - 1))
    stations = grid.s[rows]
    if len(stations) < 2 or (road.bank.max() < 0.02 and road.bank_left.max() < 0.02):
        return np.zeros((0, 10))
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(b.edge.id), 3323])
    reach = float(np.abs(grid.offsets).max())
    parts = []
    for side, heights in ((-1.0, road.bank), (1.0, road.bank_left)):
        if spec.sidewalk > 0.0 and spec.sidewalk_side in (0, int(side)):
            continue                      # shovelled onto the verge beyond the sidewalk: not drawn
        tall = road.at(stations, heights)
        if tall.max() < 0.02:
            continue
        # Where it was planned to lie (see ``plan_snow``), within the ground the road answers for.
        i = 0 if side < 0 else 1
        start = road.at(stations, road.bank_start[i])
        width = road.at(stations, road.bank_width[i])
        width = np.minimum(width, np.maximum(reach - start, 0.0))
        u = np.linspace(0.0, 1.0, BANK_ACROSS)
        offsets = side * (start[:, None] + width[:, None] * u[None, :])
        ss = np.broadcast_to(stations[:, None], offsets.shape)
        pts = grid_points(grid, ss, offsets)
        if terrain is not None:
            from .mesh import _ground_at

            ground = _ground_at(terrain, pts[..., 0].ravel(), pts[..., 2].ravel()).reshape(offsets.shape)
            pts[..., 1] = np.maximum(pts[..., 1], np.where(np.isfinite(ground), ground, -np.inf))
        # A rounded heap, steeper on the road side, where the plow cut it, and lumpy on top.
        shape = np.sin(np.pi * np.clip(u, 0.0, 1.0) ** 0.7) ** 0.8
        lumps = 1.0 + 0.25 * (rng.random(offsets.shape) - 0.5)
        lumps[:, 0] = lumps[:, -1] = 1.0
        rise = tall[:, None] * shape[None, :] * lumps
        pts[..., 1] += rise - 0.04         # its foot a little in the ground, so it never floats
        dirty = np.clip(1.0 - u / 0.35, 0.0, 1.0)[None, :] * (0.9 if road.kind == "plowed" else 0.4)
        dirty = np.broadcast_to(dirty, offsets.shape)
        rgb = (np.asarray(WHITE["fresh"])[None, None, :] * (1.0 - dirty[..., None])
               + np.asarray(BANK_DIRTY)[None, None, :] * dirty[..., None])
        keep = (tall[:-1] > 0.02) | (tall[1:] > 0.02)
        keep = np.repeat(keep[:, None], len(u) - 1, axis=1)
        i, j = np.where(keep)
        a, b_, c, d = pts[i, j], pts[i, j + 1], pts[i + 1, j], pts[i + 1, j + 1]
        normal = np.cross(b_ - a, c - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        normal[normal[:, 1] < 0.0] *= -1.0
        pos = np.stack([a, b_, c, c, b_, d], axis=1).reshape(-1, 3)
        nrm = np.repeat(normal, 6, axis=0)
        ca, cb, cc, cd = rgb[i, j], rgb[i, j + 1], rgb[i + 1, j], rgb[i + 1, j + 1]
        col = np.stack([ca, cb, cc, cc, cb, cd], axis=1).reshape(-1, 3)
        parts.append(np.hstack([pos, nrm, col, np.ones((len(pos), 1))]))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 10))


__all__ = ["FROZEN_SHARE", "GRIP", "ICE_GRIP", "KINDS", "Snow", "SnowRoad", "bank_mesh", "fill_holes", "ice_mesh", "lay_banks", "lowest_grip",
           "plan_snow", "snow_mesh", "stamp_grip"]
