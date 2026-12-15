"""Vehicles left at the side of the road: parked in rows at the kerb, or stopped with their hazard lights on.

Most drives meet none (:data:`LEVELS`).  Where there are some they stand as people leave
them: in rows of one to four, nose to tail, on streets slow enough to park on; drawn in to
the kerb, or with two wheels up on it where the street is narrow, so that each takes a
little of the lane and no more (:data:`TAKES`).  A vehicle stopped for a moment, its
hazard lights flashing, is alone and takes more of the lane (:data:`HAZARD_TAKES`).  On a
faster road there are no rows: one or two pulled right over onto the shoulder, or one
stopped with its hazard lights on.

None stands near a junction, on a bridge or in a tunnel, on a ramp, or within
:data:`START_CLEAR` of where the car starts.  They are placed from their own stream of
chance; traffic does not start beside one, and eases over in its lane to pass one.

:class:`Traffic` holds them (``traffic.parked``), draws them with its own vehicles, and
gives them among its boxes with ``parked`` set: 1 parked, 2 with hazard lights on.  That
is how the driver knows one from a vehicle waiting in a queue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

#: Share of drives at each level.
LEVELS = {"none": 0.50, "few": 0.286, "some": 0.143, "lots": 0.071}
#: Kinds of vehicle that are left parked, and how common each is.
KINDS = {"sedan": 0.26, "crossover": 0.22, "suv": 0.15, "pickup": 0.14, "hatchback": 0.09, "coupe": 0.03,
         "wagon": 0.03, "minivan": 0.05, "van": 0.03}
#: ...and that stop with their hazard lights on: those, and the ones making deliveries.
HAZARD_KINDS = {**KINDS, "van": 0.12, "step_van": 0.10, "box_truck": 0.08}
MODELS = 8                 # different meshes among them
UID_BASE = 200000
PARK_MPH = 35              # rows are on roads posted no faster than this
TAKES = (0.15, 0.8)        # m of the lane a parked vehicle takes up: least and most
HAZARD_TAKES = (0.6, 1.2)  # ...and one stopped with its hazard lights on
FAST_TAKES = (-0.3, 0.3)   # on a faster road it is pulled right over: on the shoulder and the verge
FAST_HAZARD_TAKES = (0.0, 0.7)
ON_KERB = 0.55             # share of its width a vehicle may stand beyond the paved edge, at most
GAP = (0.5, 1.3)           # m between one bumper and the next in a row
END_CLEAR = 14.0           # m from the end of a stretch of kerb (a corner) to the nearest
START_CLEAR = 60.0         # m from where the car starts
WRONG_WAY = 0.06           # share of rows left facing the traffic
HAZARD_SHARE = 0.25        # share of the places taken that are one vehicle with its hazard lights on


def level_of(amount, rng) -> str:
    """The level a drive gets: drawn by :data:`LEVELS` for ``"random"``, else as given; none for nothing."""
    if amount == "random":
        names = list(LEVELS)
        weights = np.array([LEVELS[n] for n in names])
        return names[int(rng.choice(len(names), p=weights / weights.sum()))]
    if amount is None or amount is False or amount == 0:
        return "none"
    if isinstance(amount, str):
        if amount not in LEVELS:
            raise ValueError(f"parked: {amount!r} is none of {sorted(LEVELS)} or 'random'")
        return amount
    return "lots"


@dataclass
class Parked:
    """Every vehicle left at the side of the road (one entry each)."""

    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    roll: np.ndarray = field(default_factory=lambda: np.zeros(0))          # two wheels on the kerb lean it
    model: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # among the traffic's models
    paint: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    paint2: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    half_len: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_wid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hazard: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    row: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))     # which row each is one of
    takes: np.ndarray = field(default_factory=lambda: np.zeros(0))         # how much of the lane it takes up [m]
    on_route: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))    # beside the car's own way
    level: str = "none"

    def __len__(self) -> int:
        return len(self.x)

    @property
    def uid(self) -> np.ndarray:
        return np.arange(len(self), dtype=np.int64) + UID_BASE


@dataclass
class _Kerb:
    """A stretch of one side of a road that can be parked along."""

    built: object
    side: float                # of the road's own line: +1 its left, -1 its right
    lo: float
    hi: float
    rows: bool                 # slow enough for rows of parked vehicles (else only one stopped a moment)
    on_route: bool
    taken: List[Tuple[float, float]] = field(default_factory=list)


def _kerbs(world) -> List[_Kerb]:
    from ..roads.streetscape import open_stretches

    built = world.built
    legs = {}
    for eid, d, a, b in getattr(world.route, "legs", ()):
        legs.setdefault(int(eid), []).append((min(a, b), max(a, b)))
    out = []
    for b in built.edges.values():
        spec = b.edge.spec
        if spec.road_class == "ramp" or b.edge.length < 60.0:
            continue
        spans = [(sp.start_s - 15.0, sp.end_s + 15.0) for sp in getattr(b.edge, "spans", ())]
        for side in (-1.0, 1.0):
            for lo, hi in open_stretches(built, b, side):
                pieces = [(lo + END_CLEAR, hi - END_CLEAR)]
                for a, c in spans:                      # not on a bridge, nor in a tunnel
                    pieces = [q for p0, p1 in pieces for q in ((p0, min(p1, a)), (max(p0, c), p1))]
                for p0, p1 in pieces:
                    if p1 - p0 < 8.0:
                        continue
                    on = any(a < p1 and c > p0 for a, c in legs.get(int(b.edge.id), ()))
                    out.append(_Kerb(b, side, p0, p1, spec.speed_mph <= PARK_MPH, on))
    return out


def park(world, seed: int, amount, models: list, make_model) -> Parked:
    """Vehicles left about ``world``'s roads.

    ``amount`` is a level of :data:`LEVELS`, ``"random"`` to draw one, or nothing for
    none.  The meshes they need are added to ``models`` (the traffic's), made by
    ``make_model(seed, kind)``.
    """
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7717])
    level = level_of(amount, rng)
    if level == "none" or getattr(world, "built", None) is None:
        return Parked(level=level)
    kerbs = _kerbs(world)
    if not kerbs:
        return Parked(level=level)
    keeps = float(world.convention.side_sign)                # -1 where traffic keeps right
    start = np.asarray(world.route.points[0], dtype=float) if len(world.route.points) else np.zeros(2)
    surface, terrain = getattr(world.built, "surface", None), getattr(world, "terrain", None)

    # Their meshes: a few of each sort, shared (each vehicle its own paint).
    kinds = list(HAZARD_KINDS)
    weight = np.array([HAZARD_KINDS[k] for k in kinds])
    first = len(models)
    for _ in range(MODELS):
        kind = kinds[int(rng.choice(len(kinds), p=weight / weight.sum()))]
        models.append(make_model(int(rng.integers(1 << 30)), kind))
    choice = np.arange(first, len(models))
    parks = np.array([models[m].kind in KINDS for m in choice])
    if not parks.any():
        parks[:] = True

    def ground(x: float, z: float, y0: float) -> float:
        hit = surface.query(x, z, True, None, y0) if surface is not None else None
        if hit is not None and hit[1]:
            return float(hit[0])
        return float(terrain.get_height(x, z)) if terrain is not None else y0

    # The middle of every road, every few metres: nothing is left where another road's paving
    # runs (a ramp alongside, a merging lane).
    lines = {int(b.edge.id): (np.asarray(b.edge.points_at(np.linspace(0.0, b.edge.length, max(int(b.edge.length / 3.0), 2)))),
                              float(b.edge.spec.half_width)) for b in world.built.edges.values()}

    def on_another(x: float, z: float, own: int, half: float) -> bool:
        return any(float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - z))) < reach + half + 0.8
                   for eid, (pts, reach) in lines.items() if eid != own)

    rows: List[tuple] = []

    def place(kerb: _Kerb, hazard: bool, count: int, row: int) -> int:
        """A row of ``count`` somewhere along ``kerb`` (one, for a vehicle stopped a moment); how many were put."""
        edge, spec = kerb.built.edge, kerb.built.edge.spec
        picks = [int(rng.choice(choice[parks] if not hazard else choice)) for _ in range(count)]
        gaps = rng.uniform(*GAP, count)
        length = float(sum(models[m].length for m in picks) + gaps[1:].sum())
        if kerb.hi - kerb.lo < length + 2.0:
            return 0
        at = float(rng.uniform(kerb.lo, kerb.hi - length))
        if any(at < b + 6.0 and at + length > a - 6.0 for a, b in kerb.taken):
            return 0
        # The way the traffic on that side goes (on a one-way street, the street's way).
        d = 1.0 if spec.one_way or kerb.side == keeps else -1.0
        if not hazard and rng.random() < WRONG_WAY:
            d = -d
        # How far into the lane the row stands: all of it much the same, as a row is.
        most = (HAZARD_TAKES if hazard else TAKES) if kerb.rows else (FAST_HAZARD_TAKES if hazard else FAST_TAKES)
        takes = float(rng.uniform(*most))
        beyond = ON_KERB if kerb.rows else 0.85              # (out of town there is a verge to pull onto)
        made = []
        s = at
        for k, m in enumerate(picks):
            model = models[m]
            s += 0.5 * model.length
            # Its outer side beyond the paved edge by what brings its inner side that far into the lane,
            # but never more than about half of it up on the kerb.
            over = float(np.clip(model.width - spec.shoulder - takes + rng.normal(0.0, 0.05), -0.25, beyond * model.width))
            into = model.width - spec.shoulder - over
            if into > most[1] + 0.15:
                return 0                                 # too narrow a street to leave it on
            off = kerb.side * (spec.half_width + over - 0.5 * model.width)
            x, z = (float(c) for c in edge.offset_point(s, off))
            if math.hypot(x - start[0], z - start[1]) < START_CLEAR or on_another(x, z, int(edge.id), 0.5 * model.width):
                return 0
            ahead = np.asarray(edge.direction_at(s), dtype=float)
            yaw = math.atan2(d * ahead[0], d * ahead[1]) + float(rng.normal(0.0, 0.012))
            y = ground(x, z, float(kerb.built.height_at(s)))
            if not math.isfinite(y):
                return 0
            # Up on the kerb its outer wheels stand that much higher.
            lean = math.atan2(0.12, model.width) if over > 0.35 and kerb.rows else 0.0
            made.append((x, y + (0.06 if lean else 0.0), z, yaw, kerb.side * d * lean, m, 0.5 * model.length,
                         0.5 * model.width, hazard, row, into, kerb.on_route))
            s += 0.5 * model.length + (gaps[k + 1] if k + 1 < count else 0.0)
        kerb.taken.append((at, at + length))
        rows.extend(made)
        return len(made)

    # How many places, and which kerbs: by the car's own way first, so that it meets them.
    near = [k for k in kerbs if k.on_route]
    own = [k for k in near if (k.side == keeps) != (not _with_route(world, k))]
    if level == "few":
        spots, beside = 1, True
    elif level == "some":
        spots, beside = int(rng.integers(3, 7)), True
    else:
        length = sum(k.hi - k.lo for k in kerbs)
        fast = sum(k.hi - k.lo for k in kerbs if not k.rows)
        spots, beside = max(int(rng.poisson((length - fast) / 90.0 + fast / 400.0)), 10), False
    row = 0
    for n in range(spots):
        # A few: one place, on the car's own side.  Some: along its way, either side.  Lots: everywhere.
        pool = (own or near or kerbs) if level == "few" else (near or kerbs) if beside else kerbs
        if level == "lots" and near and n < 6:
            pool = near
        for _ in range(30):
            kerb = pool[int(rng.integers(len(pool)))]
            hazard = rng.random() < (HAZARD_SHARE if kerb.rows else 0.4)
            count = 1 if hazard else int(rng.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.22, 0.18] if kerb.rows else [0.8, 0.2, 0.0, 0.0]))
            if level == "lots" and not hazard and kerb.rows and rng.random() < 0.3:
                count += int(rng.integers(2, 5))
            if place(kerb, hazard, count, row):
                row += 1
                break
    if not rows:
        return Parked(level=level)
    cols = list(zip(*rows))
    n = len(rows)
    from ..actors.vehicles import CAR_PAINTS, FLEET_PAINTS, _paint

    paint, paint2 = np.zeros((n, 3)), np.zeros((n, 3))
    for i, m in enumerate(cols[5]):
        fleet = models[m].kind in ("van", "step_van", "box_truck")
        paint[i] = _paint(rng, FLEET_PAINTS if fleet and rng.random() < 0.6 else CAR_PAINTS)[1]
        paint2[i] = paint[i]
    f = lambda k: np.asarray(cols[k], dtype=float)
    return Parked(x=f(0), y=f(1), z=f(2), yaw=f(3), roll=f(4), model=np.asarray(cols[5], dtype=np.int64),
                  paint=paint, paint2=paint2, half_len=f(6), half_wid=f(7), hazard=np.asarray(cols[8], dtype=bool),
                  row=np.asarray(cols[9], dtype=np.int64), takes=f(10), on_route=np.asarray(cols[11], dtype=bool),
                  level=level)


def _with_route(world, kerb: _Kerb) -> bool:
    """Whether the car drives ``kerb``'s road in the road's own direction where it passes it."""
    for eid, d, a, b in getattr(world.route, "legs", ()):
        if int(eid) == int(kerb.built.edge.id) and min(a, b) < kerb.hi and max(a, b) > kerb.lo:
            return d > 0
    return True


__all__ = ["HAZARD_KINDS", "KINDS", "LEVELS", "Parked", "UID_BASE", "level_of", "park"]
