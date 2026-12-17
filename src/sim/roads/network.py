"""Road network: roads (edges) joined at junctions.

A world's roads are a small graph.  Every :class:`Edge` is one road with its
own centreline, cross-section and elevation.  A :class:`Junction` joins roads
in one of two ways:

* ``"cross"``: side roads (*legs*) end at the edge of a through road (the
  *major*), like a crossroad or T-junction.
* ``"ramp"``: a one-way ramp peels off from, or merges into, the side of the
  major, running alongside it first.

Stations are metres along an edge's centreline from its start; offsets are
metres to the left of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..fast import interp

Point = Tuple[float, float]


@dataclass
class RoadSpec:
    """Cross-section and character of a road.

      road_class: ``"rural"``, ``"street"``, ``"arterial"``, ``"highway"`` or ``"ramp"``
      lanes: number of lanes, both directions together (all one way if ``one_way``)
      lane_width / shoulder: metres
      cross_pitch: slope of the surface across the road [rad]
      cross_pitch_mode: ``"crown"`` (falls away from the centre) or ``"bank"``
        (one plane, rising to the left for a positive pitch)
      embankment: height of the road edge above the ground beside it [m]
      ditch_width / ditch_depth: the drainage ditch beside the road [m]
      speed_mph: posted limit before bends lower it
      one_way: all lanes run in the edge's own direction
      sidewalk: width of a paved sidewalk beside the road [m], 0 for none (a
        town's streets have theirs whatever this says)
      sidewalk_side: 0 for both sides, +1 the left only, -1 the right only
      centre_turn_lane: an odd lane count has a shared turn lane in the middle
    """

    road_class: str = "rural"
    lanes: int = 2
    lane_width: float = 3.3
    shoulder: float = 0.8
    cross_pitch: float = math.radians(2.0)
    cross_pitch_mode: str = "crown"
    embankment: float = 0.1
    ditch_width: float = 2.5
    ditch_depth: float = 0.5
    speed_mph: int = 45
    one_way: bool = False
    sidewalk: float = 0.0
    sidewalk_side: int = 0

    @property
    def half_road(self) -> float:
        return 0.5 * self.lanes * self.lane_width

    @property
    def half_width(self) -> float:
        """Half the paved width, shoulder included."""
        return self.half_road + self.shoulder

    @property
    def road_height(self) -> float:
        """Centreline above the graded ground: embankment plus the crown's rise."""
        return self.embankment + math.tan(abs(self.cross_pitch)) * self.half_road + 0.015

    def lanes_each_way(self) -> Tuple[int, int]:
        """Lanes ``(with, against)`` the edge's own direction."""
        if self.one_way:
            return self.lanes, 0
        against = self.lanes // 2
        return self.lanes - against, against


@dataclass
class Span:
    """A stretch of an edge carried on a bridge or through a tunnel."""

    kind: str          # "bridge" | "tunnel"
    start_s: float
    end_s: float
    over: Optional[int] = None  # id of the edge a bridge crosses, if any


@dataclass
class Edge:
    """One road."""

    id: int
    path: List[Point]
    spec: RoadSpec
    name: str = ""
    spans: List[Span] = field(default_factory=list)
    # Junction ids this edge ends at as a leg or ramp (None: runs off the map).
    start_junction: Optional[int] = None
    end_junction: Optional[int] = None
    # Elevation targets ``(s, height above natural ground)``: used to lift a
    # road over another one.
    lifts: List[Tuple[float, float, float]] = field(default_factory=list)
    surface_seed: int = 0

    # Filled in when the network is built.
    stations: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)

    def __post_init__(self) -> None:
        self.path = [(float(x), float(z)) for x, z in self.path]
        self._arr = np.asarray(self.path, dtype=float)
        seg = np.linalg.norm(np.diff(self._arr, axis=0), axis=1)
        self._s = np.concatenate(([0.0], np.cumsum(seg)))

    @property
    def length(self) -> float:
        return float(self._s[-1])

    def point_at(self, s: float) -> np.ndarray:
        """Centreline point at station ``s`` (clamped to the edge)."""
        s = min(max(float(s), 0.0), self.length)
        return np.array(
            [interp(s, self._s, self._arr[:, 0]), interp(s, self._s, self._arr[:, 1])]
        )

    def direction_at(self, s: float, span: float = 1.0) -> np.ndarray:
        """Unit direction of travel at station ``s``."""
        a = self.point_at(max(s - span, 0.0))
        b = self.point_at(min(s + span, self.length))
        d = b - a
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.array([0.0, 1.0])

    def left_at(self, s: float) -> np.ndarray:
        d = self.direction_at(s)
        return np.array([-d[1], d[0]])

    def offset_point(self, s: float, offset: float) -> np.ndarray:
        return self.point_at(s) + self.left_at(s) * offset

    def points_at(self, s, offset=0.0) -> np.ndarray:
        """Points at many stations at once, ``offset`` metres left of the centreline."""
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.length)
        x = np.interp(s, self._s, self._arr[:, 0])
        z = np.interp(s, self._s, self._arr[:, 1])
        lo, hi = np.clip(s - 1.0, 0.0, self.length), np.clip(s + 1.0, 0.0, self.length)
        dx = np.interp(hi, self._s, self._arr[:, 0]) - np.interp(lo, self._s, self._arr[:, 0])
        dz = np.interp(hi, self._s, self._arr[:, 1]) - np.interp(lo, self._s, self._arr[:, 1])
        n = np.maximum(np.hypot(dx, dz), 1e-9)
        offset = np.asarray(offset, dtype=float)
        return np.column_stack([x - dz / n * offset, z + dx / n * offset])

    def locate(self, point: Sequence[float]) -> Tuple[float, float]:
        """``(station, offset)`` of the closest centreline point to ``point``."""
        p = np.asarray(point, dtype=float)
        a = self._arr[:-1]
        ab = self._arr[1:] - a
        denom = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
        t = np.clip(np.sum((p - a) * ab, axis=1) / denom, 0.0, 1.0)
        closest = a + ab * t[:, None]
        d2 = np.sum((p - closest) ** 2, axis=1)
        i = int(np.argmin(d2))
        seg = ab[i] / math.sqrt(denom[i])
        rel = p - closest[i]
        offset = float(-seg[1] * rel[0] + seg[0] * rel[1])
        return float(self._s[i] + t[i] * (self._s[i + 1] - self._s[i])), offset


@dataclass
class Leg:
    """How one edge attaches to a junction.

      edge: id of the attached edge
      end: which end of that edge is at the junction (``"start"`` or ``"end"``)
      side: +1 if it attaches on the left of the major, -1 on the right
    """

    edge: int
    end: str
    side: int


@dataclass
class Junction:
    """Where roads meet.

      kind: ``"cross"`` (legs end at the major's edge) or ``"ramp"`` (a one-way
        ramp alongside the major)
      major: id of the through road, and ``major_s`` the station on it
      legs: the attached roads
      control: ``"none"``, ``"stop"`` (legs stop, the major does not),
        ``"all_way"`` (everyone stops), ``"signal"`` or ``"yield"``
      corner_radius: radius of the paved corners of a cross junction [m]
      taper: for a ramp, how far it runs alongside the major [m]
      seed: drives the look of this junction's signs and signals
    """

    id: int
    kind: str
    major: int
    major_s: float
    legs: List[Leg] = field(default_factory=list)
    control: str = "stop"
    corner_radius: float = 6.0
    taper: float = 60.0
    seed: int = 0
    signal: object = None  # SignalProgram, for control == "signal"

    def leg_for(self, edge_id: int) -> Optional[Leg]:
        return next((leg for leg in self.legs if leg.edge == edge_id), None)


@dataclass
class Closure:
    """One lane shut for roadworks.

      edge / direction: the road and the direction of travel affected
      lane: the closed lane's centre, as an offset left of travel
      start_s / end_s: stations where traffic enters and leaves the closure
        (so ``start_s > end_s`` when ``direction`` is -1)
    """

    edge: int
    direction: int
    lane: float
    start_s: float
    end_s: float


@dataclass
class RoadNetwork:
    """All the roads of a world."""

    edges: Dict[int, Edge] = field(default_factory=dict)
    junctions: Dict[int, Junction] = field(default_factory=dict)
    template: str = "country"
    # Where a drive may begin: ``(edge id, direction)`` with direction +1 for
    # the edge's own direction.
    entries: List[Tuple[int, int]] = field(default_factory=list)
    # Pairs ``(upper edge id, lower edge id)`` of roads that cross at
    # different levels: the upper one is carried over on a bridge.
    crossings: List[Tuple[int, int]] = field(default_factory=list)
    # Lanes shut for roadworks.
    closures: List[Closure] = field(default_factory=list)
    # A world made by hand for tests (``testworlds.py``): its name, and the way its drive
    # goes (see ``route.build_route``).  Such a world has no roadworks, walls or worn patches.
    name: str = ""
    drive: Optional[dict] = None

    def add_edge(self, path: Sequence[Point], spec: RoadSpec, name: str = "") -> Edge:
        edge = Edge(id=len(self.edges), path=list(path), spec=spec, name=name)
        self.edges[edge.id] = edge
        return edge

    def add_junction(self, kind: str, major: Edge, major_s: float, **kwargs) -> Junction:
        junction = Junction(id=len(self.junctions), kind=kind, major=major.id, major_s=float(major_s), **kwargs)
        self.junctions[junction.id] = junction
        return junction

    def attach(self, junction: Junction, edge: Edge, end: str, side: int) -> Leg:
        leg = Leg(edge=edge.id, end=end, side=int(side))
        junction.legs.append(leg)
        if end == "start":
            edge.start_junction = junction.id
        else:
            edge.end_junction = junction.id
        return leg

    def junctions_on(self, edge_id: int) -> List[Junction]:
        """Junctions along an edge where it is the major, in station order."""
        found = [j for j in self.junctions.values() if j.major == edge_id]
        return sorted(found, key=lambda j: j.major_s)

    def total_length(self) -> float:
        return float(sum(e.length for e in self.edges.values()))


def resample(path: Sequence[Point], step: float = 2.0) -> List[Point]:
    """Points every ``step`` metres along a polyline (ends kept exactly)."""
    arr = np.asarray(path, dtype=float)
    if len(arr) < 2:
        return [tuple(p) for p in arr]
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    count = max(2, int(math.ceil(s[-1] / step)) + 1)
    at = np.linspace(0.0, s[-1], count)
    return list(zip(np.interp(at, s, arr[:, 0]).tolist(), np.interp(at, s, arr[:, 1]).tolist()))


def smooth_path(points: Sequence[Point], step: float = 2.0, rounds: int = 2) -> List[Point]:
    """A flowing curve through rough waypoints.

    Corners are cut (Chaikin) a few times and the result resampled evenly.
    The first and last points stay where they are.
    """
    arr = np.asarray(points, dtype=float)
    for _ in range(rounds):
        if len(arr) < 3:
            break
        q = 0.75 * arr[:-1] + 0.25 * arr[1:]
        r = 0.25 * arr[:-1] + 0.75 * arr[1:]
        inner = np.empty((2 * len(q), 2))
        inner[0::2] = q
        inner[1::2] = r
        arr = np.vstack((arr[:1], inner, arr[-1:]))
    return resample(arr, step)


__all__ = [
    "Edge",
    "Junction",
    "Leg",
    "RoadNetwork",
    "RoadSpec",
    "Span",
    "resample",
    "smooth_path",
]
