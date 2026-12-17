"""Build a road network into the terrain.

Each road keeps the alignment, grading and surface code of a single road; this
module makes several of them agree with each other:

* Elevations are designed road by road, then tied together: side roads and
  ramps are brought to the height of the road they join, and where one road
  passes over another the two are pushed apart far enough to clear.
* The terrain is graded once for all roads together, so no road buries
  another's cut or fill.  Bridges and tunnels leave the ground alone.
* One :class:`NetworkSurface` answers "what is under this wheel?" for all of
  them, including which of two stacked roads a wheel is on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ..fast import interp
from . import plan as cfg
from .alignment import design_profile, path_rng, smooth_centerline
from .build import RoadSurface, _collect_profile
from .network import Edge, Junction, RoadNetwork, Span

# Lanes used to pick a road class's grade limits and rounding.
_CLASS_LANES = {"rural": 2, "street": 4, "ramp": 4, "arterial": 4, "highway": 6}

CLEARANCE = 5.2          # m of headroom under a bridge
DECK_DEPTH = 1.1         # m from a bridge's road surface to its underside
LIFT_GRADE = 0.04       # grade used to lift or lower a road for a crossing
LIFT_FLAT = 14.0         # m kept level either side of a crossing
TIE_LENGTH = 70.0        # m over which a side road is brought to its junction
CONFORM_FADE = 14.0      # m over which a side road leaves the shape of the road it joins
RAMP_CONFORM_FADE = 40.0 # the same for a ramp after it parts from the road
PITCH_FADE = 14.0        # m over which a side road's crown flattens at a junction
BRIDGE_MIN_FILL = 4.5    # a fill deeper than this, for this long, becomes a bridge
BRIDGE_MIN_LENGTH = 24.0
TUNNEL_MIN_CUT = 7.5     # a cut deeper than this, for this long, becomes a tunnel
TUNNEL_MIN_LENGTH = 40.0
RAMP_NOSE = 32.0
SINK_SHOULDER_DROP = 0.25  # m the shoulder may fall below the pavement there
TOWN_SIDEWALK = 5.2        # m from the kerb to the building line in a town
SINK_BESIDE = 5.0          # m beside junction pavement where the ground is kept below it         # m over which a ramp's pavement narrows to nothing beside the through road
SPAN_MAX_LENGTH = 160.0  # longer than this stays an embankment or a cutting
MAX_BRIDGES = 2          # per road, the deepest fills
MAX_TUNNELS = 1
SPAN_END_CLEAR = 30.0    # m of ordinary road kept at each end of an edge
SPAN_JUNCTION_CLEAR = 35.0  # m kept between a bridge or tunnel and a junction


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class BuiltEdge:
    """One road of a built network."""

    edge: Edge
    centers: np.ndarray        # (n, 2) centreline samples
    dirs: np.ndarray           # (n, 2) unit directions
    s: np.ndarray              # stations of the samples
    ground: np.ndarray         # natural ground under the centreline
    surface_y: np.ndarray      # designed centreline surface height
    pitch: np.ndarray          # cross pitch at each sample [rad]
    span_code: np.ndarray      # 0 ground, 1 bridge, 2 tunnel
    surface: Optional[RoadSurface] = None
    features: List[dict] = field(default_factory=list)
    # Stretches where painted lines are interrupted: {"left"|"right"|"centre":
    # [(start_s, end_s, style)]} with style None (no paint) or "dotted".
    line_gaps: Dict[str, List[Tuple[float, float, Optional[str]]]] = field(default_factory=dict)
    _tree: object = field(default=None, repr=False)

    def height_at(self, s: float) -> float:
        return float(interp(s, self.s, self.surface_y))

    def grade_at(self, s: float) -> float:
        lo, hi = max(s - 1.0, 0.0), min(s + 1.0, float(self.s[-1]))
        if hi - lo < 1e-6:
            return 0.0
        return (self.height_at(hi) - self.height_at(lo)) / (hi - lo)

    def pitch_at(self, s: float) -> float:
        return float(interp(s, self.s, self.pitch))

    def plane_heights(self, points) -> np.ndarray:
        """Height of this road's deck plane, carried outwards, at world points ``(k, 2)``.

        This is what a road joining this one has to match along its edge.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self._tree is None:
            self._tree = cKDTree(self.centers)
        _, idx = self._tree.query(points)
        rel = points - self.centers[idx]
        d = self.dirs[idx]
        along = rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]
        offset = -rel[:, 0] * d[:, 1] + rel[:, 1] * d[:, 0]
        s = np.clip(self.s[idx] + along, 0.0, float(self.s[-1]))
        centre = np.interp(s, self.s, self.surface_y)
        tan = np.tan(np.interp(s, self.s, self.pitch))
        if self.edge.spec.cross_pitch_mode == "bank":
            return centre + tan * offset + cfg.ROAD_EPS
        return centre - tan * np.abs(offset) + cfg.ROAD_EPS

    def plane_height(self, x: float, z: float) -> float:
        """:meth:`plane_heights` at one point, quickly: what a wheel near a junction asks 300 times a second.

        The nearest sample is found by walking from the last one asked about (the tree only when
        the point is far from it), and the rest is worked in plain floats.
        """
        cx, cz = self.__dict__.get("_cx"), self.__dict__.get("_cz")
        if cx is None:
            cx = self._cx = [float(v) for v in self.centers[:, 0]]
            cz = self._cz = [float(v) for v in self.centers[:, 1]]
            self._last = -1
        i, last = self._last, len(cx) - 1
        d = (x - cx[i]) ** 2 + (z - cz[i]) ** 2 if i >= 0 else math.inf
        if d > 16.0:
            if self._tree is None:
                self._tree = cKDTree(self.centers)
            i = int(self._tree.query((x, z))[1])
            d = (x - cx[i]) ** 2 + (z - cz[i]) ** 2
        while i < last and (x - cx[i + 1]) ** 2 + (z - cz[i + 1]) ** 2 < d:
            i += 1
            d = (x - cx[i]) ** 2 + (z - cz[i]) ** 2
        while i > 0 and (x - cx[i - 1]) ** 2 + (z - cz[i - 1]) ** 2 < d:
            i -= 1
            d = (x - cx[i]) ** 2 + (z - cz[i]) ** 2
        self._last = i
        dx, dz = self.dirs.item(i, 0), self.dirs.item(i, 1)
        rx, rz = x - cx[i], z - cz[i]
        along = rx * dx + rz * dz
        offset = -rx * dz + rz * dx
        s = min(max(float(self.s[i]) + along, 0.0), float(self.s[-1]))
        centre = float(interp(s, self.s, self.surface_y))
        tan = math.tan(float(interp(s, self.s, self.pitch)))
        if self.edge.spec.cross_pitch_mode == "bank":
            return centre + tan * offset + cfg.ROAD_EPS
        return centre - tan * abs(offset) + cfg.ROAD_EPS

    def surface_height(self, s: float, offset: float) -> float:
        """Paved surface height at a station and offset (the deck plane carried outwards)."""
        if self.surface is not None:
            xz = self.edge.offset_point(s, offset)
            hit = self.surface.sample(float(xz[0]), float(xz[1]), False)
            if hit is not None:
                return float(hit[0])
        tan = math.tan(self.pitch_at(s))
        if self.edge.spec.cross_pitch_mode == "bank":
            return self.height_at(s) + tan * offset
        return self.height_at(s) - tan * abs(offset)


class NetworkSurface:
    """The road surface of a whole network, for collision and height queries.

    Finds the roads near a point with a coarse grid, asks each for its surface
    there and picks one: the paved deck of a road wins over another road's
    shoulder or embankment, and where roads are stacked (a bridge) the caller's
    own height decides which level it is on.
    """

    CELL = 6.0
    # Surfaces further apart than this at one spot are different levels.
    LEVEL_GAP = 2.5
    # A wheel can be on a surface no more than this far above its own height.
    REACH_UP = 1.2

    def __init__(self, parts: Sequence[RoadSurface]):
        self.parts = list(parts)
        self._inv = 1.0 / self.CELL
        cells: Dict[Tuple[int, int], List[int]] = {}
        for index, part in enumerate(self.parts):
            centers = getattr(part, "_centers", np.zeros((0, 2)))
            if not len(centers):
                continue
            reach = float(part._outer_limit) + self.CELL
            lo = np.floor((centers - reach) * self._inv).astype(int)
            hi = np.floor((centers + reach) * self._inv).astype(int)
            seen = set()
            for (x0, z0), (x1, z1) in zip(lo.tolist(), hi.tolist()):
                for cx in range(x0, x1 + 1):
                    for cz in range(z0, z1 + 1):
                        seen.add((cx, cz))
            for key in seen:
                cells.setdefault(key, []).append(index)
        self._cells = {key: tuple(value) for key, value in cells.items()}

    def places(self) -> tuple:
        """Where each road was last asked about, which its next search starts from (see ``return_to``)."""
        joined = [getattr(at, "__self__", None) for part in self.parts for at in getattr(part, "_conform_at", ())]
        return ([part._last_index for part in self.parts],
                [(edge, edge._last) for edge in joined if edge is not None and "_last" in edge.__dict__])

    def return_to(self, places: tuple) -> None:
        """Put the searches back as :meth:`places` found them: for a look that is to leave no trace."""
        for part, index in zip(self.parts, places[0]):
            part._last_index = index
        for edge, index in places[1]:
            edge._last = index

    def _candidates(self, x: float, z: float):
        return self._cells.get((math.floor(x * self._inv), math.floor(z * self._inv)), ())

    def _pick(self, hits: List[Tuple[float, bool, int]], y: Optional[float]) -> Tuple[float, bool, int]:
        if len(hits) == 1:
            return hits[0]
        low = min(h[0] for h in hits)
        high = max(h[0] for h in hits)
        if high - low > self.LEVEL_GAP:
            if y is None:
                level = low
            else:
                below = [h[0] for h in hits if h[0] <= y + self.REACH_UP]
                level = max(below) if below else low
            hits = [h for h in hits if abs(h[0] - level) <= self.LEVEL_GAP]
        decks = [h for h in hits if h[1]]
        if decks:
            return decks[0]
        return max(hits, key=lambda h: h[0])

    def query(
        self,
        x: float,
        z: float,
        include_features: bool = True,
        tyre: Optional[Tuple[float, float, float]] = None,
        y: Optional[float] = None,
    ) -> Optional[Tuple[float, bool, int]]:
        """``(height, on a paved deck, part index)`` under a point, or None."""
        near = self._candidates(x, z)
        if len(near) == 1:
            # One road about, as nearly everywhere: nothing to pick between.
            index = near[0]
            hit = self.parts[index].sample(x, z, include_features, tyre)
            return None if hit is None else (hit[0], hit[1], index)
        hits = []
        for index in near:
            hit = self.parts[index].sample(x, z, include_features, tyre)
            if hit is not None:
                hits.append((hit[0], hit[1], index))
        if not hits:
            return None
        return self._pick(hits, y)

    def height_at(self, x, z, include_features: bool = True, y: Optional[float] = None):
        hit = self.query(x, z, include_features, None, y)
        return None if hit is None else hit[0]

    # The bank of snow where a tyre was last asked about (see ``RoadSurface.last_bank``).
    last_bank = (0.0, 0.0)

    def contact_height(self, x, z, vx, vz, radius, y: Optional[float] = None):
        """Where a tyre rests (see ``RoadSurface.contact_height``); and sets ``last_bank``."""
        hit = self.query(x, z, True, (vx, vz, radius), y)
        self.last_bank = (0.0, 0.0) if hit is None else self.parts[hit[2]].last_bank
        return None if hit is None else hit[0]

    def open_ground(self, x: float, z: float, y: Optional[float] = None) -> bool:
        """Whether a point is beside a road on open ground (see ``RoadSurface.open_ground``)."""
        hit = self.query(x, z, False, None, y)
        return hit is not None and not hit[1] and self.parts[hit[2]].open_ground(x, z)

    def on_deck(self, x: float, z: float, y: Optional[float] = None) -> bool:
        hit = self.query(x, z, False, None, y)
        return bool(hit and hit[1])


@dataclass
class BuiltNetwork:
    """A network after it has been built into the terrain."""

    network: RoadNetwork
    edges: Dict[int, BuiltEdge]
    surface: NetworkSurface
    along_step: float
    road_friction: float


# ---------------------------------------------------------------------------
# Elevation design


def _sample_edge(terrain, edge: Edge, along_step: float) -> BuiltEdge:
    path_np = [np.array(p, dtype=float) for p in edge.path]
    centers, dirs, stations = smooth_centerline(path_np, along_step)
    eps = 1e-6
    ground = np.array(
        [
            terrain._height_from_grid(
                min(max(c[0], 0.0), terrain.width - eps), min(max(c[1], 0.0), terrain.height - eps)
            )
            for c in centers
        ],
        dtype=float,
    )
    return BuiltEdge(
        edge=edge,
        centers=centers,
        dirs=dirs,
        s=stations,
        ground=ground,
        surface_y=ground.copy(),
        pitch=np.full(len(stations), float(edge.spec.cross_pitch)),
        span_code=np.zeros(len(stations), dtype=int),
    )


def _free_design(built: BuiltEdge) -> None:
    """Elevation of a road on its own: follow the ground within the grade limit."""
    edge = built.edge
    lanes = _CLASS_LANES.get(edge.spec.road_class, 2)
    design = design_profile(
        built.ground, built.s, lanes, rng=path_rng(edge.path, 7002 + edge.id)
    )
    built.surface_y = design["profile"] + edge.spec.road_height


def _segment_crossing(a: np.ndarray, b: np.ndarray) -> Optional[Tuple[int, float, int, float]]:
    """First crossing of two polylines: segment index and fraction on each."""
    for i in range(len(a) - 1):
        p, r = a[i], a[i + 1] - a[i]
        q = b[:-1]
        s = b[1:] - b[:-1]
        denom = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(denom) > 1e-12
        if not ok.any():
            continue
        qp = q - p
        t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, denom, 1.0), -1.0)
        u = np.where(ok, (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / np.where(ok, denom, 1.0), -1.0)
        hit = np.where(ok & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0))[0]
        if hit.size:
            j = int(hit[0])
            return i, float(t[j]), j, float(u[j])
    return None


def _apply_lift(built: BuiltEdge, at: float, amount: float) -> None:
    """Raise (or lower) the road by ``amount`` around station ``at``."""
    ramp = 1.5 * abs(amount) / LIFT_GRADE
    dist = np.abs(built.s - at)
    built.surface_y = built.surface_y + amount * (1.0 - _ease((dist - LIFT_FLAT) / max(ramp, 1e-6)))


def _separate_crossings(network: RoadNetwork, built: Dict[int, BuiltEdge]) -> None:
    """Push crossing roads apart and put the upper one on a bridge."""
    for upper_id, lower_id in getattr(network, "crossings", ()):
        upper, lower = built[upper_id], built[lower_id]
        hit = _segment_crossing(upper.centers, lower.centers)
        if hit is None:
            continue
        i, t, j, u = hit
        s_up = float(upper.s[i] + t * (upper.s[i + 1] - upper.s[i]))
        s_lo = float(lower.s[j] + u * (lower.s[j + 1] - lower.s[j]))
        needed = lower.height_at(s_lo) + CLEARANCE + DECK_DEPTH - upper.height_at(s_up)
        if needed > 0.0:
            _apply_lift(upper, s_up, 0.5 * needed)
            _apply_lift(lower, s_lo, -0.5 * needed)
        # The bridge spans the lower road, its verges and the cut beside it.
        cos = abs(float(np.dot(upper.dirs[i], lower.dirs[j])))
        sin = max(math.sqrt(max(1.0 - cos * cos, 0.0)), 0.5)
        clear = lower.edge.spec.half_width + 9.0 + 2.0 * max(0.5 * needed, 0.0)
        half = clear / sin + upper.edge.spec.half_width * cos / sin
        upper.edge.spans.append(Span("bridge", s_up - half, s_up + half, over=lower_id))


def _tie(built: BuiltEdge, zone: Tuple[float, float], target: np.ndarray, length: float) -> None:
    """Hold the profile at ``target`` inside ``zone`` and ease back to its own outside."""
    lo, hi = zone
    inside = (built.s >= lo - 1e-6) & (built.s <= hi + 1e-6)
    if not inside.any():
        inside[int(np.argmin(np.abs(built.s - 0.5 * (lo + hi))))] = True
    first, last = np.where(inside)[0][[0, -1]]
    correction = np.zeros(len(built.s))
    correction[inside] = target[inside] - built.surface_y[inside]
    before = built.s < built.s[first]
    after = built.s > built.s[last]
    correction[before] = correction[first] * (1.0 - _ease((built.s[first] - built.s[before]) / length))
    correction[after] = correction[last] * (1.0 - _ease((built.s[after] - built.s[last]) / length))
    built.surface_y = built.surface_y + correction


def _attach_points(network: RoadNetwork, junction: Junction, leg_edge: Edge, end: str, side: int):
    """Where a leg meets its major: ``(major station, major offset)`` of the leg's end."""
    major = network.edges[junction.major]
    tip = leg_edge.path[0] if end == "start" else leg_edge.path[-1]
    return major.locate(tip)


def _tie_to_junctions(network: RoadNetwork, built: Dict[int, BuiltEdge]) -> None:
    """Bring legs and ramps to the height (and slope) of the road they join.

    Over the stretch where a road shares pavement with the one it joins (a
    junction's corners, a ramp's taper) it takes that road's surface exactly.
    A road joined at both ends (a ramp, a town block) runs smoothly from one
    to the other; a road joined at one end eases back to its own profile.
    """
    pins: Dict[int, List[Tuple[Tuple[float, float], np.ndarray]]] = {}
    for kind in ("ramp", "cross"):
        for junction in network.junctions.values():
            if junction.kind != kind:
                continue
            major = built[junction.major]
            for leg in junction.legs:
                b = built[leg.edge]
                edge = b.edge
                total = float(b.s[-1])
                at_start = leg.end == "start"
                reach = min(junction.taper if kind == "ramp" else junction.corner_radius, total)
                zone = (0.0, reach) if at_start else (total - reach, total)
                pins.setdefault(edge.id, []).append((zone, major.plane_heights(b.centers) - cfg.ROAD_EPS))
                if kind == "ramp":
                    # Alongside the major the ramp is part of the same slab,
                    # so it slopes the same way across.
                    k = int(np.argmin(np.abs(b.s - 0.5 * (zone[0] + zone[1]))))
                    left = np.array([-b.dirs[k][1], b.dirs[k][0]])
                    s_m, _ = major.edge.locate(b.centers[k])
                    towards = major.edge.point_at(s_m) - b.centers[k]
                    sign = 1.0 if float(np.dot(left, towards)) >= 0.0 else -1.0
                    edge.spec.cross_pitch_mode = "bank"
                    edge.spec.cross_pitch = sign * abs(major.edge.spec.cross_pitch)
                    b.pitch[:] = edge.spec.cross_pitch
                else:
                    tip = 0.0 if at_start else total
                    b.pitch = b.pitch * _ease(np.abs(b.s - tip) / PITCH_FADE)
    for eid, items in pins.items():
        b = built[eid]
        if len(items) >= 2:
            _run_between(b, sorted(items, key=lambda item: item[0][0])[:2])
        else:
            zone, target = items[0]
            _tie(b, zone, target, max(min(TIE_LENGTH, float(b.s[-1])), 10.0))


def _run_between(b: BuiltEdge, items) -> None:
    """Profile of a road pinned at both ends: a smooth run from one end to the other."""
    (zone_a, target_a), (zone_b, target_b) = items
    s = b.s
    in_a = s <= zone_a[1] + 1e-6
    in_b = s >= zone_b[0] - 1e-6
    if not in_a.any():
        in_a[0] = True
    if not in_b.any():
        in_b[-1] = True
    ia, ib = int(np.where(in_a)[0][-1]), int(np.where(in_b)[0][0])
    y = b.surface_y.copy()
    y[in_a] = target_a[in_a]
    y[in_b] = target_b[in_b]
    if ib > ia + 1:
        span = float(s[ib] - s[ia])

        def slope(target, i):
            lo, hi = max(i - 3, 0), min(i + 3, len(s) - 1)
            return float(np.clip((target[hi] - target[lo]) / max(s[hi] - s[lo], 1e-6), -0.07, 0.07))

        ha, hb = float(target_a[ia]), float(target_b[ib])
        ga, gb = slope(target_a, ia) * span, slope(target_b, ib) * span
        u = (s[ia:ib + 1] - s[ia]) / span
        u2, u3 = u * u, u * u * u
        y[ia:ib + 1] = (
            (2 * u3 - 3 * u2 + 1) * ha + (u3 - 2 * u2 + u) * ga
            + (-2 * u3 + 3 * u2) * hb + (u3 - u2) * gb
        )
    b.surface_y = y


def _both_ends_tied(edge: Edge) -> bool:
    return edge.start_junction is not None and edge.end_junction is not None


def _find_spans(network: RoadNetwork, built: BuiltEdge) -> None:
    """Turn deep fills into bridges and deep cuts into tunnels."""
    edge = built.edge
    if edge.spec.road_class == "ramp":
        return
    total = float(built.s[-1])
    keep_out = [
        (j.major_s - SPAN_JUNCTION_CLEAR, j.major_s + SPAN_JUNCTION_CLEAR)
        for j in network.junctions_on(edge.id)
    ]
    if edge.start_junction is not None:
        keep_out.append((0.0, SPAN_JUNCTION_CLEAR))
    if edge.end_junction is not None:
        keep_out.append((total - SPAN_JUNCTION_CLEAR, total))
    keep_out += [(sp.start_s - 20.0, sp.end_s + 20.0) for sp in edge.spans]
    height = built.surface_y - edge.spec.road_height - built.ground
    allowed = (built.s > SPAN_END_CLEAR) & (built.s < total - SPAN_END_CLEAR)
    for lo, hi in keep_out:
        allowed &= ~((built.s >= lo) & (built.s <= hi))

    def runs(mask):
        idx = np.where(mask)[0]
        if not idx.size:
            return []
        breaks = np.where(np.diff(idx) > 1)[0]
        starts = np.concatenate(([idx[0]], idx[breaks + 1]))
        ends = np.concatenate((idx[breaks], [idx[-1]]))
        return list(zip(starts.tolist(), ends.tolist()))

    # Only the deepest few: a road is mostly on the ground.
    for kind, depth, limit, min_len, most in (
        ("bridge", height, BRIDGE_MIN_FILL, BRIDGE_MIN_LENGTH, MAX_BRIDGES),
        ("tunnel", -height, TUNNEL_MIN_CUT, TUNNEL_MIN_LENGTH, MAX_TUNNELS),
    ):
        found = []
        for a, b in runs(allowed & (depth > limit)):
            length = float(built.s[b] - built.s[a])
            if min_len <= length <= SPAN_MAX_LENGTH:
                found.append((float(depth[a:b + 1].max()), a, b))
        for _, a, b in sorted(found, reverse=True)[:most]:
            edge.spans.append(Span(kind, float(built.s[a]), float(built.s[b])))


def _mark_spans(built: BuiltEdge) -> None:
    built.span_code[:] = 0
    for span in built.edge.spans:
        inside = (built.s >= span.start_s) & (built.s <= span.end_s)
        built.span_code[inside] = 1 if span.kind == "bridge" else 2


# ---------------------------------------------------------------------------
# Terrain


def _under_holes(terrain, built: Dict[int, BuiltEdge]) -> None:
    """Lower the ground under each deep hole in a road to below its floor, or it shows through.

    Only the ground under the pavement there: what is beside the road is as it was graded.
    """
    for b in built.values():
        holes = [f for f in getattr(b, "features", None) or () if float(f["height"]) < -cfg.GRADE_MIN_BED]
        if not holes:
            continue
        half = b.edge.spec.half_road
        reach = math.hypot(terrain.cell_size_x, terrain.cell_size_z)
        for f in holes:
            s = float(f["s"])
            i = int(np.clip(np.searchsorted(b.s, s), 0, len(b.s) - 1))
            if b.span_code[i] != 0:
                continue                                      # on a bridge, in a tunnel: no ground under it
            floor = float(np.interp(s, b.s, b.surface_y)) + float(f["height"]) - cfg.GRADE_MIN_BED - 0.03
            x, z = b.edge.offset_point(s, float(f["offset"]))
            size = 0.5 * math.hypot(float(f["length"]), float(f["width"])) + reach
            ix = np.arange(max(int((x - size) / terrain.cell_size_x), 0), min(int((x + size) / terrain.cell_size_x) + 2, terrain.res_x))
            iz = np.arange(max(int((z - size) / terrain.cell_size_z), 0), min(int((z + size) / terrain.cell_size_z) + 2, terrain.res_z))
            for a in ix:
                for c in iz:
                    px, pz = a * terrain.cell_size_x, c * terrain.cell_size_z
                    st, off = b.edge.locate((px, pz))
                    if abs(off) <= half and abs(st - s) <= size:
                        terrain.heights[a, c] = min(terrain.heights[a, c], floor)


def _grade_terrain(terrain, built: Dict[int, BuiltEdge], beside: float = 0.0) -> None:
    """Cut and fill the ground to meet every road at once.

    ``beside`` widens the level strip each road gets, for a town's sidewalks.
    """
    xs = np.arange(terrain.res_x) * terrain.cell_size_x
    zs = np.arange(terrain.res_z) * terrain.cell_size_z
    grid_x, grid_z = np.meshgrid(xs, zs, indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_z.ravel()])
    natural = terrain.heights.ravel().copy()
    cell_diag = math.hypot(terrain.cell_size_x, terrain.cell_size_z)

    weight_sum = np.zeros(len(points))
    delta_sum = np.zeros(len(points))
    weight_max = np.zeros(len(points))
    for b in built.values():
        spec = b.edge.spec
        on_ground = b.span_code == 0
        if on_ground.sum() < 2:
            continue
        centers = b.centers[on_ground]
        max_drop = math.tan(float(np.max(np.abs(b.pitch)))) * spec.half_road
        bed = max(spec.road_height, max_drop + cfg.GRADE_MIN_BED)
        formation = (b.surface_y - bed)[on_ground]
        # Level ground for a sidewalk, where the road has one outside a town.
        flat = spec.half_width + cell_diag + max(beside, spec.sidewalk + 0.5 if spec.sidewalk > 0.0 else 0.0)
        reach = flat + cfg.GRADE_BLEND_MAX
        dist, idx = cKDTree(centers).query(points, distance_upper_bound=reach)
        near = np.isfinite(dist)
        # A road shapes the ground beside it, not beyond where it leaves the
        # ground for a bridge or tunnel: the embankment ends square there.
        ground_idx = np.where(on_ground)[0]
        gap = np.diff(ground_idx) > 1
        no_ahead = np.zeros(len(ground_idx), dtype=bool)
        no_behind = np.zeros(len(ground_idx), dtype=bool)
        no_ahead[:-1] = gap     # last sample before a span
        no_behind[1:] = gap     # first sample after one
        dirs = b.dirs[on_ground]
        hit = np.where(near)[0]
        rel = points[hit] - centers[idx[hit]]
        along = np.einsum("ij,ij->i", rel, dirs[idx[hit]])
        beyond = (no_ahead[idx[hit]] & (along > 0.5)) | (no_behind[idx[hit]] & (along < -0.5))
        near[hit[beyond]] = False
        if not near.any():
            continue
        delta = formation[idx[near]] - natural[near]
        blend = np.clip(
            1.5 * np.abs(delta) / max(cfg.GRADE_MAX_SLOPE, 1e-6),
            cfg.GRADE_BLEND_MIN,
            cfg.GRADE_BLEND_MAX,
        )
        t = np.clip((dist[near] - flat) / blend, 0.0, 1.0)
        weight = 1.0 - t * t * (3.0 - 2.0 * t)
        # A road owns the ground under it: its weight grows without bound
        # there, so another road's distant slope cannot lift or sink it.
        strong = weight / (1.0 - weight + 1e-4)
        weight_sum[near] += strong
        delta_sum[near] += strong * delta
        weight_max[near] = np.maximum(weight_max[near], weight)
    heights = natural + weight_max * delta_sum / np.maximum(weight_sum, 1e-9)
    terrain.heights = heights.reshape(terrain.heights.shape)


def _stamp_friction(terrain, b: BuiltEdge, road_friction: float) -> None:
    spec = b.edge.spec
    offsets = np.linspace(-spec.half_width, spec.half_width, max(6, spec.lanes * 3 + 3))
    normals = np.column_stack([-b.dirs[:, 1], b.dirs[:, 0]])
    pts = b.centers[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    pts = pts.reshape(-1, 2)
    ok = (pts[:, 0] >= 0) & (pts[:, 0] <= terrain.width) & (pts[:, 1] >= 0) & (pts[:, 1] <= terrain.height)
    ix = np.clip((pts[ok, 0] / terrain.cell_size_x).astype(int), 0, terrain.res_x - 1)
    iz = np.clip((pts[ok, 1] / terrain.cell_size_z).astype(int), 0, terrain.res_z - 1)
    terrain.road_friction[ix, iz] = road_friction


# ---------------------------------------------------------------------------
# Lines interrupted at junctions


def _line_gaps(network: RoadNetwork, built: Dict[int, BuiltEdge]) -> None:
    for b in built.values():
        b.line_gaps = {"left": [], "right": [], "centre": []}
    for junction in network.junctions.values():
        major = built[junction.major]
        for leg in junction.legs:
            b = built[leg.edge]
            total = float(b.s[-1])
            side = "left" if leg.side > 0 else "right"
            if junction.kind == "ramp":
                # A dotted line separates the through lane from the ramp lane.
                tip = b.edge.path[0] if leg.end == "start" else b.edge.path[-1]
                far = b.edge.point_at(junction.taper if leg.end == "start" else total - junction.taper)
                s0 = major.edge.locate(tip)[0]
                s1 = major.edge.locate(far)[0]
                # ...and the pointed end of the ramp's pavement beyond its tip.
                s0 += RAMP_NOSE if s0 > s1 else -RAMP_NOSE
                s0 = min(max(s0, 0.0), float(major.s[-1]))
                major.line_gaps[side].append((min(s0, s1), max(s0, s1), "dotted"))
                zone = (0.0, junction.taper) if leg.end == "start" else (total - junction.taper, total)
                # The ramp's own line on the major's side starts after the taper.
                left = np.array([-b.dirs[0][1], b.dirs[0][0]])
                towards = major.edge.point_at(s0) - np.asarray(tip)
                inner = "left" if float(np.dot(left, towards)) >= 0.0 else "right"
                b.line_gaps[inner].append((zone[0], zone[1], None))
            else:
                half = b.edge.spec.half_road
                reach = half + junction.corner_radius
                major.line_gaps[side].append((junction.major_s - reach, junction.major_s + reach, None))
                major.line_gaps["centre"].append((junction.major_s - half, junction.major_s + half, None))
                r = junction.corner_radius
                if leg.end == "start":
                    edge_gap, centre_gap = (0.0, r, None), (0.0, 1.0, None)
                else:
                    edge_gap, centre_gap = (total - r, total, None), (total - 1.0, total, None)
                b.line_gaps["left"].append(edge_gap)
                b.line_gaps["right"].append(edge_gap)
                b.line_gaps["centre"].append(centre_gap)


# ---------------------------------------------------------------------------
# Entry point


def build_network(
    terrain,
    network: RoadNetwork,
    *,
    road_friction: float = 1.0,
    road_type: str = "asphalt",
    wear: Tuple[float, float] = (0.0, 0.0),
    along_step: Optional[float] = None,
) -> BuiltNetwork:
    """Design, grade and build collision surfaces for every road of ``network``.

    ``wear`` is ``(bump_amp, hole_amp)`` as in a single road plan.  Afterwards
    ``terrain.road_surface`` answers height queries for the whole network.
    """

    if along_step is None:
        along_step = 0.7 if network.total_length() < 5000.0 else 1.0
    built = {eid: _sample_edge(terrain, edge, along_step) for eid, edge in network.edges.items()}

    tied = {leg.edge for j in network.junctions.values() for leg in j.legs}
    for eid, b in built.items():
        _free_design(b)
    _separate_crossings(network, built)
    _tie_to_junctions(network, built)
    for eid, b in built.items():
        if eid not in tied or b.edge.spec.road_class != "ramp":
            _find_spans(network, b)
        _mark_spans(b)

    from .plan import generate_surface_features

    # The potholes and the like, before the ground is graded: it is cut low enough for the deepest.
    for b in built.values():
        spec = b.edge.spec
        if spec.road_class == "ramp":
            b.features = []
        else:
            b.features = generate_surface_features(
                b.edge.path, spec.lanes, spec.lane_width, road_type, wear[0], wear[1], spec.road_class
            )
    _grade_terrain(terrain, built, TOWN_SIDEWALK + 0.5 if network.template == "town" else 0.0)
    _under_holes(terrain, built)
    for b in built.values():
        _stamp_friction(terrain, b, road_friction)
    _line_gaps(network, built)

    parts: List[RoadSurface] = []
    order = [eid for eid in built if eid not in tied] + [eid for eid in built if eid in tied]
    for eid in order:
        b = built[eid]
        spec = b.edge.spec
        path_np = [np.array(p, dtype=float) for p in b.edge.path]
        pitch_s, pitch_v = b.s, b.pitch

        def pitch_profile(s_value: float, _s=pitch_s, _v=pitch_v) -> float:
            return float(np.interp(s_value, _s, _v))

        profile = _collect_profile(
            terrain,
            path_np,
            spec.half_road,
            spec.shoulder,
            spec.road_height,
            spec.cross_pitch,
            pitch_profile,
            spec.cross_pitch_mode,
            spec.ditch_width,
            spec.ditch_depth,
            along_step,
            0.0,
            design={"s": b.s, "surface": b.surface_y},
            spans=[(sp.kind, sp.start_s, sp.end_s) for sp in b.edge.spans],
        )
        flares = []
        conform = []
        total = float(b.s[-1])
        for jid, at, direction in (
            (b.edge.start_junction, 0.0, -1.0),
            (b.edge.end_junction, total, 1.0),
        ):
            if jid is None:
                continue
            junction = network.junctions[jid]
            plane = built[junction.major].plane_heights
            if junction.kind == "cross":
                flares.append((at, direction, junction.corner_radius))
                reach, fade = junction.corner_radius, CONFORM_FADE
            else:
                reach, fade = min(junction.taper, total), RAMP_CONFORM_FADE
            zone = (0.0, reach) if direction < 0 else (total - reach, total)
            conform.append((zone[0], zone[1], fade, plane))
        b.surface = RoadSurface(
            terrain, profile, b.features, use_mask=False, flares=flares, conform=conform
        )
        parts.append(b.surface)

    surface = NetworkSurface(parts)
    _sink_ground_at_junctions(terrain, network, built, surface)
    terrain.road_surface = surface
    terrain.road_design = None
    result = BuiltNetwork(
        network=network, edges=built, surface=surface, along_step=along_step,
        road_friction=road_friction,
    )
    terrain.road_network = result
    return result


def _sink_ground_at_junctions(terrain, network, built, surface, margin: float = 0.12) -> None:
    """Lower any ground that pokes through the pavement where roads join.

    A side road takes the through road's slope across its mouth, which the
    grading of each road on its own knows nothing about; on the uphill side
    that leaves the ground a little above the pavement.
    """
    from .mesh import _on_deck

    csx, csz = terrain.cell_size_x, terrain.cell_size_z
    heights = terrain.heights
    lower = np.zeros_like(heights)
    fractions = np.array([0.17, 0.5, 0.83])  # three probes across each cell
    # A town's corners are paved out to the building line.
    beside = SINK_BESIDE + (2.0 * TOWN_SIDEWALK + 4.0 if network.template == "town" else 0.0)
    for junction in network.junctions.values():
        major = built[junction.major]
        ramp = junction.kind == "ramp"
        # A ramp lies in the through road's plane for the whole of its taper.
        reach = junction.taper + 2.0 * RAMP_CONFORM_FADE + 20.0 if ramp else _mouth_reach(network, junction)
        reach += beside - SINK_BESIDE
        cx, cz = major.edge.point_at(junction.major_s)
        level = major.height_at(junction.major_s)
        i = np.arange(max(int((cx - reach) / csx), 0), min(int((cx + reach) / csx) + 1, terrain.res_x - 1))
        k = np.arange(max(int((cz - reach) / csz), 0), min(int((cz + reach) / csz) + 1, terrain.res_z - 1))
        if not len(i) or not len(k):
            continue
        ii, kk, uu, vv = (a.ravel() for a in np.meshgrid(i, k, fractions, fractions, indexing="ij"))
        x, z = (ii + uu) * csx, (kk + vv) * csz
        ground = (
            (heights[ii, kk] * (1 - uu) + heights[ii + 1, kk] * uu) * (1 - vv)
            + (heights[ii, kk + 1] * (1 - uu) + heights[ii + 1, kk + 1] * uu) * vv
        )
        # Only where there is pavement, and the ground is anywhere near it.
        points = np.column_stack([x, ground if ramp else np.full(len(x), level), z])
        paved = np.zeros(len(x), dtype=bool)
        for member in ([] if ramp else [major]) + [built[leg.edge] for leg in junction.legs]:
            paved |= _on_deck(member, points)
        close = np.ones(len(x), dtype=bool) if ramp else ground > level - 1.5
        known = []
        for n in np.where(paved & close)[0]:
            hit = surface.query(float(x[n]), float(z[n]), False, None, (float(ground[n]) if ramp else level) + 1.0)
            if hit is None or not hit[1]:
                continue
            known.append((x[n], z[n], hit[0]))
            over = float(ground[n]) - (hit[0] - margin)
            if over > 0.0:
                block = lower[ii[n]:ii[n] + 2, kk[n]:kk[n] + 2]
                np.maximum(block, over, out=block)
        # ...and beside it: the shoulder and verge that wrap round each corner
        # sit at about the pavement's height, so the ground just outside may
        # not stand above them either.  Further out it rises freely again.
        if known:
            known = np.asarray(known)
            near = np.where(~paved & close)[0]
            dist, idx = cKDTree(known[:, :2]).query(
                np.column_stack([x[near], z[near]]), distance_upper_bound=beside
            )
            for n, d, k in zip(near, dist, idx):
                if not np.isfinite(d):
                    continue
                limit = known[k, 2] - margin - SINK_SHOULDER_DROP + max(0.0, d - 0.5 * beside) * 0.5
                over = float(ground[n]) - limit
                if over > 0.0:
                    block = lower[ii[n]:ii[n] + 2, kk[n]:kk[n] + 2]
                    np.maximum(block, over, out=block)
    if lower.any():
        heights -= lower


def _mouth_reach(network, junction) -> float:
    from .junctions import mouth_half

    return mouth_half(network, junction) + junction.corner_radius + 8.0


__all__ = ["BuiltEdge", "BuiltNetwork", "NetworkSurface", "build_network"]
