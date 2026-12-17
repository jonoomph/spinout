"""Where buildings stand: along roads, in rows down a town's streets, and out in the fields."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import Building, BuildingModel, make_models, sample
from .render import baked

Occupied = List[Tuple[float, float, float]]

# What stands where, and how often.
COUNTRY_HOMES = (("house", 0.6), ("farmhouse", 0.22), ("shack", 0.18))
ROADSIDE = (("store", 0.26), ("strip", 0.16), ("small", 0.36), ("warehouse", 0.22))
FIELDS = (("farmhouse", 0.34), ("barn", 0.14), ("shack", 0.2), ("warehouse", 0.14), ("house", 0.18))
TOWN = (("store", 0.36), ("small", 0.2), ("apartment", 0.17), ("skyscraper", 0.06), ("strip", 0.08), ("house", 0.13))
DOWNTOWN = (("apartment", 0.4), ("small", 0.3), ("skyscraper", 0.3))


def _draw(models: Sequence[BuildingModel], table, rng) -> Building:
    names = [name for name, _ in table]
    weights = np.array([w for _, w in table], dtype=float)
    name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
    if name == "strip":
        return sample(models, "store", rng, wide=True)
    return sample(models, name, rng)


def _radius(b: Building) -> float:
    return 0.6 * math.hypot(b.width, b.depth)


def _corners(b: Building, center, rotation: float, shares=(-0.5, 0.5)) -> List[Tuple[float, float]]:
    cos, sin = math.cos(rotation), math.sin(rotation)
    return [(center[0] + u * b.width * cos + v * b.depth * sin, center[1] - u * b.width * sin + v * b.depth * cos)
            for u in shares for v in shares]


def _ground(terrain, b: Building, center, rotation: float) -> Optional[float]:
    """Where its door stands, or None if the ground there is too steep or off the map.

    The door is at the highest of its corners: the walls reach down into the
    ground on the low side, and nothing is buried on the high side.
    """
    heights = [float(terrain.get_height(x, z)) for x, z in (*_corners(b, center, rotation), center)]
    if not np.isfinite(heights).all() or max(heights) - min(heights) > b.max_slope:
        return None
    return max(heights) + 0.05


def _inside(terrain, center, radius: float) -> bool:
    margin = radius + 3.0
    return margin < center[0] < terrain.width - margin and margin < center[1] < terrain.height - margin


def _overlaps(occupied: Occupied, center, radius: float, padding: float) -> bool:
    return any((center[0] - x) ** 2 + (center[1] - z) ** 2 < (radius + r + padding) ** 2 for x, z, r in occupied)


def _stand(terrain, b: Building, center, rotation: float, padding: float, occupied: Occupied,
           radius: Optional[float] = None, clear: Optional[Callable] = None) -> Optional[Building]:
    radius = _radius(b) if radius is None else radius
    if not _inside(terrain, center, _radius(b)) or _overlaps(occupied, center, radius, padding):
        return None
    if clear is not None and not clear(b, center, rotation):
        return None
    base = _ground(terrain, b, center, rotation)
    if base is None:
        return None
    occupied.append((center[0], center[1], radius))
    b.center, b.rotation, b.base_height = (float(center[0]), float(center[1])), float(rotation), base
    return b


def _stations(path, spacing: Tuple[float, float], start: float, rng):
    """Points down a line: ``(point, unit tangent)`` every ``spacing`` or so metres."""
    pts = np.asarray(path, dtype=float)
    if len(pts) < 2:
        return
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = np.concatenate([[0.0], np.cumsum(seg)])
    pos = start
    while pos < total[-1]:
        i = int(np.clip(np.searchsorted(total, pos, side="right") - 1, 0, len(seg) - 1))
        if seg[i] > 1e-6:
            t = (pos - total[i]) / seg[i]
            yield pts[i] + (pts[i + 1] - pts[i]) * t, (pts[i + 1] - pts[i]) / seg[i]
        pos += float(rng.uniform(*spacing))


def _half_road(plan: Dict) -> float:
    return 0.5 * float(plan.get("lane_width", 3.2)) * int(plan.get("lanes", 2)) + float(plan.get("shoulder", 0.6))


def _along_road(terrain, models, path, plan: Dict, rng, occupied: Occupied, clear=None) -> List[Building]:
    """Homes on both sides of a country road, and here and there a business."""
    out: List[Building] = []
    half = _half_road(plan)
    for point, tangent in _stations(path, (18.0, 28.0), 35.0, rng):
        normal = np.array([-tangent[1], tangent[0]])
        for side in (-1.0, 1.0):
            if rng.random() < 0.35:
                continue
            b = _draw(models, COUNTRY_HOMES, rng)
            away = normal * side
            centre = point + away * (half + rng.uniform(5.0, 14.0) + 0.5 * b.depth) + tangent * rng.uniform(-4.0, 4.0)
            placed = _stand(terrain, b, centre, math.atan2(-away[0], -away[1]), 1.8, occupied, clear=clear)
            if placed:
                out.append(placed)
    for point, tangent in _stations(path, (28.0, 42.0), 45.0, rng):
        normal = np.array([-tangent[1], tangent[0]])
        away = normal * (-1.0 if rng.random() < 0.5 else 1.0)
        b = _draw(models, ROADSIDE, rng)
        setback = half + rng.uniform(8.0, 20.0) + 0.5 * b.depth + (4.0 if b.width > 16.0 else 0.0)
        centre = point + away * setback + tangent * rng.uniform(-6.0, 6.0)
        placed = _stand(terrain, b, centre, math.atan2(-away[0], -away[1]), 2.5, occupied, clear=clear)
        if placed:
            out.append(placed)
    return out


def _in_fields(terrain, models, table, rng, occupied: Occupied, count: int, clear=None, keep_off=None) -> List[Building]:
    """Buildings away from any road: farms with their barns, sheds, a shack."""
    out: List[Building] = []
    for _ in range(count):
        for _ in range(20):
            b = _draw(models, table, rng)
            radius = _radius(b)
            centre = (float(rng.uniform(radius + 4.0, terrain.width - radius - 4.0)),
                      float(rng.uniform(radius + 4.0, terrain.height - radius - 4.0)))
            if keep_off is not None and not keep_off(b, centre):
                continue
            rotation = float(rng.uniform(0.0, math.tau))
            placed = _stand(terrain, b, centre, rotation, 3.5, occupied, clear=clear)
            if not placed:
                continue
            out.append(placed)
            if placed.kind == "farmhouse":
                # A farm has its barn across the yard.
                for _ in range(6):
                    barn = sample(models, "barn", rng)
                    angle = rotation + float(rng.uniform(1.6, 4.7))
                    reach = float(rng.uniform(16.0, 28.0))
                    at = (centre[0] + reach * math.sin(angle), centre[1] + reach * math.cos(angle))
                    stood = _stand(terrain, barn, at, rotation + float(rng.choice([0.0, 0.5 * math.pi])), 2.0, occupied, clear=clear)
                    if stood:
                        out.append(stood)
                        break
            break
    return out


def _result(models, buildings: List[Building]) -> Dict[str, object]:
    return {"vertices": baked(models, buildings), "instances": buildings, "models": list(models),
            "palette": None, "noise_scale": 0.0}


def generate_buildings(terrain, road_points: Optional[Sequence[Tuple[float, float]]], plan: Optional[Dict],
                       rng: Optional[np.random.Generator] = None) -> Dict[str, object]:
    """Buildings for one road across open country."""
    rng = rng or np.random.default_rng()
    models = make_models(rng)
    occupied: Occupied = []
    out: List[Building] = []
    if road_points and plan:
        out += _along_road(terrain, models, road_points, plan, rng, occupied)
    path = np.asarray(road_points, dtype=float) if road_points else None
    half = _half_road(plan or {})

    def keep_off(b: Building, centre) -> bool:
        if path is None or len(path) < 2:
            return True
        return float(np.min(np.hypot(path[:, 0] - centre[0], path[:, 1] - centre[1]))) > half + max(12.0, b.depth)

    count = int(max(6, min(20, terrain.width * terrain.height / 25000)))
    out += _in_fields(terrain, models, FIELDS, rng, occupied, count, keep_off=keep_off)
    return _result(models, out)


SIGHT_CLEAR = 1.5           # m kept clear about a stop sign, a traffic light, and the way one looks to it


def _sights(built, furniture) -> np.ndarray:
    """Points ``(n, 2)`` no building may stand on: every stop sign and traffic light, and the straight
    line to each light from where the cars it is for stop.  (Across from the foot of a T the light
    stands where a house would like to.)"""
    if furniture is None:
        return np.zeros((0, 2))
    from ..roads.junctions import approach_for

    points = [np.array([[sign.position[0], sign.position[2]]]) for sign in furniture.signs if sign.ref is not None]
    network = built.network
    for head in furniture.heads:
        at = np.array([head.position[0], head.position[2]])
        approach = approach_for(network, network.junctions[head.ref[1]], head.ref[2], head.ref[3])
        line = np.asarray(network.edges[approach.edge].point_at(approach.line_s), dtype=float)[:2]
        points.append(line + np.linspace(0.0, 1.0, max(int(np.hypot(*(at - line))), 1) + 1)[:, None] * (at - line))
    return np.vstack(points) if points else np.zeros((0, 2))


def _road_clearance(built, margin: float = 1.5, sights: Optional[np.ndarray] = None):
    """A test for "is this footprint clear of every road?", and of ``sights`` (see :func:`_sights`)."""
    from scipy.spatial import cKDTree

    points, reach = [], []
    for b in built.edges.values():
        step = max(1, int(2.0 / max(built.along_step, 0.1)))
        pts = b.centers[::step]
        points.append(pts)
        reach.append(np.full(len(pts), b.edge.spec.half_width + margin + b.edge.spec.sidewalk))
    reach = np.concatenate(reach) + 1.0
    if sights is not None and len(sights):
        points.append(sights)
        reach = np.concatenate([reach, np.full(len(sights), SIGHT_CLEAR)])
    points = np.vstack(points)
    tree = cKDTree(points)
    widest = float(reach.max())

    def clear(b: Building, center, rotation: float) -> bool:
        # Every point of every road near by, against the footprint itself.  (A few points of the
        # footprint against the road is not enough: a street can run between them, through a
        # building wider than the street.)
        near = tree.query_ball_point(np.asarray(center, dtype=float)[:2], 0.5 * math.hypot(b.width, b.depth) + widest)
        if not near:
            return True
        cos, sin = math.cos(rotation), math.sin(rotation)
        dx, dz = points[near, 0] - center[0], points[near, 1] - center[1]
        # As ``_corners`` lays the footprint out: its width along (cos, -sin), its depth along (sin, cos).
        across = np.maximum(np.abs(dx * cos - dz * sin) - 0.5 * b.width, 0.0)
        along = np.maximum(np.abs(dx * sin + dz * cos) - 0.5 * b.depth, 0.0)
        return bool(np.all(np.hypot(across, along) > reach[near]))

    return clear


def generate_network_buildings(terrain, built, rng: Optional[np.random.Generator] = None,
                               furniture=None) -> Dict[str, object]:
    """Buildings for a road network.

    Country roads get scattered homes, farms and roadside businesses.  A
    town's streets are lined closely on both sides, so buildings hide what is
    round the corner.  Nothing is placed on, or right beside, any road, nor where it would
    hide a traffic light of ``furniture`` from those it is for.
    """
    rng = rng or np.random.default_rng()
    models = make_models(rng)
    network = built.network
    occupied: Occupied = []
    clear = _road_clearance(built, sights=_sights(built, furniture))
    out: List[Building] = []
    town = network.template == "town"
    for edge_built in built.edges.values():
        edge = edge_built.edge
        spec = edge.spec
        if spec.road_class == "ramp":
            continue
        if not town:
            if spec.road_class == "highway":
                continue
            plan = {"lane_width": spec.lane_width, "lanes": spec.lanes, "shoulder": spec.shoulder}
            out += _along_road(terrain, models, edge.path, plan, rng, occupied, clear=clear)
            continue
        # A town street: a row of fronts on each side, each as wide as its building.
        for side in (-1.0, 1.0):
            pos = float(rng.uniform(8.0, 16.0))
            while pos < edge.length - 8.0:
                b = _draw(models, TOWN, rng)
                b.max_slope = max(b.max_slope, 4.0)
                at = pos + 0.5 * b.width
                pos += b.width + float(rng.uniform(1.0, 5.0))
                if at >= edge.length or rng.random() < 0.08:
                    continue
                normal = edge.left_at(at) * side
                setback = spec.half_width + float(rng.uniform(3.0, 5.0)) + 0.5 * b.depth
                point = edge.point_at(at)
                centre = (float(point[0] + normal[0] * setback), float(point[1] + normal[1] * setback))
                placed = _stand(terrain, b, centre, math.atan2(-normal[0], -normal[1]), 0.3, occupied,
                                radius=0.42 * math.hypot(b.width, b.depth), clear=clear)
                if placed:
                    out.append(placed)
    area = terrain.width * terrain.height
    if town:
        out += _in_fields(terrain, models, DOWNTOWN, rng, occupied, 6, clear=clear)
    else:
        out += _in_fields(terrain, models, FIELDS, rng, occupied, int(max(6, min(24, area / 25000))), clear=clear)
    return _result(models, out)


__all__ = ["generate_buildings", "generate_network_buildings"]
