"""Lane closures: where they go, and the cones and barrels that mark them.

A closure shuts one lane of a multi-lane road for a stretch.  The route keeps
out of it (see ``route._lane_plan``); the cones are for the eye only.
"""

from __future__ import annotations

import zlib
from typing import List, Tuple

import numpy as np

from .conventions import Convention, US
from .network import Closure, RoadNetwork

CLOSURE_TAPER = 45.0        # m of cones leading traffic out of the lane
CLOSURE_CHANCE = 0.6        # a world with a suitable road has roadworks this often
JUNCTION_CLEAR = 240.0      # m kept between a closure and any junction or ramp
END_CLEAR = 200.0           # ...and the ends of the road
BARREL_SPACING = 9.0
CONE_SPACING = 4.5

ORANGE = (0.95, 0.42, 0.08, 1.0)
WHITE = (0.93, 0.93, 0.9, 1.0)
RUBBER = (0.12, 0.12, 0.12, 1.0)


def network_seed(network: RoadNetwork) -> int:
    """A number fixed by the layout of the roads, for choices that must not disturb other draws."""
    first = network.edges[min(network.edges)]
    data = np.round(np.asarray(first.path[:: max(1, len(first.path) // 16)], dtype=float), 2).tobytes()
    return zlib.crc32(data)


def plan_closures(network: RoadNetwork, convention: Convention = US, seed: int | None = None) -> List[Closure]:
    """Choose this world's lane closures (possibly none).  Same roads, same closures."""
    from .route import travel_lanes

    rng = np.random.default_rng(network_seed(network) if seed is None else seed)
    closures: List[Closure] = []
    if network.template.startswith("track"):
        return closures                    # a scenario track has only what its level puts there
    if rng.random() > CLOSURE_CHANCE:
        return closures
    candidates = []
    for edge in network.edges.values():
        spec = edge.spec
        if spec.road_class == "ramp" or spec.one_way:
            continue
        if min(spec.lanes_each_way()) < 2 or edge.length < 2.0 * END_CLEAR + 80.0:
            continue
        keep_out = [(j.major_s - JUNCTION_CLEAR, j.major_s + JUNCTION_CLEAR) for j in network.junctions_on(edge.id)]
        keep_out += [(sp.start_s - 60.0, sp.end_s + 60.0) for sp in edge.spans]
        for upper, lower in network.crossings:
            if edge.id in (upper, lower):
                keep_out.append((0.0, 0.0))  # spans above already cover the bridge itself
        candidates.append((edge, keep_out))
    rng.shuffle(candidates)
    for edge, keep_out in candidates[:2]:
        for _ in range(12):
            length = float(rng.uniform(60.0, 140.0))
            lo = float(rng.uniform(END_CLEAR, max(END_CLEAR + 1.0, edge.length - END_CLEAR - length)))
            hi = lo + length
            if hi > edge.length - END_CLEAR:
                continue
            if any(lo - CLOSURE_TAPER < b and hi + CLOSURE_TAPER > a for a, b in keep_out):
                continue
            # Mostly on the side a drive starts on, so it is usually met.
            direction = 1 if rng.random() < 0.8 else -1
            lanes = travel_lanes(edge.spec, direction, convention)
            lane = lanes[0] if rng.random() < 0.4 else lanes[-1]
            start, end = (lo, hi) if direction > 0 else (hi, lo)
            closures.append(Closure(edge.id, direction, float(lane), start, end))
            break
        if closures and rng.random() < 0.5:
            break
    return closures


def closure_markers(built, closure: Closure, convention: Convention = US) -> List[Tuple[float, float, str]]:
    """Where the cones and barrels of one closure stand: ``(station, offset, kind)`` on its edge."""
    from .route import travel_lanes

    b = built.edges[closure.edge]
    spec = b.edge.spec
    d = closure.direction
    lanes = travel_lanes(spec, d, convention)
    others = [o for o in lanes if abs(o - closure.lane) > 1e-6]
    toward = 1.0 if (np.mean(others) if others else 0.0) > closure.lane else -1.0
    half = 0.5 * spec.lane_width
    line = closure.lane + toward * (half - 0.25)      # just inside the closed lane
    far = closure.lane - toward * (half - 0.3)
    length = abs(closure.end_s - closure.start_s)
    out = []
    # Cones lead diagonally across the lane, then barrels run along its edge.
    for k in np.arange(0.0, CLOSURE_TAPER + 1e-6, CONE_SPACING):
        f = k / CLOSURE_TAPER
        out.append((closure.start_s - d * (CLOSURE_TAPER - k), (far + (line - far) * f) * d, "cone"))
    for k in np.arange(BARREL_SPACING, length, BARREL_SPACING):
        out.append((closure.start_s + d * k, line * d, "barrel"))
    for k in range(4):
        f = k / 3.0
        out.append((closure.end_s + d * 3.0 * k, (line + (far - line) * f) * d, "cone"))
    return [(float(np.clip(s, 0.0, b.edge.length)), float(o), kind) for s, o, kind in out]


def build_roadworks(built, convention: Convention = US) -> np.ndarray:
    """Cones and barrels of every closure, as ``x y z nx ny nz r g b a`` triangles."""
    parts = []
    for closure in getattr(built.network, "closures", []):
        b = built.edges[closure.edge]
        for s, offset, kind in closure_markers(built, closure, convention):
            x, z = b.edge.offset_point(s, offset)
            base = np.array([x, b.surface_height(s, offset) + 0.01, z])
            parts.append(cone(base) if kind == "cone" else barrel(base))
    return np.vstack(parts).astype("f4") if parts else np.zeros((0, 10), dtype="f4")


def cone(base) -> np.ndarray:
    """A traffic cone standing at ``base``, as triangles."""
    from .streetscape import _lathe

    return np.vstack([
        _lathe(base, [(0.2, 0.0), (0.2, 0.035)], 4, RUBBER, turn=0.785),
        _lathe(base, [(0.14, 0.035), (0.09, 0.36)], 7, ORANGE),
        _lathe(base, [(0.09, 0.36), (0.07, 0.5)], 7, WHITE),
        _lathe(base, [(0.07, 0.5), (0.03, 0.72), (0.0, 0.72)], 7, ORANGE),
    ])


def barrel(base) -> np.ndarray:
    """A striped roadworks barrel standing at ``base``, as triangles."""
    from .streetscape import _lathe

    bands = [(0.0, 0.3, ORANGE), (0.3, 0.45, WHITE), (0.45, 0.65, ORANGE), (0.65, 0.8, WHITE), (0.8, 1.0, ORANGE)]
    parts = [_lathe(base, [(0.27, y0), (0.26, y1)], 8, colour) for y0, y1, colour in bands]
    parts.append(_lathe(base, [(0.26, 1.0), (0.0, 1.02)], 8, ORANGE))
    return np.vstack(parts)


__all__ = ["CLOSURE_TAPER", "barrel", "build_roadworks", "closure_markers", "cone", "network_seed", "plan_closures"]
