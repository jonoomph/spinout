"""World layouts: what roads a world has and how they join.

Each template lays out a :class:`RoadNetwork` on a fresh terrain.  They share
the single-road generator (the winding bottom-to-top road), so every world
keeps the hills and bends; the templates add what crosses or leaves that road.

  country      one road, as before
  crossroad    that road plus one or two side roads crossing or joining it
  interchange  a highway with a diamond interchange over (or under) a cross road
  town         a grid of streets with signals and stop signs
  track        a flat, straight two-lane road for scenario tests (never drawn at random)
  track4       the same, four lanes and longer, for traffic
"""

from __future__ import annotations

import contextlib
import io
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..physics import Terrain
from . import plan as cfg
from .conventions import Convention, US
from .network import Edge, Junction, RoadNetwork, RoadSpec, resample, smooth_path

CELL_SIZE = 3.36   # m, terrain grid spacing kept the same for every map size

TEMPLATES = ("country", "crossroad", "interchange", "town")
TEMPLATE_WEIGHTS = (0.22, 0.30, 0.24, 0.24)


def make_terrain(width: float, height: float, rng, *, relief: float = 100.0, **kwargs) -> Terrain:
    """Terrain of the given size with the usual cell size."""
    res = int(round(width / CELL_SIZE)) + 1
    return Terrain(width=width, height=height, res=res, height_scale=relief, rng=rng, **kwargs)


# ---------------------------------------------------------------------------
# Road cross-sections


def _class_for_lanes(lanes: int) -> str:
    return next((c[0] for c in cfg.ROAD_CLASSES if lanes <= c[1]), cfg.ROAD_CLASSES[-1][0])


def random_spec(rng, lanes: Optional[int] = None, road_class: Optional[str] = None) -> RoadSpec:
    """A road cross-section with the same variety as the single-road generator."""
    if lanes is None:
        lanes = int(rng.integers(cfg.LANE_COUNT_MIN, cfg.LANE_COUNT_MAX + 1))
    base_class = _class_for_lanes(lanes)
    _, _, embank_lo, embank_hi = next(c for c in cfg.ROAD_CLASSES if c[0] == base_class)
    embankment = float(rng.uniform(embank_lo, embank_hi))
    if float(rng.random()) < cfg.RAISED_ROAD_CHANCE:
        embankment = float(rng.uniform(*cfg.RAISED_ROAD_HEIGHT))
    speed = {
        "rural": (30, 55),
        "arterial": (40, 55),
        "highway": (55, 75),
    }[base_class]
    return RoadSpec(
        road_class=road_class or base_class,
        lanes=lanes,
        lane_width=float(rng.uniform(cfg.LANE_WIDTH_MIN, cfg.LANE_WIDTH_MAX)),
        shoulder=float(rng.uniform(cfg.SHOULDER_MIN, cfg.SHOULDER_MAX)),
        cross_pitch=math.radians(float(rng.uniform(cfg.CROSS_PITCH_MIN_DEG, cfg.CROSS_PITCH_MAX_DEG))),
        embankment=embankment,
        ditch_width=float(rng.uniform(cfg.DITCH_WIDTH_MIN, cfg.DITCH_WIDTH_MAX)),
        ditch_depth=float(rng.uniform(cfg.DITCH_DEPTH_MIN, cfg.DITCH_DEPTH_MAX)),
        speed_mph=int(rng.integers(speed[0] // 5, speed[1] // 5 + 1)) * 5,
    )


def side_road_spec(rng, lanes: int = 2) -> RoadSpec:
    return RoadSpec(
        road_class="rural",
        lanes=lanes,
        lane_width=float(rng.uniform(2.9, 3.4)),
        shoulder=float(rng.uniform(0.2, 1.2)),
        cross_pitch=math.radians(float(rng.uniform(1.0, 2.5))),
        embankment=float(rng.uniform(0.0, 0.15)),
        ditch_width=float(rng.uniform(1.5, 3.0)),
        ditch_depth=float(rng.uniform(0.25, 0.7)),
        speed_mph=int(rng.integers(5, 10)) * 5,
    )


def ramp_spec(rng) -> RoadSpec:
    return RoadSpec(
        road_class="ramp",
        lanes=1,
        lane_width=float(rng.uniform(4.0, 4.6)),
        shoulder=float(rng.uniform(0.8, 1.5)),
        cross_pitch=math.radians(2.0),
        cross_pitch_mode="bank",
        embankment=float(rng.uniform(0.2, 0.5)),
        ditch_width=float(rng.uniform(2.0, 3.5)),
        ditch_depth=float(rng.uniform(0.3, 0.8)),
        speed_mph=int(rng.integers(5, 8)) * 5,
        one_way=True,
    )


def street_spec(rng, lanes: int = 2) -> RoadSpec:
    return RoadSpec(
        road_class="street" if lanes <= 2 else "arterial",
        lanes=lanes,
        lane_width=float(rng.uniform(3.0, 3.5)),
        shoulder=float(rng.uniform(0.3, 0.7)),
        cross_pitch=math.radians(float(rng.uniform(1.0, 2.0))),
        embankment=float(rng.uniform(0.0, 0.08)),
        ditch_width=1.5,
        ditch_depth=0.25,
        speed_mph=25 if lanes <= 2 else int(rng.integers(6, 8)) * 5,
    )


# ---------------------------------------------------------------------------
# Paths


def winding_road(terrain, rng, spec: RoadSpec) -> List[Tuple[float, float]]:
    """The single-road generator's path: bottom of the map to the top."""
    with contextlib.redirect_stdout(io.StringIO()):
        path = cfg._generate_bottom_to_top(terrain, rng, spec.lanes, spec.lane_width, spec.shoulder)
    return [(float(p[0]), float(p[1])) for p in path]


def hermite_path(p0, d0, p1, d1, step: float = 2.0, reach: float = 0.45) -> List[Tuple[float, float]]:
    """Smooth curve leaving ``p0`` along ``d0`` and arriving at ``p1`` along ``d1``."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    m0 = np.asarray(d0, dtype=float) * dist * reach * 3.0
    m1 = np.asarray(d1, dtype=float) * dist * reach * 3.0
    t = np.linspace(0.0, 1.0, max(8, int(dist / 1.0)))[:, None]
    t2, t3 = t * t, t * t * t
    pts = (
        (2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0
        + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1
    )
    return resample(pts, step)


def _keep_inside(path, terrain) -> List[Tuple[float, float]]:
    """The part of a path that lies on the map: from where it enters to where it first leaves."""
    kept: List[Tuple[float, float]] = []
    slack = 1.0  # rounding at the very edge is not "leaving"
    for x, z in path:
        inside = -slack <= x <= terrain.width + slack and -slack <= z <= terrain.height + slack
        if inside:
            kept.append((float(min(max(x, 0.0), terrain.width)), float(min(max(z, 0.0), terrain.height))))
        elif len(kept) > 5:
            break
        else:
            kept = []
    return kept


def _min_radius(path) -> float:
    arr = np.asarray(path, dtype=float)
    d = np.diff(arr, axis=0)
    seg = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    turn = np.abs(np.diff(np.unwrap(np.arctan2(d[:, 0], d[:, 1]))))
    kappa = turn / (0.5 * (seg[1:] + seg[:-1]))
    return 1.0 / max(float(kappa.max()) if len(kappa) else 0.0, 1e-9)


def _opened_out(course: np.ndarray, radius: float) -> np.ndarray:
    """A bottom-to-top road with its bends opened out to ``radius`` metres or more."""
    from scipy.ndimage import gaussian_filter1d

    step = max(float(np.median(np.diff(course[:, 1]))), 0.1)
    out = course
    for metres in (0.0, 30.0, 50.0, 80.0, 120.0, 180.0, 260.0, 380.0, 550.0, 800.0):
        if metres:
            out = np.column_stack((gaussian_filter1d(course[:, 0], metres / step, mode="nearest"), course[:, 1]))
        if _min_radius(out[::5]) >= radius:
            break
    return out


def _clear_curve(p0, d0, p1, d1, keep_off: Edge, gap: float):
    """The gentlest curve from ``p0`` to ``p1`` that stays ``gap`` metres off a road."""
    best, best_score = None, -1.0
    for reach in (0.33, 0.4, 0.26, 0.48, 0.2):
        curve = hermite_path(p0, d0, p1, d1, reach=reach)
        radius = _min_radius(curve)
        clear = all(abs(keep_off.locate(p)[1]) >= gap for p in curve[4:-4:3])
        score = min(radius, 40.0) + (100.0 if clear else 0.0)
        if score > best_score:
            best, best_score = curve, score
    return best


def _side_road_path(major: Edge, s: float, side: int, terrain, rng, lead: float = 28.0):
    """A side road from the edge of ``major`` out to the edge of the map."""
    spec = major.spec
    out = major.left_at(s) * side
    start = major.point_at(s) + out * spec.half_road
    # Leave square to the major, then wander to whichever map edge it faces.
    points = [start, start + out * lead]
    target_x = 0.0 if out[0] < 0 else terrain.width
    pos = points[-1].copy()
    heading = out.copy()
    while 20.0 < pos[0] < terrain.width - 20.0 and len(points) < 40:
        swing = float(rng.normal(0.0, 0.25))
        cos, sin = math.cos(swing), math.sin(swing)
        heading = np.array([heading[0] * cos - heading[1] * sin, heading[0] * sin + heading[1] * cos])
        # Keep heading for the map edge rather than turning back.
        toward = np.array([1.0 if target_x > 0 else -1.0, 0.0])
        heading = heading + 0.35 * toward
        heading /= np.linalg.norm(heading)
        pos = pos + heading * 45.0
        pos[1] = min(max(pos[1], 40.0), terrain.height - 40.0)
        points.append(pos.copy())
    points[-1][0] = target_x
    # A point halfway along the lead keeps the first metres square to the major.
    points.insert(1, start + out * (0.5 * lead))
    return _keep_inside(smooth_path(points, 2.0, rounds=3), terrain)


def _clear_of(path, edge: Edge, beyond: float, gap: float) -> bool:
    """True if ``path`` stays ``gap`` metres from ``edge`` once ``beyond`` metres along."""
    arr = np.asarray(path, dtype=float)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    for point in arr[s > beyond][::4]:
        if abs(edge.locate(point)[1]) < gap:
            return False
    return True


# ---------------------------------------------------------------------------
# Terrain features


def _carve_band(terrain, rng, amount: float, width: float) -> None:
    """Add a valley (negative ``amount``) or ridge across the map."""
    z0 = float(rng.uniform(0.3, 0.7)) * terrain.height
    slope = float(rng.uniform(-0.35, 0.35))
    wave = float(rng.uniform(10.0, 30.0))
    period = float(rng.uniform(150.0, 320.0))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    xs = np.arange(terrain.res_x) * terrain.cell_size_x
    zs = np.arange(terrain.res_z) * terrain.cell_size_z
    grid_x, grid_z = np.meshgrid(xs, zs, indexing="ij")
    line_z = z0 + slope * (grid_x - 0.5 * terrain.width) + wave * np.sin(grid_x / period * 2 * math.pi + phase)
    dist = (grid_z - line_z) / math.sqrt(1.0 + slope * slope)
    terrain.heights = terrain.heights + amount * np.exp(-((dist / width) ** 2))


def add_landform(terrain, rng, valley_chance: float = 0.3, ridge_chance: float = 0.2) -> Optional[str]:
    """Sometimes cut a valley (for a bridge) or raise a ridge (for a tunnel)."""
    roll = float(rng.random())
    if roll < valley_chance:
        _carve_band(terrain, rng, -float(rng.uniform(8.0, 13.0)), float(rng.uniform(22.0, 40.0)))
        return "valley"
    if roll < valley_chance + ridge_chance:
        _carve_band(terrain, rng, float(rng.uniform(16.0, 24.0)), float(rng.uniform(45.0, 80.0)))
        return "ridge"
    return None


# ---------------------------------------------------------------------------
# Templates


def country(rng, convention: Convention = US, **terrain_kwargs):
    terrain = make_terrain(400.0, 1200.0, rng, **terrain_kwargs)
    landform = add_landform(terrain, rng)
    network = RoadNetwork(template="country")
    spec = random_spec(rng)
    if landform == "ridge" and spec.lanes < 2:
        spec.lanes = 2
    road = network.add_edge(winding_road(terrain, rng, spec), spec, name="main road")
    network.entries = [(road.id, 1)]
    return terrain, network


def track(rng, convention: Convention = US, lanes: int = 2, length: float = 760.0, speed_mph: int = 30,
          **terrain_kwargs):
    """A flat, straight road down the middle of the map: the ground for scenario tests."""
    terrain_kwargs.pop("relief", None)
    terrain = make_terrain(200.0, length + 40.0, rng, relief=0.0, **terrain_kwargs)
    network = RoadNetwork(template="track")
    spec = random_spec(rng, lanes=lanes)
    spec.speed_mph, spec.embankment = speed_mph, 0.0
    middle = 0.5 * terrain.width
    path = [(middle, float(z)) for z in np.arange(20.0, length + 20.0 + 1e-6, 2.0)]
    road = network.add_edge(path, spec, name="track")
    network.entries = [(road.id, 1)]
    return terrain, network


def _pick_stations(rng, lo: float, hi: float, count: int, gap: float) -> List[float]:
    stations: List[float] = []
    for _ in range(60):
        if len(stations) >= count:
            break
        s = float(rng.uniform(lo, hi))
        if all(abs(s - other) >= gap for other in stations):
            stations.append(s)
    return sorted(stations)


def crossroad(rng, convention: Convention = US, **terrain_kwargs):
    terrain = make_terrain(520.0, 1200.0, rng, **terrain_kwargs)
    add_landform(terrain, rng, valley_chance=0.15, ridge_chance=0.0)
    network = RoadNetwork(template="crossroad")
    spec = random_spec(rng, lanes=int(rng.integers(1, 5)))
    if spec.lanes < 2:
        spec.lanes = 2
    spec.embankment = min(spec.embankment, 0.5)
    major = network.add_edge(winding_road(terrain, rng, spec), spec, name="main road")
    network.entries = [(major.id, 1)]

    count = 1 if float(rng.random()) < 0.45 else 2
    for s in _pick_stations(rng, 320.0, major.length - 260.0, count, 320.0):
        four_way = float(rng.random()) < 0.6
        sides = [1, -1] if four_way else [1 if float(rng.random()) < 0.5 else -1]
        roll = float(rng.random())
        busy = spec.lanes >= 3
        if roll < (0.45 if busy else 0.12):
            control = "signal"
        elif roll < (0.6 if busy else 0.3):
            control = "all_way"
        else:
            control = "stop"
        junction = network.add_junction(
            "cross", major, s, control=control,
            corner_radius=float(rng.uniform(5.5, 8.0)), seed=int(rng.integers(0, 2**31)),
        )
        leg_spec = side_road_spec(rng)
        for side in sides:
            for _ in range(8):
                path = _side_road_path(major, s, side, terrain, rng)
                if len(path) >= 30 and _clear_of(path, major, 40.0, spec.half_width + 25.0):
                    break
            else:
                continue
            leg = network.add_edge(path, RoadSpec(**vars(leg_spec)), name="side road")
            network.attach(junction, leg, "start", side)
            network.entries.append((leg.id, -1))
        if not junction.legs:
            del network.junctions[junction.id]
    return terrain, network


def interchange(rng, convention: Convention = US, **terrain_kwargs):
    terrain = make_terrain(860.0, 1400.0, rng, **terrain_kwargs)
    network = RoadNetwork(template="interchange")
    spec = random_spec(rng, lanes=int(rng.choice([4, 6])), road_class="highway")
    spec.embankment = float(rng.uniform(0.4, 0.9))
    spec.speed_mph = int(rng.integers(11, 15)) * 5
    spec.shoulder = max(spec.shoulder, 1.0)
    # Slide the highway towards the middle of the map: an interchange needs
    # room on both sides for its ramps and the cross road.
    # ...and drawn for its speed: bends a car can hold the limit round in comfort (2 m/s^2
    # sideways), not ones it must brake to half the limit for.
    course = _opened_out(np.array(winding_road(terrain, rng, spec)), (spec.speed_mph * 0.44704) ** 2 / 2.0)
    middle = float(np.median(course[len(course) // 3: 2 * len(course) // 3, 0]))
    shift = float(np.clip(
        0.5 * terrain.width - middle,
        40.0 - course[:, 0].min(),
        terrain.width - 40.0 - course[:, 0].max(),
    ))
    course[:, 0] += shift
    highway = network.add_edge([tuple(p) for p in course], spec, name="highway")
    network.entries = [(highway.id, 1)]

    # The cross road runs side to side through a point on the highway.
    # Put the interchange on the straightest stretch near the middle of the map.
    probe = np.linspace(0.0, highway.length, int(highway.length / 10.0))
    heads = np.unwrap([math.atan2(*highway.direction_at(float(v), span=5.0)) for v in probe])
    bend = np.abs(np.diff(heads))
    candidates = np.linspace(0.42, 0.6, 10) * highway.length + float(rng.uniform(-8.0, 8.0))
    wiggle = [float(bend[(probe[:-1] > c - 340.0) & (probe[:-1] < c + 340.0)].sum()) for c in candidates]
    # ...and away from the sides of the map, so the cross road has room to run.
    for i, c in enumerate(candidates):
        x = float(highway.point_at(float(c))[0])
        wiggle[i] += 100.0 * max(0.0, 270.0 - min(x, terrain.width - x)) / 270.0
    s_cross = float(candidates[int(np.argmin(wiggle))])
    centre = highway.point_at(s_cross)
    along = highway.direction_at(s_cross, span=20.0)
    across = np.array([along[1], -along[0]])  # to the right of the highway
    cross_spec = side_road_spec(rng, lanes=2 if float(rng.random()) < 0.75 else 3)
    cross_spec.speed_mph = int(rng.integers(7, 10)) * 5
    cross_spec.road_class = "arterial"
    room = min(float(centre[0]), terrain.width - float(centre[0]))
    reach = float(np.clip(room - 90.0, 115.0, 150.0))
    west = [np.array([0.0, centre[1] - across[1] / max(across[0], 0.3) * centre[0] + float(rng.uniform(-60, 60))])]
    east = [np.array([terrain.width, centre[1] + across[1] / max(across[0], 0.3) * (terrain.width - centre[0]) + float(rng.uniform(-60, 60))])]
    for end in (west[0], east[0]):
        end[1] = min(max(end[1], 40.0), terrain.height - 40.0)
    waypoints = west + [centre - across * reach, centre, centre + across * reach] + east
    straight = resample([centre - across * reach, centre + across * reach], 2.0)
    lead_in = smooth_path([waypoints[0], centre - across * (reach + 40.0), centre - across * reach], 2.0, rounds=4)
    lead_out = smooth_path([centre + across * reach, centre + across * (reach + 40.0), waypoints[-1]], 2.0, rounds=4)
    cross = network.add_edge(
        _keep_inside(lead_in[:-1] + straight + lead_out[1:], terrain), cross_spec, name="cross road"
    )
    network.entries.append((cross.id, 1))
    if float(rng.random()) < 0.5:
        network.crossings.append((highway.id, cross.id))
    else:
        network.crossings.append((cross.id, highway.id))

    s_x = cross.locate(centre)[0]
    ramp_reach = float(rng.uniform(80.0, 100.0))   # ramp terminals this far from the highway
    ramp_run = float(rng.uniform(270.0, 320.0))    # ramps leave or join this far along it
    taper = float(rng.uniform(60.0, 85.0))
    roll = float(rng.random())
    control = "signal" if roll < 0.3 else ("all_way" if roll < 0.45 else "stop")
    side = convention.side_sign  # -1: ramps on the right of each direction

    # ``quadrant`` = (direction of travel on the highway, before or after the cross road)
    for travel in (1, -1):
        hw_side = side * travel            # which side of the highway edge this direction's ramps are on
        x_station = s_x + (-hw_side) * ramp_reach
        terminal = network.add_junction(
            "cross", cross, x_station, control=control,
            corner_radius=float(rng.uniform(7.0, 9.0)), seed=int(rng.integers(0, 2**31)),
        )
        for leaving in (True, False):
            r_spec = ramp_spec(rng)
            offset = hw_side * (spec.half_road + r_spec.half_road)
            # Off-ramps leave before the cross road, on-ramps join after it.
            before = leaving
            s_far = s_cross - travel * ramp_run if before else s_cross + travel * ramp_run
            s_near = s_far + travel * taper if before else s_far - travel * taper
            # Travelled from the highway on an off-ramp, towards it on an on-ramp.
            lane_from, lane_to = (s_far, s_near) if before else (s_near, s_far)
            lane = [
                highway.offset_point(s, offset)
                for s in np.linspace(lane_from, lane_to, max(2, int(taper / 2.0)))
            ]
            # Which side of the cross road this ramp meets, and facing which way.
            x_dir = cross.direction_at(x_station, span=10.0)
            x_left = np.array([-x_dir[1], x_dir[0]])
            hw_dir = highway.direction_at(s_near, span=10.0) * travel
            from_side = -1.0 if float(np.dot(x_left, hw_dir)) > 0 else 1.0   # off-ramp arrives from behind
            leg_side = int(from_side if before else -from_side)
            tip = cross.point_at(x_station) + x_left * leg_side * cross_spec.half_road
            into = -x_left * leg_side          # pointing at the cross road
            # Between the taper and the cross road the ramp is laid out beside
            # the highway (so it follows the highway's bends and never strays
            # onto it), swinging out to where it meets the cross road.
            pre = tip - into * 22.0
            # First the ramp parts from the highway, still following its bends...
            part = float(rng.uniform(55.0, 75.0))
            o_part = offset + hw_side * float(rng.uniform(11.0, 15.0))
            s_swing = s_near + travel * part if before else s_near - travel * part
            count = max(4, int(part / 2.0))
            u = np.linspace(0.0, 1.0, count)
            ease = u * u
            if before:
                swing_s = s_near + (s_swing - s_near) * u
                swing_o = offset + (o_part - offset) * ease
            else:
                swing_s = s_swing + (s_near - s_swing) * u
                swing_o = offset + (o_part - offset) * ease[::-1]
            swing = [tuple(p) for p in highway.points_at(swing_s, swing_o)]
            lane_pts = [tuple(p) for p in lane]
            if before:
                heading = np.subtract(swing[-1], swing[-2])
                heading = heading / np.linalg.norm(heading)
                # ...then it curves across to meet the cross road square on.
                link = _clear_curve(swing[-1], heading, pre, into, highway, spec.half_width + 6.0)
                path = lane_pts[:-1] + swing + link[1:] + resample([pre, tip], 2.0)[1:]
                ramp = network.add_edge(resample(path, 2.0), r_spec, name="off-ramp")
                split = network.add_junction("ramp", highway, s_far, control="none", taper=taper)
                network.attach(split, ramp, "start", int(hw_side))
                network.attach(terminal, ramp, "end", leg_side)
            else:
                heading = np.subtract(swing[1], swing[0])
                heading = heading / np.linalg.norm(heading)
                link = _clear_curve(pre, -into, swing[0], heading, highway, spec.half_width + 6.0)
                path = resample([tip, pre], 2.0)[:-1] + link + swing[1:] + lane_pts[1:]
                ramp = network.add_edge(resample(path, 2.0), r_spec, name="on-ramp")
                merge = network.add_junction("ramp", highway, s_far, control="yield", taper=taper)
                network.attach(terminal, ramp, "start", leg_side)
                network.attach(merge, ramp, "end", int(hw_side))
    return terrain, network


def town(rng, convention: Convention = US, **terrain_kwargs):
    terrain = make_terrain(560.0, 780.0, rng, relief=35.0, **terrain_kwargs)
    network = RoadNetwork(template="town")

    avenues: List[Edge] = []
    x = float(rng.uniform(55.0, 80.0))
    main = None
    while x < terrain.width - 55.0:
        lanes = 2
        if main is None and float(rng.random()) < 0.5 and 120.0 < x < terrain.width - 120.0:
            lanes = int(rng.choice([3, 4]))
        spec = street_spec(rng, lanes)
        drift = float(rng.uniform(-18.0, 18.0))
        knots = [
            (x + drift * t + float(rng.uniform(-5.0, 5.0)) * (0 < t < 1), terrain.height * t)
            for t in np.linspace(0.0, 1.0, 6)
        ]
        avenue = network.add_edge(smooth_path(knots, 2.0, rounds=3), spec, name="avenue")
        if lanes > 2:
            main = avenue
        avenues.append(avenue)
        network.entries.append((avenue.id, 1))
        x += float(rng.uniform(98.0, 128.0)) + (lanes - 2) * 3.0

    z = float(rng.uniform(85.0, 120.0))
    rows: List[float] = []
    while z < terrain.height - 80.0:
        rows.append(z)
        z += float(rng.uniform(92.0, 130.0))

    for z in rows:
        spec = street_spec(rng, 2)
        stations = []
        for avenue in avenues:
            base = avenue.locate((avenue.point_at(z)[0], z))[0] + float(rng.uniform(-5.0, 5.0))
            stations.append(base)
        junctions: List[Junction] = []
        for avenue, s in zip(avenues, stations):
            roll = float(rng.random())
            busy = avenue.spec.lanes > 2
            if roll < (0.75 if busy else 0.25):
                control = "signal"
            elif roll < (0.9 if busy else 0.6):
                control = "all_way"
            else:
                control = "stop"
            junctions.append(
                network.add_junction(
                    "cross", avenue, s, control=control,
                    corner_radius=float(rng.uniform(5.5, 7.0)), seed=int(rng.integers(0, 2**31)),
                )
            )
        # West stub, the blocks between avenues, east stub.
        for i in range(len(avenues) + 1):
            if 0 < i < len(avenues) and float(rng.random()) < 0.1:
                continue  # a block with no through street
            left = avenues[i - 1] if i > 0 else None
            right = avenues[i] if i < len(avenues) else None
            points = []
            if left is None:
                points.append(np.array([0.0, z + float(rng.uniform(-6.0, 6.0))]))
            else:
                out = -left.left_at(stations[i - 1])           # east of a northbound avenue
                a = left.point_at(stations[i - 1]) + out * left.spec.half_road
                points += [a, a + out * 16.0]
            if right is None:
                points.append(np.array([terrain.width, z + float(rng.uniform(-6.0, 6.0))]))
            else:
                out = right.left_at(stations[i])                # west of it
                b = right.point_at(stations[i]) + out * right.spec.half_road
                points += [b + out * 16.0, b]
            path = _keep_inside(smooth_path(points, 2.0), terrain)
            street = network.add_edge(path, RoadSpec(**vars(spec)), name="street")
            if left is not None:
                network.attach(junctions[i - 1], street, "start", -1)
            if right is not None:
                network.attach(junctions[i], street, "end", 1)
            if left is None:
                network.entries.append((street.id, 1))
    return terrain, network


BUILDERS: Dict[str, Callable] = {
    "country": country,
    "crossroad": crossroad,
    "interchange": interchange,
    "town": town,
    "track": track,
    "track4": lambda rng, convention=US, **kw: track(rng, convention, lanes=4, length=1500.0, speed_mph=45, **kw),
}


def generate_world(rng, template: Optional[str] = None, convention: Convention = US, **terrain_kwargs):
    """Make a terrain and lay out a road network on it.

    Returns ``(terrain, network)``.  ``template`` picks the layout; left out,
    one is drawn at random.
    """
    if template is None:
        template = str(rng.choice(TEMPLATES, p=TEMPLATE_WEIGHTS))
    from . import testworlds

    if testworlds.is_test_world(template):
        # Made by hand, for tests: nothing about it is drawn.
        return testworlds.build(template, convention, **terrain_kwargs)
    if template not in BUILDERS:
        raise ValueError(f"unknown world template {template!r}")
    return BUILDERS[template](rng, convention, **terrain_kwargs)


__all__ = ["TEMPLATES", "generate_world", "make_terrain", "random_spec"]
