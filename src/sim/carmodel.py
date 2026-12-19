"""A simple car body for each car, and where its sensors are mounted.

Every car in ``data/cars.json`` gets a body in one of four generic shapes
(sedan, coupe, SUV, pickup), sized from its own length, width, height,
wheelbase and wheels:

    model = car_model(car)
    model.triangles         # (n, 10) x y z, normal, r g b a: the painted body
    model.edges             # (m, 3) pairs of points: the same body as wire
    model.mounts["camera"]  # top centre of the windscreen, behind the glass
    model.mounts["radar"]   # front edge of the hood, on the centre line
    model.mounts["lidar"]   # centre of the roof, on top

All of it is in the car's own frame (x right, y up, z forward, origin at the
centre of gravity, as ``car.body``).  ``body_vertices``, ``wheel_vertices``
and ``wire_vertices`` give the same things placed in the world for drawing,
and ``mount_pose`` gives a mount's position there.

The body is a row of cross-sections from nose to tail joined by flat panels:
enough for a hood, a windscreen, a roof, wheel arches, lights and glass, and
no more.  The shape is for looking at and for the sensors to sit on; the
physics still treats the car as the box of its outer dimensions.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .fast import cross

SENSORS = ("camera", "radar", "lidar")


@dataclass(frozen=True)
class BodyStyle:
    """The side view of a body, as shares of its length and height.

    Lengths ``t_*`` run from 0 at the nose to 1 at the tail; heights are
    shares of the roof height above the ground.

      hood_front, hood_rear: height of the hood at the nose and at the windscreen
      t_cowl, t_ws: where the windscreen starts and where it meets the roof
      t_roof_end, t_deck: where the roof ends and where the rear window ends
      deck_h, tail_h: height at the foot of the rear window and at the tail
      front_overhang: share of the body beyond the axles that is ahead of the front one
      tumble: how far the side glass leans in at the roof [m]
      pillars: where the roof pillars between the side windows stand, as
        shares of the way from ``t_ws`` to ``t_roof_end``
      bed: an open load bed behind the cab (drawn covered)
      glazed_to: how far back the side windows run, as a share of the way
        from ``t_ws`` to ``t_roof_end`` (under 1 for a panel van)
      lamp_w, lamp_h: width of a headlight as a share of half the nose, and
        its height [m] on a body 1.4 m tall
      tail: tail lights as ``"wide"`` blocks, a full-width ``"bar"`` or
        ``"tall"`` stacks at the corners
    """

    name: str
    hood_front: float
    hood_rear: float
    t_cowl: float
    t_ws: float
    t_roof_end: float
    t_deck: float
    deck_h: float
    tail_h: float
    front_overhang: float = 0.47
    tumble: float = 0.16
    pillars: Tuple[float, ...] = (0.5,)
    bed: bool = False
    glazed_to: float = 1.0
    lamp_w: float = 0.48
    lamp_h: float = 0.11
    tail: str = "wide"


STYLES: Dict[str, BodyStyle] = {
    "sedan": BodyStyle("sedan", 0.52, 0.64, 0.26, 0.42, 0.70, 0.86, 0.70, 0.66),
    "coupe": BodyStyle("coupe", 0.52, 0.63, 0.31, 0.47, 0.64, 0.90, 0.70, 0.66, front_overhang=0.45, pillars=()),
    "suv": BodyStyle("suv", 0.56, 0.64, 0.23, 0.35, 0.90, 0.975, 0.66, 0.60, tumble=0.11, pillars=(0.36, 0.72)),
    "pickup": BodyStyle("pickup", 0.58, 0.65, 0.21, 0.31, 0.52, 0.545, 0.69, 0.69, front_overhang=0.5, tumble=0.10,
                        pillars=(0.52,), bed=True),
    # Shapes for traffic (``src/sim/actors``); no car in ``data/cars.json`` uses them yet.
    "hatchback": BodyStyle("hatchback", 0.54, 0.66, 0.27, 0.43, 0.86, 0.97, 0.68, 0.62, tumble=0.14, pillars=(0.45,)),
    "wagon": BodyStyle("wagon", 0.52, 0.64, 0.25, 0.40, 0.90, 0.975, 0.68, 0.62, pillars=(0.38, 0.72)),
    "crossover": BodyStyle("crossover", 0.56, 0.66, 0.25, 0.39, 0.84, 0.96, 0.68, 0.62, tumble=0.13,
                           pillars=(0.42, 0.78)),
    "minivan": BodyStyle("minivan", 0.52, 0.62, 0.16, 0.33, 0.93, 0.985, 0.62, 0.56, tumble=0.09,
                         pillars=(0.30, 0.66), tail="tall"),
    "van": BodyStyle("van", 0.50, 0.56, 0.12, 0.22, 0.975, 0.995, 0.62, 0.58, tumble=0.07, pillars=(),
                     glazed_to=0.2, tail="tall"),
}

# Which shape each category of ``data/cars.json`` gets ("body_style" in a
# car's own entry overrides it).
CATEGORY_STYLE = {
    "economy": "sedan", "mid_size_sedan": "sedan", "full_size_sedan": "sedan",
    "sports_car": "coupe", "full_size_SUV": "suv", "truck": "pickup",
}

PAINTS = (
    (0.13, 0.30, 0.58),   # blue
    (0.72, 0.74, 0.77),   # silver
    (0.50, 0.08, 0.09),   # dark red
    (0.90, 0.90, 0.88),   # white
    (0.78, 0.12, 0.08),   # red
    (0.16, 0.17, 0.19),   # graphite
    (0.12, 0.36, 0.26),   # green
    (0.85, 0.62, 0.10),   # amber
)
GLASS = (0.10, 0.14, 0.18, 1.0)
DARK = (0.07, 0.07, 0.08, 1.0)
TRIM = (0.16, 0.16, 0.17, 1.0)
HEADLIGHT = (0.95, 0.95, 0.85, 1.0)
TAILLIGHT = (0.75, 0.05, 0.04, 1.0)
# A turn signal's lamp, lit: amber, one over, which the car's shaders take for a lamp that
# shines by itself rather than a colour lit by the sun (any colour over one is such a lamp,
# lit as brightly as it is over one: see ``light_lamps``).
SIGNAL_LIT = (2.0, 1.58, 1.06)
PLATE = (0.88, 0.88, 0.84, 1.0)
TYRE = (0.06, 0.06, 0.065, 1.0)
RIM = (0.66, 0.67, 0.70, 1.0)
SENSOR = (0.10, 0.10, 0.11, 1.0)

ARCH_GAP = 0.06          # clearance of a wheel arch around its tyre [m]
WHEEL_SIDES = 18


@dataclass
class CarModel:
    """A car's body and sensor mounts in the car's own frame.  See the module docstring."""

    style: BodyStyle
    paint: Tuple[float, float, float]
    triangles: np.ndarray
    edges: np.ndarray
    mounts: Dict[str, np.ndarray]
    # One wheel about its hub, axle along x: triangles ``(n, 10)`` as the body.
    wheel: np.ndarray = field(default_factory=lambda: np.zeros((0, 10), dtype="f4"))
    # Nose and tail of the body along z, for anything that needs its extent.
    nose_z: float = 0.0
    tail_z: float = 0.0
    indices: np.ndarray | None = None
    inside_indices: np.ndarray | None = None
    _compact: CarModel | None = field(default=None, init=False, repr=False)


class _Mesh:
    """Flat-shaded triangles with outward normals taken from their winding."""

    def __init__(self) -> None:
        self.rows: List[np.ndarray] = []

    def tri(self, a, b, c, colour) -> None:
        a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
        normal = cross(c - a, b - a)
        size = np.linalg.norm(normal)
        if size < 1e-9:
            return
        normal /= size
        for p in (a, b, c):
            self.rows.append(np.concatenate([p, normal, colour]))

    def quad(self, a, b, c, d, colour) -> None:
        self.tri(a, b, c, colour)
        self.tri(a, c, d, colour)

    def box(self, centre, size, colour) -> None:
        cx, cy, cz = centre
        hx, hy, hz = (0.5 * s for s in size)
        p = [np.array([cx + sx * hx, cy + sy * hy, cz + sz * hz])
             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        # Corners are indexed by (x, y, z) bits; each face is wound to face out.
        for face in ((4, 6, 7, 5), (0, 1, 3, 2), (2, 3, 7, 6), (0, 4, 5, 1), (1, 5, 7, 3), (0, 2, 6, 4)):
            self.quad(*(p[i] for i in face), colour)

    def cylinder(self, base, radius: float, height: float, colour, sides: int = 12) -> None:
        angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
        ring = [np.array([base[0] + radius * math.sin(a), base[1], base[2] + radius * math.cos(a)]) for a in angles]
        up = np.array([0.0, height, 0.0])
        top = np.asarray(base, dtype=float) + up
        for i in range(sides):
            a, b = ring[i], ring[(i + 1) % sides]
            self.quad(a, a + up, b + up, b, colour)
            self.tri(top, b + up, a + up, colour)

    def array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, 10), dtype="f4")
        return np.asarray(self.rows, dtype="f4")


def random_paint(seed=None) -> Tuple[float, float, float]:
    """A paint colour for a drive: the same each time for a seed, any colour of the wheel.

    About one car in three is white, silver, grey or black, as on the road; the rest are
    a colour, from deep and dark to bright.
    """
    import colorsys

    rng = np.random.default_rng(None if seed is None else [int(seed) & 0xFFFFFFFF, 4177])
    if rng.random() < 0.3:
        value = float(rng.choice([0.90, 0.72, 0.45, 0.16, 0.07]) * rng.uniform(0.9, 1.05))
        tint = colorsys.hsv_to_rgb(float(rng.random()), 0.06, 1.0)
        return tuple(float(min(value * c, 1.0)) for c in tint)
    return tuple(float(c) for c in colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.5, 0.92)),
                                                         float(rng.uniform(0.28, 0.88))))


def _paint(car) -> Tuple[float, float, float]:
    chosen = getattr(car, "paint", None)
    if chosen is not None:
        return tuple(float(c) for c in chosen[:3])
    return PAINTS[zlib.crc32(str(getattr(car, "model_name", "")).encode()) % len(PAINTS)]


def _style(car) -> BodyStyle:
    name = getattr(car, "body_style", None) or CATEGORY_STYLE.get(getattr(car, "category", ""), "sedan")
    if isinstance(name, BodyStyle):
        return name
    return STYLES.get(name, STYLES["sedan"])


@lru_cache(maxsize=256)
def _wheel_mesh(radius: float, width: float) -> np.ndarray:
    """A tyre on a rim, hub at the origin and axle along x."""
    mesh = _Mesh()
    half = 0.5 * width
    rim_r = 0.62 * radius
    angles = np.linspace(0.0, 2.0 * math.pi, WHEEL_SIDES, endpoint=False)

    def at(x, r, a):
        return np.array([x, r * math.cos(a), r * math.sin(a)])

    for i, a in enumerate(angles):
        b = angles[(i + 1) % WHEEL_SIDES]
        # Tread, wound to face away from the axle.
        mesh.quad(at(-half, radius, a), at(half, radius, a), at(half, radius, b), at(-half, radius, b), TYRE)
        # Spokes: every third slice of the rim is dark, so that turning shows.
        rim = TRIM if i % 3 == 0 else RIM
        for side in (-1.0, 1.0):
            x, inset = side * half, side * (half - 0.025)
            wall = [at(x, radius, a), at(x, radius, b), at(x, rim_r, b), at(x, rim_r, a)]
            disc = [at(inset, rim_r, a), at(inset, rim_r, b), np.array([inset, 0.0, 0.0])]
            if side > 0:
                wall.reverse()
                disc.reverse()
            mesh.quad(*wall, TYRE)
            mesh.tri(*disc, rim)
    return mesh.array()


def build_car_model(car, sensors: Iterable[str] = ()) -> CarModel:
    """Build the body of ``car``; ``sensors`` names the ones to draw fitted
    (``"radar"``, ``"lidar"``).  The mounts are there either way."""
    style = _style(car)
    paint = _paint(car)
    body = (*paint, 1.0)
    dims = car.dimensions
    length, half_width, height = float(dims["length"]), 0.5 * float(dims["width"]), float(dims["height"])
    ground = -float(car.cg_height_m)
    floor = ground + float(car.ground_clearance)
    front = [w for w in car.wheels if w.is_front]
    rear = [w for w in car.wheels if not w.is_front]
    front_z, rear_z = float(front[0].rel_pos[2]), float(rear[0].rel_pos[2])
    wheel_r = float(front[0].radius)
    hub_y = ground + wheel_r
    track_half = max(abs(float(w.rel_pos[0])) for w in car.wheels)
    tyre = float(car.tire_width)

    # The body sits over its axles, not over the centre of gravity.
    overhang = max(length - (front_z - rear_z), 0.2)
    nose_z = front_z + style.front_overhang * overhang
    tail_z = nose_z - length
    arch_r = wheel_r + ARCH_GAP
    arches = [((nose_z - z) / length, arch_r / length) for z in (front_z, rear_z)]

    def y_at(share):
        return ground + share * height

    top_pts = [(0.0, style.hood_front), (style.t_cowl, style.hood_rear), (style.t_ws, 1.0),
               (style.t_roof_end, 0.99), (style.t_deck, style.deck_h), (1.0, style.tail_h)]
    belt_pts = [(0.0, style.hood_front - 0.05), (style.t_cowl, style.hood_rear - 0.03),
                (style.t_deck, style.deck_h - 0.03), (1.0, style.tail_h - 0.05)]
    plan_pts = [(0.0, 0.80), (0.05, 0.93), (0.14, 1.0), (0.86, 1.0), (0.96, 0.94), (1.0, 0.84)]
    floor_pts = [(0.0, 0.10), (0.07, 0.0), (0.93, 0.0), (1.0, 0.12)]
    # How much of a cabin there is over the body here: 0 over hood and trunk, 1 under the roof.
    cabin_pts = [(style.t_cowl, 0.0), (style.t_ws, 1.0), (style.t_roof_end, 1.0), (style.t_deck, 0.0)]

    def interp(points, t):
        xs, ys = zip(*points)
        return float(np.interp(t, xs, ys))

    def arch_height(t, inside=None):
        """Height of the underside here: the floor, or the top of a wheel arch."""
        y_floor = floor + interp(floor_pts, t)
        for centre, reach in arches:
            dz = (t - centre) * length
            within = abs(dz) < arch_r - 1e-6 if inside is None else (inside and abs(t - centre) <= reach + 1e-9)
            if within:
                return max(hub_y + math.sqrt(max(arch_r ** 2 - dz ** 2, 0.0)), y_floor)
        return y_floor

    def section(t, inside=None) -> np.ndarray:
        """The right half of the cross-section at ``t``: eight (x, y) points, floor to roof."""
        y_floor = floor + interp(floor_pts, t)
        y_top = y_at(interp(top_pts, t))
        y_belt = min(y_at(interp(belt_pts, t)), y_top - 0.03)
        cabin = interp(cabin_pts, t)
        w_max = half_width * interp(plan_pts, t)
        w_belt = w_max - 0.03
        w_roof = w_belt - (0.09 + (style.tumble - 0.09) * cabin)
        w_low = w_max - 0.04
        w_in = min(track_half - 0.5 * tyre - 0.04, w_low - 0.02)
        y_arch = min(arch_height(t, inside), y_belt - 0.08)
        y_mid = min(max(y_at(0.38), y_arch + 0.05), y_belt - 0.03)
        crown = 0.02 + 0.015 * cabin
        return np.array([
            [0.0, y_floor], [w_in, y_floor], [w_in, y_arch], [w_low, y_arch],
            [w_max, y_mid], [w_belt, y_belt], [w_roof, y_top], [0.0, y_top + crown],
        ])

    # Side windows start part of the way up the windscreen and end part of the
    # way down the rear window, with the pillars standing between them.
    side_from = style.t_cowl + 0.45 * (style.t_ws - style.t_cowl)
    side_to = style.t_deck - 0.45 * (style.t_deck - style.t_roof_end)
    roof_span = style.t_roof_end - style.t_ws
    pillar_half = 0.035 / length
    pillars = [style.t_ws + p * roof_span for p in style.pillars]
    glass_end = min(side_to, style.t_ws + style.glazed_to * roof_span) if style.glazed_to < 1.0 else side_to

    stations: List[Tuple[float, int, object]] = []      # (t, order, inside)
    key_ts = {p[0] for pts in (top_pts, belt_pts, plan_pts, floor_pts) for p in pts} | {side_from, side_to, glass_end}
    for p in pillars:
        key_ts |= {p - pillar_half, p + pillar_half}
    edge_ts = []
    for centre, reach in arches:
        edge_ts += [centre - reach, centre + reach]
        stations += [(centre - reach, 0, False), (centre - reach, 1, True),
                     (centre + reach, 0, True), (centre + reach, 1, False)]
        key_ts |= {centre + f * reach for f in (-0.75, -0.4, 0.0, 0.4, 0.75)}
    for t in sorted(key_ts):
        if 0.0 <= t <= 1.0 and all(abs(t - e) > 1e-4 for e in edge_ts):
            stations.append((t, 0, None))
    stations.sort(key=lambda s: (s[0], s[1]))

    rings, ts = [], []
    for t, _, inside in stations:
        half = section(t, inside)
        z = nose_z - t * length
        right = [np.array([x, y, z]) for x, y in half]
        left = [np.array([-x, y, z]) for x, y in half[-2:0:-1]]
        rings.append(right + left)
        ts.append(t)
    count = len(rings[0])       # 14 points round each ring

    def band_colour(band: int, t: float):
        """Colour of the panel between ring points ``band`` and ``band + 1`` at ``t``."""
        side = band if band < 7 else 13 - band       # the same panel on either side
        if side <= 2:
            return DARK
        if side == 5:
            glazed = side_from < t < glass_end and all(abs(t - p) > pillar_half for p in pillars)
            return GLASS if glazed else body
        if side == 6:
            if style.t_cowl < t < style.t_ws or style.t_roof_end < t < style.t_deck:
                return GLASS
            if style.bed and t > style.t_deck + 0.02:
                return TRIM
        return body

    mesh = _Mesh()
    for k in range(len(rings) - 1):
        t_mid = 0.5 * (ts[k] + ts[k + 1])
        for i in range(count):
            j = (i + 1) % count
            mesh.quad(rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i], band_colour(i, t_mid))
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        centre = np.mean(ring, axis=0)
        for i in range(count):
            a, b = ring[i], ring[(i + 1) % count]
            mesh.tri(centre, *((b, a) if flip else (a, b)), body)

    # Lights, grille and plates: flat cards just proud of the nose and the tail.
    def card(z, x0, x1, y0, y1, colour, facing):
        x0, x1 = min(x0, x1), max(x0, x1)       # either side of the car, wound the same way
        corners = [np.array([x0, y0, z]), np.array([x1, y0, z]), np.array([x1, y1, z]), np.array([x0, y1, z])]
        mesh.quad(*(corners if facing < 0 else corners[::-1]), colour)

    nose_w = half_width * plan_pts[0][1] - 0.04
    hood_y, nose_floor = y_at(style.hood_front), floor + floor_pts[0][1]
    z = nose_z + 0.006
    light_top, light_low = hood_y - 0.09, hood_y - 0.09 - style.lamp_h * height / 1.4
    lamp_in = 1.0 - style.lamp_w
    for sign in (-1.0, 1.0):
        card(z, sign * lamp_in * nose_w, sign * nose_w, light_low, light_top, HEADLIGHT, 1.0)
    card(z, -(lamp_in - 0.06) * nose_w, (lamp_in - 0.06) * nose_w, light_low - 0.02, light_top, DARK, 1.0)
    card(z, -0.7 * nose_w, 0.7 * nose_w, nose_floor + 0.05, nose_floor + 0.05 + 0.3 * (light_low - nose_floor), TRIM, 1.0)
    tail_w = half_width * plan_pts[-1][1] - 0.04
    tail_y = y_at(style.tail_h)
    z = tail_z - 0.006
    if style.tail == "tall":
        for sign in (-1.0, 1.0):
            card(z, sign * 0.80 * tail_w, sign * tail_w, tail_y - 0.50, tail_y - 0.06, TAILLIGHT, -1.0)
    else:
        for sign in (-1.0, 1.0):
            card(z, sign * 0.55 * tail_w, sign * tail_w, tail_y - 0.24, tail_y - 0.10, TAILLIGHT, -1.0)
        if style.tail == "bar":
            card(z, -0.55 * tail_w, 0.55 * tail_w, tail_y - 0.19, tail_y - 0.15, TAILLIGHT, -1.0)
    card(z, -0.2 * tail_w, 0.2 * tail_w, tail_y - 0.42, tail_y - 0.30, PLATE, -1.0)

    # Door mirrors.
    t_mirror = style.t_cowl + 0.35 * (style.t_ws - style.t_cowl)
    here = section(t_mirror)
    for sign in (-1.0, 1.0):
        mesh.box((sign * (here[5][0] + 0.08), here[5][1] + 0.07, nose_z - t_mirror * length), (0.17, 0.10, 0.07), body)

    # -- sensor mounts -------------------------------------------------------
    cowl = section(style.t_cowl)[7]
    roof_front = section(style.t_ws)[7]
    glass_top = np.array([0.0, roof_front[1], nose_z - style.t_ws * length])
    glass_foot = np.array([0.0, cowl[1], nose_z - style.t_cowl * length])
    down_glass = (glass_foot - glass_top) / np.linalg.norm(glass_foot - glass_top)
    inward = np.array([0.0, -down_glass[2], down_glass[1]])      # square to the glass, into the cabin
    if inward[1] > 0.0:
        inward = -inward
    t_radar = 0.012
    t_lidar = 0.5 * (style.t_ws + style.t_roof_end)
    mounts = {
        "camera": glass_top + 0.13 * down_glass + 0.05 * inward,
        "radar": np.array([0.0, section(t_radar)[7][1] + 0.03, nose_z - t_radar * length]),
        "lidar": np.array([0.0, section(t_lidar)[7][1] + 0.10, nose_z - t_lidar * length]),
    }
    fitted = set(sensors)
    if "radar" in fitted:
        mesh.box(mounts["radar"], (0.09, 0.06, 0.05), SENSOR)
    if "lidar" in fitted:
        base = mounts["lidar"] - np.array([0.0, 0.10, 0.0])
        mesh.cylinder(base, 0.09, 0.05, TRIM)
        mesh.cylinder(base + np.array([0.0, 0.05, 0.0]), 0.065, 0.09, SENSOR)

    # -- the same body as wire ----------------------------------------------
    edges: List[np.ndarray] = []
    drawn = {0.0, 1.0, style.t_cowl, style.t_ws, style.t_roof_end, style.t_deck}
    for k, ring in enumerate(rings):
        if any(abs(ts[k] - t) < 1e-6 for t in drawn):
            for i in range(count):
                edges += [ring[i], ring[(i + 1) % count]]
        if k + 1 < len(rings):
            for i in range(count):
                if np.linalg.norm(ring[i] - rings[k + 1][i]) > 1e-6:
                    edges += [ring[i], rings[k + 1][i]]
    for name in SENSORS:
        # A small three-way cross marks each mount.
        for axis in np.eye(3) * 0.06:
            edges += [mounts[name] - axis, mounts[name] + axis]

    return CarModel(
        style=style, paint=paint, triangles=mesh.array(), edges=np.asarray(edges, dtype="f4"), mounts=mounts,
        wheel=_wheel_mesh(wheel_r, tyre), nose_z=nose_z, tail_z=tail_z,
    )


def car_model(car, sensors: Iterable[str] = ()) -> CarModel:
    """The body of ``car``, built once and kept on the car."""
    key = tuple(sorted(set(sensors) & {"radar", "lidar"}))
    cache = car.__dict__.setdefault("_body_models", {})
    if key not in cache:
        cache[key] = build_car_model(car, key)
    return cache[key]


def render_model(car, sensors=()):
    """Compact the player's body for drawing. Retain lamp and windscreen boundaries."""
    model = car_model(car, sensors)
    if model._compact is None:
        rows = model.triangles
        # Signal masks belong to faces. Include them when welding otherwise identical vertices.
        signals = signal_lamps(model)
        keys = np.column_stack((rows, signals["left"], signals["right"]))
        _, first, indices = np.unique(keys.view(np.dtype((np.void, keys.strides[0]))).ravel(),
                                      return_index=True, return_inverse=True)
        wheels = len(first) + np.arange(len(car.wheels) * len(model.wheel))
        glass = np.all(np.isclose(rows[:, 6:10], GLASS), axis=1)
        compact = replace(model, triangles=rows[first],
                          indices=np.concatenate((indices, wheels)).astype("u4"),
                          inside_indices=np.concatenate((indices[~glass], wheels)).astype("u4"))
        _SIGNAL_LAMPS[id(compact)] = compact, {k: mask[first] for k, mask in signals.items()}
        model._compact = compact
    return model._compact


# -- placing it in the world ---------------------------------------------------


def rotation_matrix(rot) -> np.ndarray:
    """The 3 x 3 matrix of a :class:`Quaternion`: ``world = matrix @ local``."""
    w, x, y, z = (float(v) for v in rot.arr)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _placed(triangles: np.ndarray, matrix: np.ndarray, origin: np.ndarray) -> np.ndarray:
    out = triangles.astype("f4", copy=True)
    out[:, :3] = triangles[:, :3] @ matrix.T + origin
    out[:, 3:6] = triangles[:, 3:6] @ matrix.T
    return out


_SIGNAL_LAMPS: dict = {}


def signal_lamps(model: CarModel) -> dict:
    """Which of the body's vertices blink for each turn signal: ``{"left": mask, "right": mask}``.

    The lamps at the corners, front and back (not a bar across the middle of the tail).
    """
    found = _SIGNAL_LAMPS.get(id(model))
    if found is None or found[0] is not model:
        tri = np.asarray(model.triangles)
        colour = tri[:, 6:10]
        lamp = np.all(np.isclose(colour, HEADLIGHT), axis=1) | np.all(np.isclose(colour, TAILLIGHT), axis=1)
        x = np.repeat(tri[:, 0].reshape(-1, 3).mean(axis=1), 3) if len(tri) % 3 == 0 else tri[:, 0]
        # The model's +x is the car's right.
        found = (model, {"left": lamp & (x < -0.3), "right": lamp & (x > 0.3)})
        _SIGNAL_LAMPS[id(model)] = found
    return found[1]


_LAMP_MASKS: dict = {}


def lamp_masks(model: CarModel) -> dict:
    """The body's lamps by vertex: ``{"head_left", "head_right", "tail": mask}`` (+x is the right)."""
    found = _LAMP_MASKS.get(id(model))
    if found is None or found[0] is not model:
        tri = np.asarray(model.triangles)
        colour = tri[:, 6:10]
        head = np.all(np.isclose(colour, HEADLIGHT), axis=1)
        x = np.repeat(tri[:, 0].reshape(-1, 3).mean(axis=1), 3) if len(tri) % 3 == 0 else tri[:, 0]
        found = (model, {"head_left": head & (x < 0.0), "head_right": head & (x >= 0.0),
                         "tail": np.all(np.isclose(colour, TAILLIGHT), axis=1)})
        _LAMP_MASKS[id(model)] = found
    return found[1]


def light_lamps(body: np.ndarray, model: CarModel, lamps: dict, lights: float, braking: bool) -> np.ndarray:
    """Light ``body``'s lamps (in place): headlamps and tail lamps by ``lights`` (0 to 1), brake
    lamps when ``braking``, each as bright as ``lamps`` says (:func:`vehicles.random_lamps`).

    A lit lamp's colour comes one over, as :data:`SIGNAL_LIT`'s does, scaled by how bright it is.
    """
    masks = lamp_masks(model)
    gone = set(lamps.get("lights_out", ()))
    if lights > 0.01:
        glow = 1.0 + np.asarray(lamps["headlight"], dtype=float) * float(lamps["head_level"]) * lights
        for side in ("head_left", "head_right"):
            if side not in gone:
                body[masks[side], 6:9] = glow
    stop = float(lamps["brake_level"]) if braking else 0.0
    glow = max(float(lamps["tail_level"]) * lights, stop)
    if glow > 0.01:
        red = (1.0 - lamps["tail_hue"]) * np.array([1.0, 0.0, 0.02]) + lamps["tail_hue"] * np.array([1.0, 0.045, 0.02])
        body[masks["tail"], 6:9] = 1.0 + red * (0.15 + 0.85 * glow) + np.array([0.0, 0.025, 0.015]) * stop
    return body


def body_vertices(car, model: CarModel) -> np.ndarray:
    """The painted body in the world: ``(n, 10)`` x y z, normal, r g b a."""
    return _placed(model.triangles, rotation_matrix(car.body.rot), np.asarray(car.body.pos, dtype=float))


def wheel_vertices(car, model: CarModel, spin: Iterable[float]) -> np.ndarray:
    """The four wheels in the world, steered, sprung and turned by ``spin`` [rad]."""
    body = rotation_matrix(car.body.rot)
    out = []
    for wheel, angle in zip(car.wheels, spin):
        c, s = math.cos(angle), math.sin(angle)
        roll = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        c, s = math.cos(wheel.steer_angle), math.sin(wheel.steer_angle)
        steer = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        hub = np.asarray(wheel.rel_pos, dtype=float) + np.array([0.0, wheel.compression, 0.0])
        out.append(_placed(model.wheel, body @ steer @ roll, car.body.pos + body @ hub))
    return np.concatenate(out) if out else np.zeros((0, 10), dtype="f4")


def wire_vertices(car, model: CarModel, colour=(1.0, 1.0, 1.0, 1.0)) -> np.ndarray:
    """The body as line segments in the world: ``(m, 7)`` x y z r g b a, in pairs."""
    points = model.edges @ rotation_matrix(car.body.rot).T + np.asarray(car.body.pos, dtype=float)
    return np.hstack([points, np.tile(np.asarray(colour, dtype=float), (len(points), 1))]).astype("f4")


def mount_pose(car, name: str, model: CarModel | None = None):
    """``(position, forward, right, up)`` in the world of the sensor mount ``name``."""
    model = model or car_model(car)
    matrix = rotation_matrix(car.body.rot)
    position = np.asarray(car.body.pos, dtype=float) + matrix @ model.mounts[name]
    return position, matrix[:, 2].copy(), matrix[:, 0].copy(), matrix[:, 1].copy()


def mount_height(car, name: str) -> float:
    """Height of a mount above the road with the car at rest [m]."""
    return float(car_model(car).mounts[name][1] + car.cg_height_m)


__all__ = [
    "BodyStyle", "CarModel", "STYLES", "SENSORS", "build_car_model", "car_model", "body_vertices",
    "wheel_vertices", "wire_vertices", "signal_lamps", "lamp_masks", "light_lamps",
    "SIGNAL_LIT", "mount_pose", "mount_height", "rotation_matrix",
]
