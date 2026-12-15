"""Procedural traffic signal heads.

A :class:`SignalHeadSpec` describes one style of signal head.  Every head at
an intersection is normally built from the same spec so they match.  The
static parts (housing, backplate, visors, pole) come back as triangle arrays;
the lamps come back as small records so the caller can draw a coloured disc
per lamp each frame.

Conventions
-----------
* World axes: x east, y up, z north.  Lengths are metres, colours are 0..1.
* ``facing`` is a unit ``(x, z)`` vector from the head towards the traffic
  that should see it.  Lamp faces have the normal ``(facing[0], 0, facing[1])``.
* Each lamp carries ``right`` and ``up`` unit vectors with
  ``right x up == normal``.  With x east and z north that makes ``right`` the
  head's own right-hand side, which is the LEFT of a driver looking at the
  head.  :func:`viewer_right` gives the driver's right instead.
* Triangles are wound so that ``cross(b - a, c - a)`` points along the stored
  normal.  Thin parts (backplate, visors) are emitted on both sides.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Vec3 = Tuple[float, float, float]
Color = Tuple[float, float, float]

LAMP_NAMES = (
    "red", "yellow", "green",
    "red_arrow_left", "yellow_arrow_left", "green_arrow_left", "green_arrow_right",
)

_RED = ((1.00, 0.10, 0.08), (0.22, 0.03, 0.03))
_YELLOW = ((1.00, 0.74, 0.05), (0.24, 0.17, 0.02))
_GREEN = ((0.10, 0.95, 0.55), (0.03, 0.20, 0.12))

# Lamp name -> (lit rgb, unlit rgb)
LAMP_COLORS: Dict[str, Tuple[Color, Color]] = {
    "red": _RED,
    "yellow": _YELLOW,
    "green": _GREEN,
    "red_arrow_left": _RED,
    "yellow_arrow_left": _YELLOW,
    "green_arrow_left": _GREEN,
    "green_arrow_right": _GREEN,
}

SIGNAL_STATES = ("red", "yellow", "green", "red_left_green_arrow", "flash_red", "off")

_HOUSING_COLORS = (
    ("black", (0.06, 0.06, 0.07), 0.40),
    ("yellow", (0.93, 0.72, 0.08), 0.30),
    ("dark_green", (0.08, 0.20, 0.13), 0.20),
    ("grey", (0.45, 0.47, 0.48), 0.10),
)

_POLE_COLOR = (0.52, 0.54, 0.55)
_WOOD_COLOR = (0.33, 0.25, 0.18)
_BACKPLATE_COLOR = (0.05, 0.05, 0.055)
_BORDER_COLOR = (0.95, 0.80, 0.10)
_LENS_OFF = (0.03, 0.03, 0.035)

_LAMP_PITCH = 1.17  # lamp spacing as a multiple of the lamp diameter
_BACKPLATE_MARGIN_M = 0.13
_LAMP_OFFSET_M = 0.01


@dataclass(frozen=True)
class SignalHeadSpec:
    """Style of a signal head.

    ``lamps`` are ordered top to bottom (vertical) or left to right as the
    driver sees them (horizontal).  ``mount_height_m`` is the height of the
    head centre above the road.
    """

    orientation: str = "vertical"  # "vertical" or "horizontal"
    lamps: Tuple[str, ...] = ("red", "yellow", "green")
    lamp_diameter_m: float = 0.3  # 0.2 or 0.3
    housing_color: Color = (0.06, 0.06, 0.07)
    backplate: bool = True
    backplate_border: bool = False
    visor: str = "tunnel"  # "tunnel", "cap" or "none"
    mount: str = "mast_arm"  # "post", "mast_arm" or "span_wire"
    mount_height_m: float = 6.0
    wear: float = 0.0


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(str(p).encode("utf-8")) & 0xFFFFFFFF for p in parts])


def random_signal_spec(seed: int, *, allow_arrows: bool = True) -> SignalHeadSpec:
    """Seeded signal head style.  The same seed always gives the same spec."""
    rng = _rng("signal", int(seed))
    r = rng.random(12)

    mount = "mast_arm" if r[0] < 0.50 else ("span_wire" if r[0] < 0.75 else "post")
    orientation = "horizontal" if (mount != "post" and r[1] < 0.18) else "vertical"

    lamps: Tuple[str, ...] = ("red", "yellow", "green")
    if allow_arrows:
        if r[2] < 0.14:
            lamps += ("green_arrow_left",)
        elif r[2] < 0.22:
            lamps += ("green_arrow_right",)
        elif r[2] < 0.36:
            lamps += ("yellow_arrow_left", "green_arrow_left")

    diameter = 0.3 if r[3] < 0.8 else 0.2

    pick, acc, base = r[4], 0.0, _HOUSING_COLORS[0][1]
    for _name, color, share in _HOUSING_COLORS:
        acc += share
        if pick < acc:
            base = color
            break
    gain = 0.9 + 0.2 * r[5]
    shift = rng.normal(0.0, 0.012, 3)
    housing = tuple(float(min(1.0, max(0.0, c * gain + s))) for c, s in zip(base, shift))

    backplate = r[6] < (0.65 if mount == "mast_arm" else 0.40)
    border = backplate and r[7] < 0.40
    visor = "tunnel" if r[8] < 0.50 else ("cap" if r[8] < 0.90 else "none")
    height = 3.0 + 0.8 * r[9] if mount == "post" else 5.6 + 0.8 * r[9]

    if r[10] < 0.60:
        wear = 0.02 + 0.21 * r[11]
    elif r[10] < 0.90:
        wear = 0.30 + 0.38 * r[11]
    else:
        wear = 0.70 + 0.30 * r[11]

    return SignalHeadSpec(
        orientation=orientation,
        lamps=lamps,
        lamp_diameter_m=diameter,
        housing_color=housing,
        backplate=bool(backplate),
        backplate_border=bool(border),
        visor=visor,
        mount=mount,
        mount_height_m=float(height),
        wear=float(wear),
    )


def lamps_lit(spec: SignalHeadSpec, state: str, t: float = 0.0) -> Set[str]:
    """Names of the lamps of *spec* that are lit in *state*.

    ``red``, ``yellow`` and ``green`` light only the matching ball lamp.
    ``red_left_green_arrow`` shows a red ball with the green left arrow.
    ``flash_red`` blinks the red ball once a second, using time *t* in seconds.
    """
    if state in ("red", "yellow", "green"):
        wanted = {state}
    elif state == "red_left_green_arrow":
        wanted = {"red", "green_arrow_left"}
    elif state == "flash_red":
        wanted = {"red"} if (t % 1.0) < 0.5 else set()
    elif state == "off":
        wanted = set()
    else:
        raise ValueError(f"unknown signal state {state!r}")
    return wanted & set(spec.lamps)


def head_size_m(spec: SignalHeadSpec) -> Tuple[float, float, float]:
    """``(width, height, depth)`` of the housing box in metres."""
    d = spec.lamp_diameter_m
    long_side = len(spec.lamps) * d * _LAMP_PITCH
    short_side = d * 1.2
    depth = d * 0.7
    if spec.orientation == "horizontal":
        return long_side, short_side, depth
    return short_side, long_side, depth


def viewer_right(facing: Sequence[float]) -> Vec3:
    """Unit vector to the right of a driver who is looking at the head."""
    fx, fz = _unit2(facing)
    return (-fz, 0.0, fx)


def _unit2(facing):
    fx, fz = float(facing[0]), float(facing[1])
    n = math.hypot(fx, fz)
    if n < 1e-9:
        raise ValueError("facing must not be zero")
    return fx / n, fz / n


def _frame(facing):
    """Head axes: right (head's own right), up, and forward (towards traffic)."""
    fx, fz = _unit2(facing)
    forward = np.array([fx, 0.0, fz])
    up = np.array([0.0, 1.0, 0.0])
    right = np.array([fz, 0.0, -fx])  # right x up == forward
    return right, up, forward


def _worn(color, wear):
    """Paint that chalks towards a dull grey as it ages."""
    k = 0.35 * float(wear)
    return tuple(float(c + (0.5 - c) * k) for c in color)


class _Mesh:
    """Collects triangles as rows of ``x y z nx ny nz r g b a``."""

    def __init__(self):
        self.rows: List[List[float]] = []

    def tri(self, a, b, c, color, alpha=1.0):
        n = np.cross(np.subtract(b, a), np.subtract(c, a))
        length = float(np.linalg.norm(n))
        if length < 1e-12:
            return
        n = n / length
        for p in (a, b, c):
            self.rows.append([p[0], p[1], p[2], n[0], n[1], n[2], color[0], color[1], color[2], alpha])

    def quad(self, a, b, c, d, color, double_sided=False):
        """Quad a-b-c-d; its normal follows ``cross(b - a, c - a)``."""
        self.tri(a, b, c, color)
        self.tri(a, c, d, color)
        if double_sided:
            self.tri(a, c, b, color)
            self.tri(a, d, c, color)

    def box(self, center, ax, ay, az, color):
        """Box from a centre and three half-extent vectors."""
        center, ax, ay, az = (np.asarray(v, dtype=float) for v in (center, ax, ay, az))
        if float(np.dot(np.cross(ax, ay), az)) < 0:
            ax = -ax  # keep the faces pointing outwards
        corner = lambda sx, sy, sz: center + sx * ax + sy * ay + sz * az
        self.quad(corner(-1, -1, 1), corner(1, -1, 1), corner(1, 1, 1), corner(-1, 1, 1), color)
        self.quad(corner(1, -1, -1), corner(-1, -1, -1), corner(-1, 1, -1), corner(1, 1, -1), color)
        self.quad(corner(1, -1, 1), corner(1, -1, -1), corner(1, 1, -1), corner(1, 1, 1), color)
        self.quad(corner(-1, -1, -1), corner(-1, -1, 1), corner(-1, 1, 1), corner(-1, 1, -1), color)
        self.quad(corner(-1, 1, 1), corner(1, 1, 1), corner(1, 1, -1), corner(-1, 1, -1), color)
        self.quad(corner(-1, -1, -1), corner(1, -1, -1), corner(1, -1, 1), corner(-1, -1, 1), color)

    def cylinder(self, p0, p1, r0, r1, color, sides=6):
        """Capped tube from p0 (radius r0) to p1 (radius r1)."""
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        if length < 1e-9:
            return
        axis /= length
        helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(helper, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring = lambda p, r, k: p + r * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * v)
        for k in range(sides):
            a0, a1 = ring(p0, r0, k), ring(p0, r0, k + 1)
            b0, b1 = ring(p1, r1, k), ring(p1, r1, k + 1)
            self.quad(a0, a1, b1, b0, color)
            self.tri(p1, b0, b1, color)
            self.tri(p0, a1, a0, color)

    def array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, 10), dtype=np.float32)
        return np.asarray(self.rows, dtype=np.float32)


def _lamp_offsets(spec: SignalHeadSpec):
    """Offset of each lamp centre from the head centre as (along right, along up)."""
    n = len(spec.lamps)
    pitch = spec.lamp_diameter_m * _LAMP_PITCH
    out = []
    for i in range(n):
        step = (i - (n - 1) / 2.0) * pitch
        if spec.orientation == "horizontal":
            # First lamp at the driver's left, which is the head's own right.
            out.append((-step, 0.0))
        else:
            out.append((0.0, -step))
    return out


def build_signal_head(spec: SignalHeadSpec, origin: Sequence[float], facing: Sequence[float], *, sign_set: str = "us") -> dict:
    """Build one signal head.

    *origin* is the world position of the centre of the housing and *facing*
    the unit ``(x, z)`` direction from the head towards the traffic it serves.

    Returns ``{"static": array, "lamps": list}``.  ``static`` is a float32
    array of shape ``(N, 10)``, three rows per triangle, each row
    ``x y z nx ny nz r g b a``.  Each lamp is ``{"name", "center", "right",
    "up", "radius"}`` with the centre on the front face of the housing; see
    the module docstring for the meaning of ``right``.
    """
    if sign_set != "us":
        raise ValueError(f"unknown sign set {sign_set!r}")
    for name in spec.lamps:
        if name not in LAMP_COLORS:
            raise ValueError(f"unknown lamp {name!r}")
    right, up, forward = _frame(facing)
    origin = np.asarray(origin, dtype=float)
    width, height, depth = head_size_m(spec)
    d = spec.lamp_diameter_m
    radius = d / 2.0
    housing = _worn(spec.housing_color, spec.wear)
    mesh = _Mesh()

    mesh.box(origin, right * width / 2, up * height / 2, forward * depth / 2, housing)

    if spec.backplate:
        m = _BACKPLATE_MARGIN_M
        hw, hh = width / 2 + m, height / 2 + m
        plate = _worn(_BACKPLATE_COLOR, spec.wear)

        # One flat sheet, in pieces that meet edge to edge: a border laid a few millimetres
        # in front of the plate is closer to it than the depth buffer can tell apart down
        # the street, and the two flickered through each other (from behind as well).
        def plate_quad(x0, x1, y0, y1, color):
            mesh.quad(
                origin - right * x1 + up * y0, origin - right * x0 + up * y0,
                origin - right * x0 + up * y1, origin - right * x1 + up * y1,
                color, double_sided=True,
            )

        if spec.backplate_border:
            b = 0.05
            gold = _worn(_BORDER_COLOR, spec.wear)
            plate_quad(-hw + b, hw - b, -hh + b, hh - b, plate)
            plate_quad(-hw, hw, hh - b, hh, gold)
            plate_quad(-hw, hw, -hh, -hh + b, gold)
            plate_quad(-hw, -hw + b, -hh + b, hh - b, gold)
            plate_quad(hw - b, hw, -hh + b, hh - b, gold)
        else:
            plate_quad(-hw, hw, -hh, hh, plate)

    lamps = []
    front = origin + forward * (depth / 2)
    for name, (ox, oy) in zip(spec.lamps, _lamp_offsets(spec)):
        center = front + right * ox + up * oy
        lamps.append(
            {
                "name": name,
                "center": tuple(float(v) for v in center),
                "right": tuple(float(v) for v in right),
                "up": tuple(float(v) for v in up),
                "radius": float(radius),
            }
        )
        if spec.visor == "none":
            continue
        # Visor: a hood of flat panels around the top of the lens.  A tunnel
        # wraps most of the way round, a cap only covers the top.
        reach = d * (0.85 if spec.visor == "tunnel" else 0.6)
        sweep = math.radians(300 if spec.visor == "tunnel" else 180)
        panels = 8 if spec.visor == "tunnel" else 5
        rim = radius * 1.08
        start = math.pi / 2 - sweep / 2
        for k in range(panels):
            a0 = start + sweep * k / panels
            a1 = start + sweep * (k + 1) / panels
            p0 = center + rim * (math.cos(a0) * right + math.sin(a0) * up)
            p1 = center + rim * (math.cos(a1) * right + math.sin(a1) * up)
            # The lower panels of a cap are cut back so it tapers like a peak.
            t0 = reach * (1.0 if spec.visor == "tunnel" else max(0.25, math.sin(a0)))
            t1 = reach * (1.0 if spec.visor == "tunnel" else max(0.25, math.sin(a1)))
            mesh.quad(p0, p1, p1 + forward * t1, p0 + forward * t0, housing, double_sided=True)

    return {"static": mesh.array(), "lamps": lamps}


def build_signal_mount(
    spec: SignalHeadSpec,
    base: Sequence[float],
    head_origins,
    *,
    span_to: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build the support for one or more heads.

    *base* is the ground point ``(x, y, z)`` of the pole.  *head_origins* is
    the centre of one head, or a sequence of centres for several heads that
    share the support.  The result has the same ``(N, 10)`` triangle layout as
    the ``static`` array of :func:`build_signal_head`.

    What is built depends on ``spec.mount``:

    * ``"post"``: a pole from *base* up to the top of the highest head, with a
      short bracket to each head that is not directly on the pole.
    * ``"mast_arm"``: a pole at *base* and a tapered arm running level from it
      out past the farthest head, passing just above the heads, with a short
      hanger down to each head.
    * ``"span_wire"``: a pole at *base* and another at *span_to* (ground
      point; if omitted, *base* mirrored through the middle of the heads),
      with a cable between the pole tops that dips to a hanger above each
      head.
    """
    heads = np.asarray(head_origins, dtype=float)
    if heads.ndim == 1:
        heads = heads[None, :]
    base = np.asarray(base, dtype=float)
    _w, height, _d = head_size_m(spec)
    half_h = height / 2.0
    up = np.array([0.0, 1.0, 0.0])
    pole_color = _worn(_POLE_COLOR, spec.wear)
    housing = _worn(spec.housing_color, spec.wear)
    mesh = _Mesh()

    def flat_distance(p):
        return math.hypot(p[0] - base[0], p[2] - base[2])

    if spec.mount == "post":
        top_y = float(heads[:, 1].max()) + half_h
        on_pole = [h for h in heads if flat_distance(h) < 0.05]
        pole_top = (float(min(h[1] for h in on_pole)) - half_h) if len(on_pole) == len(heads) else top_y
        mesh.cylinder(base, (base[0], pole_top, base[2]), 0.07, 0.06, pole_color)
        for h in heads:
            if flat_distance(h) < 0.05:
                continue
            for y in (h[1] + half_h - 0.04, h[1] - half_h + 0.04):
                mesh.cylinder((base[0], y, base[2]), (h[0], y, h[2]), 0.025, 0.025, housing, sides=4)

    elif spec.mount == "mast_arm":
        arm_y = float(heads[:, 1].max()) + half_h + 0.18
        far = max(heads, key=flat_distance)
        reach = flat_distance(far)
        direction = np.array([far[0] - base[0], 0.0, far[2] - base[2]]) / max(reach, 1e-6)
        mesh.cylinder(base, (base[0], arm_y + 0.5, base[2]), 0.16, 0.11, pole_color)
        arm_start = np.array([base[0], arm_y, base[2]])
        mesh.cylinder(arm_start, arm_start + direction * (reach + 0.5), 0.09, 0.05, pole_color)
        for h in heads:
            mesh.cylinder((h[0], h[1] + half_h, h[2]), (h[0], arm_y, h[2]), 0.03, 0.03, housing, sides=4)

    elif spec.mount == "span_wire":
        middle = heads.mean(axis=0)
        if span_to is None:
            other = np.array([2 * middle[0] - base[0], base[1], 2 * middle[2] - base[2]])
        else:
            other = np.asarray(span_to, dtype=float)
        hang_y = float(heads[:, 1].max()) + half_h + 0.30
        top_y = hang_y + 0.9
        for foot in (base, other):
            mesh.cylinder(foot, (foot[0], top_y + 0.4, foot[2]), 0.15, 0.11, _worn(_WOOD_COLOR, spec.wear))
        # Cable runs pole to pole through a point above each head, in order.
        order = sorted(heads, key=flat_distance)
        points = [np.array([base[0], top_y, base[2]])]
        points += [np.array([h[0], hang_y, h[2]]) for h in order]
        points.append(np.array([other[0], top_y, other[2]]))
        for p, q in zip(points[:-1], points[1:]):
            mesh.cylinder(p, q, 0.012, 0.012, (0.2, 0.2, 0.21), sides=4)
        for h in heads:
            mesh.cylinder((h[0], h[1] + half_h, h[2]), (h[0], hang_y, h[2]), 0.02, 0.02, housing, sides=4)
    else:
        raise ValueError(f"unknown mount {spec.mount!r}")

    return mesh.array()


# Arrow pointing to +x in lamp units (radius 1): shaft corners 0, 1, 5, 6 and
# head corners 2, 3, 4.
_ARROW = (
    (-0.62, 0.13), (0.10, 0.13), (0.10, 0.42), (0.70, 0.0),
    (0.10, -0.42), (0.10, -0.13), (-0.62, -0.13),
)
_ARROW_TRIANGLES = ((0, 6, 5), (0, 5, 1), (2, 4, 3))


def lamp_disc_vertices(lamp: dict, color: Sequence[float], segments: int = 12) -> np.ndarray:
    """Triangles for one lamp, as a float32 array of rows ``x y z r g b a``.

    *lamp* is an entry of ``build_signal_head(...)["lamps"]`` and *color* an
    rgb or rgba colour in 0..1, typically from :data:`LAMP_COLORS`.  A ball
    lamp is a disc 1 cm in front of the housing.  An arrow lamp is a dark
    lens with the arrow drawn in *color* just in front of it.
    """
    center = np.asarray(lamp["center"], dtype=float)
    right = np.asarray(lamp["right"], dtype=float)
    up = np.asarray(lamp["up"], dtype=float)
    normal = np.cross(right, up)
    radius = float(lamp["radius"])
    rgba = tuple(float(c) for c in color) + ((1.0,) if len(color) == 3 else ())
    rows: List[List[float]] = []

    def emit(points, col):
        for p in points:
            rows.append([p[0], p[1], p[2], col[0], col[1], col[2], col[3]])

    def disc(mid, col):
        ring = [
            mid + radius * (math.cos(2 * math.pi * k / segments) * right + math.sin(2 * math.pi * k / segments) * up)
            for k in range(segments + 1)
        ]
        for k in range(segments):
            emit((mid, ring[k], ring[k + 1]), col)

    face = center + normal * _LAMP_OFFSET_M
    if "arrow" not in lamp["name"]:
        disc(face, rgba)
    else:
        disc(face, _LENS_OFF + (1.0,))
        mid = face + normal * 0.004
        # The lamp's ``right`` is the driver's left, so a left arrow points
        # along +right and a right arrow is its mirror image.
        left = lamp["name"].endswith("left")
        sign = 1.0 if left else -1.0
        pts = [mid + radius * (sign * x * right + y * up) for x, y in _ARROW]
        for i, j, k in _ARROW_TRIANGLES:
            emit((pts[i], pts[j], pts[k]) if left else (pts[i], pts[k], pts[j]), rgba)
    return np.asarray(rows, dtype=np.float32)


def _to255(color, gain=1.0):
    return tuple(int(min(255, max(0, round(c * 255 * gain)))) for c in color[:3])


def render_signal_preview(spec: SignalHeadSpec, state: str = "red", size: Tuple[int, int] = (220, 420)) -> Image.Image:
    """Flat front view of the head as a driver sees it, lit for *state*.

    Returns an RGBA image with a transparent background, meant for a review
    page rather than for use as a texture.
    """
    ss = 3
    W, H = size[0] * ss, size[1] * ss
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    width_m, height_m, _depth = head_size_m(spec)
    margin = _BACKPLATE_MARGIN_M + 0.05
    stub = 0.35  # room for the piece of pole, arm or wire
    scale = min(W / (width_m + 2 * margin), H / (height_m + 2 * margin + stub))
    cx = W / 2
    cy = H / 2 + (stub / 2 if spec.mount != "post" else -stub / 2) * scale
    px = lambda x, y: (cx + x * scale, cy - y * scale)  # x to the driver's right, y up
    housing = _to255(_worn(spec.housing_color, spec.wear))
    pole = _to255(_worn(_POLE_COLOR, spec.wear))

    def rect(x0, y0, x1, y1, fill, radius=0.0):
        a, b = px(x0, y1), px(x1, y0)
        d.rounded_rectangle([a[0], a[1], b[0], b[1]], radius * scale, fill=fill)

    hw, hh = width_m / 2, height_m / 2
    if spec.mount == "post":
        rect(-0.06, -hh - stub - margin, 0.06, -hh, pole)
    elif spec.mount == "mast_arm":
        rect(-hw - margin, hh + 0.14, hw + margin, hh + 0.28, pole, 0.03)
        rect(-0.03, hh, 0.03, hh + 0.16, housing)
    else:
        rect(-hw - margin, hh + 0.27, hw + margin, hh + 0.30, (50, 50, 54))
        rect(-0.02, hh, 0.02, hh + 0.28, housing)

    if spec.backplate:
        m = _BACKPLATE_MARGIN_M
        if spec.backplate_border:
            rect(-hw - m, -hh - m, hw + m, hh + m, _to255(_worn(_BORDER_COLOR, spec.wear)), 0.03)
            rect(-hw - m + 0.05, -hh - m + 0.05, hw + m - 0.05, hh + m - 0.05, _to255(_worn(_BACKPLATE_COLOR, spec.wear)), 0.01)
        else:
            rect(-hw - m, -hh - m, hw + m, hh + m, _to255(_worn(_BACKPLATE_COLOR, spec.wear)), 0.03)
    rect(-hw, -hh, hw, hh, housing, 0.03)
    edge = _to255(_worn(spec.housing_color, spec.wear), 0.6) if max(housing) > 80 else _to255(_worn(spec.housing_color, spec.wear), 1.6)
    a, b = px(-hw, hh), px(hw, -hh)
    d.rounded_rectangle([a[0], a[1], b[0], b[1]], 0.03 * scale, outline=edge, width=max(1, int(0.008 * scale)))

    lit = lamps_lit(spec, state)
    radius = spec.lamp_diameter_m / 2
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for name, (ox, oy) in zip(spec.lamps, _lamp_offsets(spec)):
        # Offsets are along the head's own right; the driver sees them mirrored.
        x, y = -ox, oy
        on_color, off_color = LAMP_COLORS[name]
        is_lit = name in lit
        color = _to255(on_color if is_lit else off_color)
        mx, my = px(x, y)
        r = radius * scale
        if "arrow" in name:
            d.ellipse([mx - r, my - r, mx + r, my + r], fill=_to255(_LENS_OFF))
            sign = -1.0 if name.endswith("left") else 1.0
            pts = [(mx + sign * ax * r, my - ay * r) for ax, ay in _ARROW]
            d.polygon(pts, fill=color)
            if is_lit:
                gd.polygon(pts, fill=color + (150,))
        else:
            d.ellipse([mx - r, my - r, mx + r, my + r], fill=color)
            if is_lit:
                gd.ellipse([mx - r * 1.25, my - r * 1.25, mx + r * 1.25, my + r * 1.25], fill=color + (120,))
                d.ellipse([mx - r * 0.55, my - r * 0.6, mx + r * 0.15, my + r * 0.1], fill=_to255(on_color, 1.12))
        if spec.visor != "none":
            # Visor seen end-on: a rim over the top of the lens.
            span = (150, 390) if spec.visor == "tunnel" else (180, 360)
            rim = r * 1.1
            d.arc([mx - rim, my - rim, mx + rim, my + rim], span[0], span[1], fill=edge, width=max(2, int(0.022 * scale)))

    if spec.wear > 0.25:
        # Dirt streaks below each lamp and along the housing.
        rng = _rng("signal-preview-dirt", spec.lamps, round(spec.wear, 4), spec.mount)
        dirt = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(dirt)
        for _ in range(int(spec.wear * 14)):
            x = float(rng.uniform(-hw, hw))
            y = float(rng.uniform(-hh, hh))
            length = float(rng.uniform(0.05, 0.25))
            a = px(x, y)
            d.line([a, (a[0], a[1] + length * scale)], fill=(110, 95, 80, int(120 * spec.wear)), width=max(1, int(0.008 * scale)))
        img = Image.alpha_composite(img, dirt)

    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(0.05 * scale)))
    return img.resize(size, Image.LANCZOS)
