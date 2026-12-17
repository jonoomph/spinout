"""Things lying in the road: lost loads, litter and the wreckage of other journeys.

A tyre, a strip of tread, planks, a pallet, a drum on its side, full rubbish bags,
boxes, a breeze block, a fallen cone, a ladder, a mattress, a bucket, a branch, a
rock, a hubcap, a muffler, a bumper, a cool box, a suitcase, a sheet of metal, a
crate, a tarpaulin.  Each comes in its own size, colour and the way it fell, and
stays where it lies.

All of them are to be kept clear of (the driver knows each as a thing in the road,
the least of what it must not hit).  Striking one does not end the drive, but costs
(:func:`strike_cost`): the bigger and harder it is and the faster the car, the more,
up to about what hitting a sign costs, and far short of a vehicle or a person.  Only the
metal and heavy ones give the radar anything back (:attr:`Item.radar`); lidar and
the cameras see them all.

Each drive draws how much lies about (:data:`LEVELS`): none; one to three in the car's
own lane (half of all drives); four to six; seven to twelve, some of them in heaps (a
load shed); or, now and then, a great deal: in the lane, at the corners of junctions,
on the verges, the grass and the sidewalks.  Never in a lane other traffic keeps to: it
does not go round them.

    debris = scatter(world, seed)      # also hands the meshes and boxes to ``world``
    debris.boxes()                     # as the truth view takes road users
    debris.level                       # how much the drive drew
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

#: How much lies about, and how often a drive draws each.
LEVELS = {"none": 0.15, "few": 0.50, "some": 0.20, "many": 0.10, "lots": 0.05}
#: With ``lots``: how far apart they come along the route on average, and how many lie
#: off the road per kilometre of road (verges, grass, sidewalks) [m, per km].
LOTS_GAP = 70.0
OFF_PER_KM = 30.0
SPACING = 30.0              # the least between two lots of them along the route [m]
LOTS_SPACING = 20.0         # ...and when there are a great many
HEAP = 0.35                 # the share of them that are heaps of several (with many or lots)
UID_BASE = 300000
#: What striking one costs, in the units of the drive's cost (one a second of driving):
#: from the least (a hubcap, at a crawl) to the most (a drum or a block, at speed).  An
#: item this big [m^3] counts in full, at this speed [m/s] or more; soft ones for less.
STRIKE_LEAST, STRIKE_MOST = 10.0, 120.0
STRIKE_SIZE = 0.4
STRIKE_SPEED = 15.0
SOFT = {"bag": 0.6, "carton": 0.6, "mattress": 0.6, "tarp": 0.5, "cone": 0.6, "branch": 0.8, "suitcase": 0.8,
        "bucket": 0.7}

Parts = List[Tuple[np.ndarray, Tuple[float, float, float]]]      # triangles (m, 3, 3) local, and a colour


# -- shapes, in the thing's own frame: x across, y up, z along, standing on y = 0 ----------


def _box(c, size) -> np.ndarray:
    """The 12 triangles of a box centred at ``c`` of ``size`` (x, y, z)."""
    c, h = np.asarray(c, dtype=float), 0.5 * np.asarray(size, dtype=float)
    p = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) * h + c
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([t for a, b, cc, d in faces for t in ((p[a], p[b], p[cc]), (p[a], p[cc], p[d]))])


def _revolve(profile: Sequence[Tuple[float, float]], sides: int) -> np.ndarray:
    """A solid turned about the y axis: ``profile`` is ``(radius, y)`` going round its outline."""
    angle = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ring = np.column_stack([np.cos(angle), np.zeros(sides + 1), np.sin(angle)])
    tris = []
    for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
        a, b = ring * r0 + [0.0, y0, 0.0], ring * r1 + [0.0, y1, 0.0]
        for i in range(sides):
            if r0 > 1e-6:
                tris.append((a[i], b[i], a[i + 1]))
            if r1 > 1e-6:
                tris.append((a[i + 1], b[i], b[i + 1]))
    return np.array(tris)


def _cylinder(radius: float, length: float, sides: int = 10, inner: float = 0.0) -> np.ndarray:
    """A cylinder (a tube if ``inner``) along y from 0 to ``length``."""
    if inner > 0.0:
        return _revolve([(inner, 0.0), (radius, 0.0), (radius, length), (inner, length), (inner, 0.0)], sides)
    return _revolve([(0.0, 0.0), (radius, 0.0), (radius, length), (0.0, length)], sides)


def _blob(rng, radii, lumps: float = 0.18, flat: float = 0.0) -> np.ndarray:
    """A lumpy ball of ``radii`` (x, y, z) sitting on the ground, squashed below ``flat`` of its height."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= (1.0 + rng.uniform(-lumps, lumps, (len(v), 1)))
    v = v * np.asarray(radii, dtype=float)
    v[:, 1] = np.maximum(v[:, 1], -radii[1] * (1.0 - flat))
    v[:, 1] -= v[:, 1].min()
    return np.array([(v[a], v[b], v[c]) for a, b, c in f])


def _turn(tris: np.ndarray, matrix) -> np.ndarray:
    return np.asarray(tris) @ np.asarray(matrix).T


def _lay(tris: np.ndarray, length_axis: str = "z") -> np.ndarray:
    """Something built standing up (along y), laid on its side along ``length_axis``, on the ground."""
    out = _turn(tris, [[1, 0, 0], [0, 0, -1], [0, 1, 0]]) if length_axis == "z" else _turn(tris, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    out = out.copy()
    out[..., 1] -= out[..., 1].min()
    return out


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# -- colours -------------------------------------------------------------------------------


def _jitter(rng, colour, by: float = 0.06):
    return tuple(float(np.clip(c * rng.uniform(1.0 - by, 1.0 + by) + rng.uniform(-0.02, 0.02), 0.0, 1.0)) for c in colour)


def _pick(rng, colours, by: float = 0.06):
    return _jitter(rng, colours[int(rng.integers(len(colours)))], by)


def _any_colour(rng):
    """A bright or plain colour of any hue: plastic, paint, fabric."""
    hue, sat, val = rng.random(), rng.uniform(0.35, 0.9), rng.uniform(0.35, 0.9)
    k = (np.array([5.0, 3.0, 1.0]) + hue * 6.0) % 6.0
    return tuple(float(v) for v in val - val * sat * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0))


RUBBER = [(0.06, 0.06, 0.065), (0.09, 0.09, 0.09), (0.05, 0.05, 0.05)]
WOOD = [(0.62, 0.48, 0.30), (0.55, 0.40, 0.24), (0.45, 0.42, 0.38), (0.70, 0.58, 0.40), (0.38, 0.27, 0.16)]
CARDBOARD = [(0.62, 0.47, 0.30), (0.55, 0.42, 0.27), (0.70, 0.56, 0.38)]
CONCRETE = [(0.55, 0.55, 0.53), (0.48, 0.47, 0.45), (0.62, 0.61, 0.58)]
METAL = [(0.62, 0.63, 0.65), (0.50, 0.51, 0.53), (0.42, 0.33, 0.25), (0.70, 0.71, 0.72)]
STONE = [(0.45, 0.44, 0.42), (0.52, 0.48, 0.42), (0.38, 0.36, 0.34), (0.58, 0.55, 0.50)]
BARK = [(0.33, 0.25, 0.17), (0.40, 0.33, 0.25), (0.28, 0.22, 0.16)]
BAGS = [(0.04, 0.04, 0.045), (0.05, 0.05, 0.05), (0.14, 0.24, 0.13), (0.85, 0.85, 0.82), (0.45, 0.46, 0.48),
        (0.80, 0.55, 0.10), (0.15, 0.22, 0.45)]
DRUMS = [(0.12, 0.25, 0.55), (0.62, 0.12, 0.10), (0.85, 0.65, 0.10), (0.15, 0.40, 0.20), (0.08, 0.08, 0.08),
         (0.85, 0.85, 0.82), (0.45, 0.28, 0.16)]


# -- the kinds -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Kind:
    """One kind of thing: how often it turns up, and how one is made (``build(rng) -> (parts, radar)``)."""

    name: str
    weight: float
    build: Callable


def _tyre(rng):
    r, w = rng.uniform(0.29, 0.38), rng.uniform(0.17, 0.26)
    tyre = _cylinder(r, w, 14, inner=0.62 * r)
    parts: Parts = [(tyre, _pick(rng, RUBBER))]
    if rng.random() < 0.5:                                   # still on its rim
        parts.append((_cylinder(0.6 * r, 0.8 * w, 10) + [0.0, 0.1 * w, 0.0], _pick(rng, METAL)))
    if rng.random() < 0.3:                                   # on its edge, not flat
        parts = [(_lay(p, "x"), c) for p, c in parts]
    return parts, True


def _tread(rng):
    n, width, thick = int(rng.integers(3, 7)), rng.uniform(0.15, 0.25), rng.uniform(0.02, 0.04)
    bend, piece = rng.uniform(-0.5, 0.5), rng.uniform(0.18, 0.3)
    parts, at, heading = [], np.zeros(3), 0.0
    colour = _pick(rng, RUBBER)
    for _ in range(n):
        heading += bend + rng.uniform(-0.15, 0.15)
        d = np.array([math.sin(heading), 0.0, math.cos(heading)])
        middle = at + 0.5 * piece * d
        parts.append((_turn(_box([0.0, 0.5 * thick, 0.0], [width, thick, piece]), _rot_y(heading)) + middle * [1, 0, 1], colour))
        at = at + piece * d
    return parts, False


def _plank(rng):
    length, thick, wide = rng.uniform(1.0, 2.6), rng.uniform(0.025, 0.05), rng.uniform(0.09, 0.28)
    parts = [(_box([0.0, 0.5 * thick, 0.0], [wide, thick, length]), _pick(rng, WOOD, 0.1))]
    if rng.random() < 0.3:                                   # two, one across the other
        other = _turn(_box([0.0, 1.5 * thick, 0.0], [wide, thick, 0.8 * length]), _rot_y(rng.uniform(-0.8, 0.8)))
        parts.append((other, _pick(rng, WOOD, 0.1)))
    return parts, False


def _pallet(rng):
    colour, length, width = _pick(rng, WOOD, 0.1), rng.uniform(1.0, 1.2), rng.uniform(0.8, 1.0)
    parts = [(_box([x, 0.05, 0.0], [0.1, 0.1, length]), colour) for x in (-0.45 * width, 0.0, 0.45 * width)]
    parts += [(_box([0.0, 0.12, z], [width, 0.022, 0.1]), colour) for z in np.linspace(-0.45, 0.45, 6) * length]
    return parts, False


def _drum(rng):
    r, h = rng.uniform(0.27, 0.30), rng.uniform(0.82, 0.9)
    colour = _pick(rng, DRUMS)
    drum = _cylinder(r, h, 14)
    hoops = [(_cylinder(r + 0.01, 0.03, 14) + [0.0, y, 0.0], _jitter(rng, colour, 0.2)) for y in (0.3 * h, 0.67 * h)]
    return [(_lay(p), c) for p, c in [(drum, colour)] + hoops], True


def _bag(rng):
    parts: Parts = []
    colour = _pick(rng, BAGS, 0.04)
    for k in range(int(rng.integers(1, 4))):
        size = (rng.uniform(0.22, 0.34), rng.uniform(0.2, 0.32), rng.uniform(0.25, 0.4))
        offset = np.array([rng.uniform(-0.4, 0.4) * k, 0.0, rng.uniform(-0.4, 0.4) * k])
        parts.append((_blob(rng, size, 0.2, flat=0.35) + offset, colour if rng.random() < 0.7 else _pick(rng, BAGS, 0.04)))
    return parts, False


def _carton(rng):
    size = rng.uniform(0.3, 0.7, 3) * [1.0, 0.8, 1.0]
    tilt = _turn(_box([0.0, 0.5 * size[1], 0.0], size), [[1, 0, 0], [0, math.cos(0.12), -math.sin(0.12)],
                                                      [0, math.sin(0.12), math.cos(0.12)]] if rng.random() < 0.4 else np.eye(3))
    tilt = tilt - [0.0, tilt[..., 1].min(), 0.0]
    return [(tilt, _pick(rng, CARDBOARD, 0.08))], False


def _block(rng):
    colour = _pick(rng, CONCRETE)
    parts = [(_box([0.0, 0.095, 0.0], [0.19, 0.19, 0.39]), colour)]
    if rng.random() < 0.4:
        parts.append((_turn(_box([0.0, 0.095, 0.0], [0.19, 0.19, 0.39]), _rot_y(rng.uniform(0.5, 2.0))) + [0.35, 0.0, 0.1], colour))
    return parts, False


def _fallen_cone(rng):
    orange, white = _jitter(rng, (0.95, 0.38, 0.05), 0.05), (0.92, 0.92, 0.9)
    cone = [(_revolve([(0.0, 0.0), (0.14, 0.0), (0.09, 0.36)], 8), orange), (_revolve([(0.09, 0.36), (0.07, 0.5)], 8), white),
            (_revolve([(0.07, 0.5), (0.03, 0.72), (0.0, 0.72)], 8), orange), (_box([0.0, 0.02, 0.0], [0.38, 0.04, 0.38]), (0.1, 0.1, 0.1))]
    return [(_lay(p), c) for p, c in cone], False


def _standing_cone(rng):
    """A cone stood up by somebody to mark a hole in the road."""
    orange, white = _jitter(rng, (0.95, 0.38, 0.05), 0.05), (0.92, 0.92, 0.9)
    return [(_revolve([(0.0, 0.0), (0.14, 0.0), (0.09, 0.36)], 10), orange), (_revolve([(0.09, 0.36), (0.07, 0.5)], 10), white),
            (_revolve([(0.07, 0.5), (0.03, 0.72), (0.0, 0.72)], 10), orange),
            (_box([0.0, 0.02, 0.0], [0.38, 0.04, 0.38]), (0.1, 0.1, 0.1))], False


def _ladder(rng):
    length, wide = rng.uniform(1.8, 3.6), rng.uniform(0.36, 0.46)
    colour = _pick(rng, [(0.72, 0.73, 0.75), (0.85, 0.65, 0.08), (0.80, 0.35, 0.08)])
    rails = [(_box([x, 0.04, 0.0], [0.04, 0.08, length]), colour) for x in (-0.5 * wide, 0.5 * wide)]
    rungs = [(_box([0.0, 0.04, z], [wide, 0.03, 0.03]), _pick(rng, METAL)) for z in np.arange(-0.5 * length + 0.15, 0.5 * length, 0.3)]
    return rails + rungs, True


def _mattress(rng):
    size = [rng.uniform(0.9, 1.5), rng.uniform(0.15, 0.25), rng.uniform(1.85, 2.0)]
    colour = _pick(rng, [(0.88, 0.86, 0.80), (0.75, 0.80, 0.88), (0.62, 0.62, 0.65), (0.82, 0.78, 0.66)])
    return [(_box([0.0, 0.5 * size[1], 0.0], size), colour),
            (_box([0.0, 0.5 * size[1], 0.0], [size[0] + 0.01, 0.03, size[2] + 0.01]), _jitter(rng, colour, 0.25))], False


def _bucket(rng):
    colour = _any_colour(rng) if rng.random() < 0.6 else _pick(rng, [(0.9, 0.9, 0.88), (0.9, 0.45, 0.08)])
    return [(_lay(_revolve([(0.0, 0.0), (0.13, 0.0), (0.155, 0.37), (0.145, 0.37), (0.12, 0.02)], 10)), colour)], False


def _branch(rng):
    colour = _pick(rng, BARK, 0.1)
    parts = []
    main = rng.uniform(1.2, 3.0)
    r = rng.uniform(0.04, 0.09)
    parts.append((_lay(_cylinder(r, main, 6)) + [0.0, 0.0, -0.5 * main], colour))
    for _ in range(int(rng.integers(2, 5))):
        at, length, angle = rng.uniform(-0.4, 0.45) * main, rng.uniform(0.3, 0.9) * main * 0.6, rng.uniform(-1.2, 1.2)
        twig = _turn(_lay(_cylinder(0.6 * r, length, 5)), _rot_y(angle)) + [0.0, 0.0, at]
        parts.append((twig, colour))
    return parts, False


def _rock(rng):
    size = rng.uniform(0.2, 0.55)
    radii = (size * rng.uniform(0.8, 1.3), size * rng.uniform(0.5, 0.85), size * rng.uniform(0.8, 1.3))
    return [(_blob(rng, radii, 0.22, flat=0.3), _pick(rng, STONE))], size > 0.3


def _hubcap(rng):
    r = rng.uniform(0.17, 0.22)
    return [(_revolve([(0.0, 0.05), (0.3 * r, 0.05), (r, 0.0)], 12), _pick(rng, METAL[:2] + [(0.78, 0.79, 0.8)]))], False


def _muffler(rng):
    metal = _pick(rng, [(0.42, 0.33, 0.25), (0.50, 0.48, 0.46), (0.35, 0.28, 0.22)], 0.1)
    can = _turn(_cylinder(0.12, 0.5, 10), [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]])
    pipe = _cylinder(0.025, rng.uniform(0.6, 1.4), 6) + [0.0, 0.5, 0.0]
    return [(_lay(can), metal), (_lay(pipe), metal)], True


def _bumper(rng):
    colour = _any_colour(rng) if rng.random() < 0.7 else (0.1, 0.1, 0.1)
    parts, n, length = [], 5, rng.uniform(1.2, 1.8)
    bend = rng.uniform(0.15, 0.35)
    for k in range(n):
        angle = (k - (n - 1) / 2) * bend
        middle = np.array([(1.0 - math.cos(angle)) * 0.6 * length, 0.0, math.sin(angle) * 0.6 * length])
        piece = _turn(_box([0.0, 0.06, 0.0], [0.22, 0.12, length / n + 0.02]), _rot_y(-angle))
        parts.append((piece + middle, colour))
    return parts, False


def _cooler(rng):
    colour = _any_colour(rng)
    size = [rng.uniform(0.32, 0.42), rng.uniform(0.32, 0.4), rng.uniform(0.5, 0.7)]
    return [(_box([0.0, 0.5 * size[1], 0.0], size), colour),
            (_box([0.0, size[1] + 0.02, 0.0], [size[0] + 0.02, 0.04, size[2] + 0.02]), (0.9, 0.9, 0.88))], False


def _suitcase(rng):
    colour = _any_colour(rng) if rng.random() < 0.5 else _pick(rng, [(0.08, 0.08, 0.09), (0.12, 0.15, 0.3), (0.4, 0.4, 0.42)])
    size = [rng.uniform(0.4, 0.5), rng.uniform(0.2, 0.28), rng.uniform(0.6, 0.78)]
    return [(_box([0.0, 0.5 * size[1], 0.0], size), colour),
            (_box([0.0, 0.5 * size[1], 0.5 * size[2] + 0.03], [0.14, 0.03, 0.06]), (0.1, 0.1, 0.1))], False


def _sheet(rng):
    size = [rng.uniform(0.6, 1.2), 0.012, rng.uniform(1.0, 2.2)]
    tilt = rng.uniform(0.0, 0.25)
    sheet = _turn(_box([0.0, 0.0, 0.0], size), [[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    sheet = sheet - [0.0, sheet[..., 1].min(), 0.0]
    return [(sheet, _pick(rng, METAL))], True


def _crate(rng):
    s = rng.uniform(0.45, 0.8)
    wood = _pick(rng, WOOD, 0.1)
    parts = [(_box([0.0, 0.5 * s, 0.0], [s, s, s]), wood)]
    parts += [(_box([0.0, y, 0.0], [s + 0.02, 0.06, s + 0.02]), _jitter(rng, wood, 0.2)) for y in (0.1 * s, 0.9 * s)]
    return parts, False


def _tarp(rng):
    colour = _pick(rng, [(0.15, 0.30, 0.60), (0.45, 0.40, 0.28), (0.25, 0.35, 0.2), (0.75, 0.45, 0.1)])
    radii = (rng.uniform(0.6, 1.0), rng.uniform(0.06, 0.12), rng.uniform(0.7, 1.2))
    return [(_blob(rng, radii, 0.3, flat=0.6), colour)], False


def _ride_on(kind: str, how: str):
    """A scooter or skateboard (``actors.boards``) dropped somewhere, as it was left:

    ``"side"`` on its side, ``"flipped"`` wheels up, ``"wheels"`` on its wheels, ``"stand"``
    stood up (an electric scooter on its stand, leaning a little; a kick scooter propped).
    Its triangles come ready made, with their own normals (see :func:`make`).
    """
    def build(rng):
        from .actors.boards import build_board, random_board_spec
        from .actors.mesh import rot_z

        sort = kind if kind != "scooter" else ("e_scooter" if rng.random() < 0.45 else "kick_scooter")
        spec = random_board_spec(int(rng.integers(1 << 30)), sort)
        rows = np.array(build_board(spec).triangles, dtype=float)
        turn = {"side": rot_z(float(rng.choice([-1.0, 1.0])) * (0.5 * math.pi - 0.08)), "flipped": rot_z(math.pi),
                "wheels": np.eye(3), "stand": rot_z(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.06, 0.12)))}[how]
        rows[:, :3] = rows[:, :3] @ turn.T
        rows[:, 3:6] = rows[:, 3:6] @ turn.T
        rows[:, 1] -= rows[:, 1].min()
        return rows, True
    return build


KINDS: Tuple[Kind, ...] = (
    Kind("tyre", 9, _tyre), Kind("tread", 10, _tread), Kind("plank", 8, _plank), Kind("pallet", 3, _pallet),
    Kind("drum", 5, _drum), Kind("bag", 8, _bag), Kind("carton", 7, _carton), Kind("block", 4, _block),
    Kind("cone", 4, _fallen_cone), Kind("ladder", 3, _ladder), Kind("mattress", 3, _mattress),
    Kind("bucket", 4, _bucket), Kind("branch", 6, _branch), Kind("rock", 4, _rock), Kind("hubcap", 4, _hubcap),
    Kind("muffler", 3, _muffler), Kind("bumper", 4, _bumper), Kind("cooler", 3, _cooler),
    Kind("suitcase", 3, _suitcase), Kind("sheet", 3, _sheet), Kind("crate", 3, _crate), Kind("tarp", 3, _tarp),
    # (A scooter or a skateboard in the lane is rare: one dropped, or kicked off the sidewalk.)
    Kind("scooter", 1, _ride_on("scooter", "side")), Kind("skateboard", 0.7, _ride_on("skateboard", "wheels")),
)

#: Scooters and skateboards as they are left about the place (see ``_left_about``).
LEFT_ABOUT = {
    "scooter_side": Kind("scooter", 0, _ride_on("scooter", "side")),
    "e_scooter_stand": Kind("scooter", 0, _ride_on("e_scooter", "stand")),
    "kick_scooter_stand": Kind("scooter", 0, _ride_on("kick_scooter", "stand")),
    "skateboard": Kind("skateboard", 0, _ride_on("skateboard", "wheels")),
    "skateboard_flipped": Kind("skateboard", 0, _ride_on("skateboard", "flipped")),
}


#: A cone standing by a pothole (see ``roads.plan.CONED``): not one of the things lying about.
STANDING_CONE = Kind("cone", 0, _standing_cone)


# -- one thing, and all of them ------------------------------------------------------------


def _triangles(parts: Parts, at, yaw: float) -> np.ndarray:
    """``parts`` turned by ``yaw`` and put at ``at`` (x, y, z): ``(n, 10)`` x y z, normal, r g b a."""
    out = []
    turn = _rot_y(yaw)
    for tris, colour in parts:
        local = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
        # Each part faces outwards, however its triangles were wound.
        normal = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
        outward = ((local.mean(axis=1) - local.reshape(-1, 3).mean(axis=0)) * normal).sum(axis=1) < 0.0
        local[outward] = local[outward][:, ::-1]
        normal = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        world = local @ turn.T + np.asarray(at, dtype=float)
        rows = np.empty((len(local) * 3, 10))
        rows[:, :3] = world.reshape(-1, 3)
        rows[:, 3:6] = np.repeat(normal @ turn.T, 3, axis=0)
        rows[:, 6:9] = colour
        rows[:, 9] = 1.0
        out.append(rows)
    return np.concatenate(out)


@dataclass
class Item:
    """One thing lying in the road."""

    kind: str
    x: float
    y: float
    z: float
    yaw: float
    half_len: float               # along ``yaw``
    half_wid: float
    height: float
    radar: bool                   # whether it gives the radar a return
    mesh: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 10)))
    where: str = "lane"           # "lane" (the car's own), "edge" of it, "off" the road, by a "hole" (a cone),
                                  # or (a scooter or skateboard left about) on a "sidewalk", "shoulder" or in a "yard"


def make(kind: Kind, rng, at, yaw: float) -> Item:
    """One ``kind`` lying at ``at`` (x, y, z on the road), turned ``yaw``."""
    parts, radar = kind.build(rng)
    if isinstance(parts, np.ndarray):
        # Ready made: (n, 10) rows with their own normals and colours.
        rows = parts
        lo, hi = rows[:, :3].min(axis=0), rows[:, :3].max(axis=0)
        middle = 0.5 * (lo + hi)
        turn = _rot_y(yaw)
        mesh = rows.copy()
        mesh[:, :3] = (rows[:, :3] - [middle[0], 0.0, middle[2]]) @ turn.T + np.asarray(at, dtype=float)
        mesh[:, 3:6] = rows[:, 3:6] @ turn.T
        mesh[:, 9] = 1.0
        return Item(kind.name, float(at[0]), float(at[1]), float(at[2]), float(yaw), 0.5 * float(hi[2] - lo[2]),
                    0.5 * float(hi[0] - lo[0]), float(hi[1] - lo[1]), bool(radar), mesh.astype("f4"))
    points = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 3) for p, _ in parts])
    lo, hi = points.min(axis=0), points.max(axis=0)
    middle = 0.5 * (lo + hi)
    # Centred over where it lies.
    parts = [(np.asarray(p, dtype=float) - [middle[0], 0.0, middle[2]], c) for p, c in parts]
    mesh = _triangles(parts, at, yaw)
    return Item(kind.name, float(at[0]), float(at[1]), float(at[2]), float(yaw), 0.5 * float(hi[2] - lo[2]),
                0.5 * float(hi[0] - lo[0]), float(hi[1] - lo[1]), bool(radar), mesh.astype("f4"))


@dataclass
class Debris:
    """Everything lying in the roads of a world."""

    items: List[Item] = field(default_factory=list)
    level: str = "some"

    def __len__(self) -> int:
        return len(self.items)

    def mesh(self) -> np.ndarray:
        """``(n, 10)`` triangles of all of them."""
        if not self.items:
            return np.zeros((0, 10), dtype="f4")
        return np.concatenate([i.mesh for i in self.items]).astype("f4")

    def radar_vertices(self) -> np.ndarray:
        """Per vertex of :meth:`mesh`: whether the radar gets anything back from it."""
        if not self.items:
            return np.zeros(0, dtype=bool)
        return np.concatenate([np.full(len(i.mesh), i.radar) for i in self.items])

    def boxes(self) -> Dict[str, np.ndarray]:
        """Each as a box on the ground, as :meth:`Traffic.boxes` gives road users (kind ``THING``)."""
        from .truth import THING

        n = len(self.items)
        get = lambda name: np.array([getattr(i, name) for i in self.items], dtype=float)
        zeros = np.zeros(n)
        return {"x": get("x"), "z": get("z"), "y": get("y"), "yaw": get("yaw"),
                "half_len": np.maximum(get("half_len"), 0.1), "half_wid": np.maximum(get("half_wid"), 0.1),
                "vx": zeros, "vz": zeros, "klass": np.full(n, THING, dtype=np.int64), "height": get("height"),
                "uid": np.arange(n, dtype=np.int64) + UID_BASE}

    def struck(self, x: float, z: float, yaw: float, half_len: float, half_wid: float, bottom: float,
               top: float, wheels=None, tyre: float = 0.2, clearance: float = 0.0) -> np.ndarray:
        """Which of them a car's box at ``x, z`` touches (indices).

        With ``wheels`` (each wheel's ``(x, z)``, ``tyre`` wide), what is lower than the car's
        underside (``clearance``) is touched only by a wheel: it may pass between them.
        """
        from .traffic.collide import _box_hits

        rows = self.solid()
        if not len(rows):
            return np.zeros(0, dtype=int)
        reach = math.hypot(half_len, half_wid) + np.hypot(rows[:, 3], rows[:, 4])
        near = np.flatnonzero((np.abs(rows[:, 0] - x) < reach) & (np.abs(rows[:, 1] - z) < reach)
                              & (rows[:, 5] < top) & (rows[:, 6] > bottom))
        if not near.size:
            return near
        hit = _box_hits(x, z, yaw, half_len, half_wid, *(rows[near, k] for k in (0, 1, 2, 3, 4)))
        if wheels is not None:
            low = np.array([self.items[i].height < clearance for i in near])
            rolled = np.zeros(len(near), dtype=bool)
            for wx, wz in np.asarray(wheels, dtype=float).reshape(-1, 2):
                rolled |= _box_hits(float(wx), float(wz), yaw, 0.18, 0.5 * tyre, *(rows[near, k] for k in (0, 1, 2, 3, 4)))
            hit = np.where(low, rolled, hit)
        return near[hit]

    def solid(self) -> np.ndarray:
        """``(n, 7)`` boxes for the crash check: x z yaw half_len half_wid bottom top.

        Anything the car can touch counts, however low (a strip of tread is still struck).
        """
        rows = [(i.x, i.z, i.yaw, i.half_len, i.half_wid, i.y - 0.5, i.y + max(i.height, 0.15)) for i in self.items]
        return np.asarray(rows, dtype=float).reshape(-1, 7)


def strike_cost(item: Item, speed: float) -> float:
    """What striking ``item`` at ``speed`` [m/s] costs: by how big it is, how hard, and how fast.

    Size goes as the square root of its bulk (a tyre counts for half a drum), and even a
    touch at a crawl costs a quarter of what it would at speed.
    """
    bulk = 8.0 * item.half_len * item.half_wid * max(item.height, 0.03)
    size = math.sqrt(min(bulk / STRIKE_SIZE, 1.0))
    pace = 0.25 + 0.75 * min(max(speed, 0.0) / STRIKE_SPEED, 1.0)
    return STRIKE_LEAST + (STRIKE_MOST - STRIKE_LEAST) * size * SOFT.get(item.kind, 1.0) * pace


def _choose(rng) -> Kind:
    weights = np.array([k.weight for k in KINDS], dtype=float)
    return KINDS[int(rng.choice(len(KINDS), p=weights / weights.sum()))]


#: What a load shed tends to be: several of the one sort, or of these.
SHED = ("bag", "carton", "plank", "bucket", "block", "tread", "branch", "crate", "pallet")

Spot = Tuple[float, float, float, str, str]        # x, y, z, where, kind ('' for any)


def level_of(amount, rng) -> str:
    """The level a drive gets: drawn by :data:`LEVELS` for ``"random"`` (or None), else as given.

    A number is the old density: none at 0, a great deal above it.
    """
    if amount is None or amount == "random":
        names = list(LEVELS)
        weights = np.array([LEVELS[n] for n in names])
        return names[int(rng.choice(len(names), p=weights / weights.sum()))]
    if isinstance(amount, str):
        if amount not in LEVELS:
            raise ValueError(f"debris: {amount!r} is none of {sorted(LEVELS)} or 'random'")
        return amount
    return "lots" if float(amount) > 0.0 else "none"


def _free(route) -> List[Tuple[float, float]]:
    """Stretches of the route clear of its turns, stops and lane changes: ``(from, to)`` stations."""
    s = np.asarray(route.s, dtype=float)
    busy = [(m["s"] - 25.0, m.get("end_s", m["s"]) + 15.0) for m in route.maneuvers]
    busy += [(st["s"] - 20.0, st["s"] + 20.0) for st in route.stops]
    busy += [(c["s"] - 10.0, c["end_s"] + 10.0) for c in route.lane_changes]
    out, at = [], 150.0
    for a, b in sorted(busy) + [(s[-1] - 30.0, math.inf)]:
        if a > at + 1.0:
            out.append((at, a))
        at = max(at, b)
    return out


def _route_spots(world, rng, level: str) -> List[Spot]:
    """Places in the car's own lane along its route, clear of its turns and stops.

    Anywhere across the lane, now and then at its edge; with ``many`` or ``lots`` a share
    of them are heaps of several, a few metres apart.
    """
    route = world.route
    s, points = np.asarray(route.s, dtype=float), np.asarray(route.points, dtype=float)
    if len(s) < 2 or level == "none":
        return []
    free = _free(route)
    room = sum(b - a for a, b in free)
    if room <= 0.0:
        return []
    count = {"few": int(rng.integers(1, 4)), "some": int(rng.integers(4, 7)), "many": int(rng.integers(7, 13)),
             "lots": max(int(rng.poisson(room / LOTS_GAP)), 12)}[level]
    middle = -float(world.convention.side_sign)            # the way to the middle of the road, left-positive

    def place(at: float, off: float) -> Tuple[float, float, float]:
        j = min(max(int(np.searchsorted(s, at)), 1), len(s) - 1)
        d = points[j] - points[j - 1]
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        x, z = points[j] + np.array([-d[1], d[0]]) * off
        return float(x), float(np.interp(at, s, route.height)), float(z)

    out: List[Spot] = []
    taken: List[float] = []
    made, tries = 0, 0
    while made < count and tries < 40 * count:
        tries += 1
        # Somewhere free along the route, as likely anywhere as anywhere else.
        pick = rng.uniform(0.0, room)
        for a, b in free:
            if pick <= b - a:
                at = a + pick
                break
            pick -= b - a
        if any(abs(at - o) < (LOTS_SPACING if level == "lots" else SPACING) for o in taken):
            continue
        taken.append(at)
        edge = rng.random() < 0.25
        off = -middle * rng.uniform(1.0, 1.4) if edge else rng.uniform(-0.9, 0.9)
        if level in ("many", "lots") and rng.random() < HEAP:
            # A load shed: a few of a sort, strewn along a few metres, about the same line.
            kind = str(rng.choice(SHED))
            for k in range(max(min(int(rng.integers(2, 5)), count - made), 1)):
                along = at + k * rng.uniform(1.5, 4.0)
                mix = kind if rng.random() < 0.7 else str(rng.choice(SHED))
                out.append((*place(along, off + rng.uniform(-0.5, 0.5)), "edge" if edge else "lane", mix))
                made += 1
        else:
            out.append((*place(at, off), "edge" if edge else "lane", ""))
            made += 1
    return out


def _off_spots(world, rng) -> List[Spot]:
    """Off the road beside every road: verges, grass, sidewalks; and at the corners of junctions."""
    out: List[Spot] = []
    terrain = getattr(world, "terrain", None)
    if terrain is None:
        return out
    for built in world.built.edges.values():
        edge = built.edge
        length = edge.length
        if length < 40.0:
            continue
        half = float(edge.spec.half_width)
        n = int(rng.poisson(OFF_PER_KM * length / 1000.0))
        # ...and a couple by each end, where it meets a junction: its corners.
        ends = [(float(rng.uniform(6.0, 14.0)) if rng.random() < 0.5 else length - float(rng.uniform(6.0, 14.0)))
                for _ in range(int(rng.integers(0, 3)))]
        for at in [float(rng.uniform(10.0, length - 10.0)) for _ in range(n)] + ends:
            k = int(np.clip(np.searchsorted(built.s, at), 0, len(built.s) - 1))
            if int(built.span_code[k]) != 0:
                continue                                       # not off a bridge, nor in a tunnel
            off = float(rng.choice([-1.0, 1.0])) * (half + float(rng.uniform(0.6, 4.0)))
            x, z = edge.offset_point(at, off)
            out.append((float(x), float(terrain.get_height(float(x), float(z))), float(z), "off", ""))
    return out


def _hole_cones(world, seed: int) -> List[Item]:
    """The cones somebody stood round a few of the potholes (``cones`` of a road's features):
    whatever else lies about, for they are part of the road.  Hitting one costs, as any thing."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 6031])
    built = getattr(world, "built", None)
    surface = getattr(built, "surface", None)
    out: List[Item] = []
    for b in (getattr(built, "edges", None) or {}).values():
        for f in getattr(b, "features", None) or ():
            for s, off in f.get("cones", ()):
                x, z = b.edge.offset_point(float(s), float(off))
                hit = surface.query(x, z, True) if surface is not None else None
                y = float(hit[0]) if hit is not None else float(world.terrain.get_height(x, z))
                item = make(STANDING_CONE, rng, (x, y + 0.005, z), float(rng.uniform(0.0, 2.0 * math.pi)))
                item.where = "hole"
                out.append(item)
    return out


#: Scooters and skateboards left about [per km]: of sidewalk (each side), of road with a
#: shoulder wide enough to leave one on (not a highway's), and the share of homes with one in the yard.
LEFT_ON_SIDEWALK, LEFT_ON_SHOULDER, LEFT_IN_YARD = 1.5, 0.4, 0.12


def _left_about(world, seed: int) -> List[Item]:
    """Scooters and skateboards left about, whatever else lies in the road: on the sidewalks
    (lying, or stood up on a stand), on a wide shoulder (an electric scooter parked), and in
    front yards (a child's, dropped).  They are not in anybody's way, except on a narrow walk."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 6037])
    built, terrain = getattr(world, "built", None), getattr(world, "terrain", None)
    if built is None or terrain is None or not getattr(built, "edges", None):
        return []
    from .roads.streetscape import KERB_HEIGHT, sidewalk_stretches

    spots = []                                   # x, y, z, yaw, which, where
    for b in built.edges.values():
        edge, spec = b.edge, b.edge.spec
        half = float(spec.half_width)

        def along(at: float) -> float:
            a, c = np.asarray(edge.offset_point(max(at - 1.0, 0.0), 0.0)), np.asarray(edge.offset_point(min(at + 1.0, edge.length), 0.0))
            return math.atan2(float(c[0] - a[0]), float(c[1] - a[1]))
        for side, lo, hi, width in sidewalk_stretches(built, b):
            for _ in range(int(rng.poisson(LEFT_ON_SIDEWALK * (hi - lo) / 1000.0))):
                at = float(rng.uniform(lo + 3.0, max(hi - 3.0, lo + 3.01)))
                off = side * (half + float(rng.uniform(0.35, max(width - 0.35, 0.4))))
                x, z = edge.offset_point(at, off)
                y = b.surface_height(at, side * half) + KERB_HEIGHT
                if not math.isfinite(y):
                    continue
                which = str(rng.choice(["scooter_side", "e_scooter_stand", "kick_scooter_stand", "skateboard",
                                        "skateboard_flipped"], p=[0.35, 0.3, 0.1, 0.15, 0.1]))
                # Stood up, it is stood along the walk; dropped, any way.
                yaw = along(at) + (float(rng.choice([0.0, math.pi])) if which.endswith("stand") else float(rng.uniform(0, 2 * math.pi)))
                spots.append((float(x), float(y), float(z), yaw, which, "sidewalk"))
        if (spec.shoulder >= 0.5 and spec.road_class in ("rural", "street", "arterial") and edge.length > 60.0
                and not sidewalk_stretches(built, b)):
            for _ in range(int(rng.poisson(LEFT_ON_SHOULDER * edge.length / 1000.0))):
                at = float(rng.uniform(20.0, edge.length - 20.0))
                k = int(np.clip(np.searchsorted(b.s, at), 0, len(b.s) - 1))
                if int(b.span_code[k]) != 0:
                    continue
                side = float(rng.choice([-1.0, 1.0]))
                x, z = edge.offset_point(at, side * (half + 0.55 * float(spec.shoulder)))
                y = float(terrain.get_height(float(x), float(z)))
                spots.append((float(x), y, float(z), along(at) + float(rng.choice([0.0, math.pi])), "e_scooter_stand", "shoulder"))
    homes = (getattr(world, "buildings", None) or {}).get("instances", [])
    if homes:
        from .traffic.paths import _yard_paths

        for path in _yard_paths(world, rng):
            if rng.random() > LEFT_IN_YARD or len(path) < 3:
                continue
            p = path[int(rng.integers(1, len(path)))]
            a = float(rng.uniform(0.0, 2.0 * math.pi))
            x, z = float(p[0]) + 1.2 * math.cos(a), float(p[2]) + 1.2 * math.sin(a)
            which = str(rng.choice(["scooter_side", "skateboard", "skateboard_flipped"], p=[0.6, 0.25, 0.15]))
            spots.append((x, float(terrain.get_height(x, z)), z, float(rng.uniform(0.0, 2.0 * math.pi)), which, "yard"))
    out: List[Item] = []
    for x, y, z, yaw, which, where in spots:
        item = make(LEFT_ABOUT[which], rng, (x, y + 0.004, z), yaw)
        item.where = where
        out.append(item)
    return out


def scatter(world, seed: int, amount="random") -> Debris:
    """Things lying about ``world``'s roads (none within 100 m of where the car starts).

    ``amount`` is a level of :data:`LEVELS`, or ``"random"`` to draw one; at any level, the
    cones stood round a few potholes are put out as well (see ``_hole_cones``), and the
    scooters and skateboards left on sidewalks, shoulders and in yards (``_left_about``).  Hands them to
    ``world`` too: their triangles as ``world.debris`` (drawn with the street furniture),
    with ``world.debris_radar`` saying which the radar sees, and their boxes as
    ``world.debris_boxes`` for the crash check.
    """
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 6029])
    level = level_of(amount, rng)
    spots = _route_spots(world, rng, level) + (_off_spots(world, rng) if level == "lots" else [])
    start = np.asarray(world.route.points[0], dtype=float) if len(world.route.points) else np.zeros(2)
    items: List[Item] = []
    surface = getattr(getattr(world, "built", None), "surface", None)
    by_name = {k.name: k for k in KINDS}
    for x, y, z, where, kind in spots:
        if math.hypot(x - start[0], z - start[1]) < 100.0 or not math.isfinite(y):
            continue
        if surface is not None:
            hit = surface.query(x, z, True, None, y)
            if where == "off":
                # Off the road, and not on another one (a lane someone drives in).
                if hit is not None and hit[1]:
                    continue
            else:
                # On the paved deck itself, at its height there (the crown, a bridge's deck).
                if hit is None or not hit[1]:
                    continue
                y = float(hit[0])
        if any(math.hypot(x - i.x, z - i.z) < 1.2 for i in items):
            continue                                           # not one on top of another
        item = make(by_name[kind] if kind else _choose(rng), rng, (x, y + 0.005, z), float(rng.uniform(0.0, 2.0 * math.pi)))
        item.where = where
        items.append(item)
    items += _hole_cones(world, seed)
    surface = getattr(getattr(world, "built", None), "surface", None)
    for item in _left_about(world, seed):
        if math.hypot(item.x - start[0], item.z - start[1]) < 100.0:
            continue
        if surface is not None and item.where != "sidewalk":
            hit = surface.query(item.x, item.z, True, None, item.y)
            if hit is not None and hit[1]:
                continue                                       # not stood in another road's lane
        if any(math.hypot(item.x - i.x, item.z - i.z) < 1.2 for i in items):
            continue
        items.append(item)
    debris = Debris(items, level)
    world.debris = debris.mesh()
    world.debris_radar = debris.radar_vertices()
    world.debris_boxes = debris.solid()
    world._meshes = None                                     # the road's meshes take them in when next built
    return debris


#: Where a scooter or skateboard is left about (not lying in the road): see ``_left_about``.
LEFT_WHERE = ("sidewalk", "shoulder", "yard")

__all__ = ["Debris", "Item", "KINDS", "Kind", "LEFT_ABOUT", "LEFT_WHERE", "LEVELS", "level_of", "make", "scatter", "strike_cost"]
