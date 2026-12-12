"""Building models: a few low-poly shapes a scene, stretched and painted many ways.

A model is a shape: a house with a gable roof and a porch, a shop with an
awning, a tower in three tiers.  A scene makes a couple of dozen
(:func:`make_models`) and stands hundreds of buildings from them, each its
own width, depth and height, its own wall (brick, siding, stucco, metal,
glass ...), colours, windows and door (:func:`sample`).

Two things keep a stretched model looking right:

* every corner is a *share* of the building's size plus a *fixed* offset in
  metres, so walls stretch while a roof's rise, an eave's overhang, a chimney
  and a porch stay the size they are;
* nothing is modelled on a wall.  Windows, doors, shopfronts, bricks and
  boards are drawn by the shader (``render.py``) from where on the wall a
  pixel is, in metres, so they keep their size, fit the wall they are on, and
  cost no triangles.  With nothing lying on anything else, nothing flickers.

A vertex is 16 numbers: share (x, y, z), fixed (x, y, z), then where it is on
its face as ``u = ua * s + ub``, ``v = va * height + vb``, the face's size the
same way, which of width or depth ``s`` is, and what part of the building the
face is.  Width runs along x, depth along z with the front at +z, y is up
from the ground at the door.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VERTEX_FLOATS = 16

# Parts: what the shader draws on a face.
WALL, FRONT, BLANK, SHOP, ROOF, FLAT, TRIM, AWNING, CHIMNEY, UNIT, GABLE, BARN, GARAGE, UPPER = range(14)
# Wall materials.
STUCCO, BRICK, SIDING, PLANKS, METAL, CONCRETE, GLASS, STONE = range(8)
# Roof materials.
SHINGLE, SEAMED, GRAVEL, TILE = range(4)

KINDS = ("house", "apartment", "small", "store", "skyscraper", "shack", "farmhouse", "barn", "warehouse")

#: How far walls carry on below the door, to stand on sloping ground [m].
FOOTING = 3.0

Pair = Tuple[float, float]          # a share of the building's size, and metres on top


class Shape:
    """Collects the triangles of one model."""

    def __init__(self) -> None:
        self.rows: List[List[float]] = []
        self.porch_depth = 0.0              # how far a porch stands out from the front [m]

    def _vertex(self, x: Pair, y: Pair, z: Pair, uv, face, axis: int, part: int) -> None:
        self.rows.append([x[0], y[0], z[0], x[1], y[1], z[1], *uv, *face, float(axis), float(part)])

    def tri(self, points, uvs, face, axis: int, part: int) -> None:
        for (x, y, z), uv in zip(points, uvs):
            self._vertex(x, y, z, uv, face, axis, part)

    def quad(self, points, uvs, face, axis: int, part: int) -> None:
        for i in (0, 1, 2, 0, 2, 3):
            x, y, z = points[i]
            self._vertex(x, y, z, uvs[i], face, axis, part)

    def wall(self, a, b, y0: Pair, y1: Pair, part: int, floor: Optional[Pair] = None) -> None:
        """An upright wall from ``a`` to ``b`` (each ``(x, z)`` pairs), seen from its left-to-right side.

        ``floor`` is the height the wall's floors count from (``y0`` unless given).
        """
        (ax, az), (bx, bz) = a, b
        axis = 0 if abs(bx[0] - ax[0]) + abs(bx[1] - ax[1]) > 1e-9 else 1
        along = (abs(bx[0] - ax[0]), abs(bx[1] - ax[1])) if axis == 0 else (abs(bz[0] - az[0]), abs(bz[1] - az[1]))
        floor = y0 if floor is None else floor
        low = (y0[0] - floor[0], y0[1] - floor[1])
        high = (y1[0] - floor[0], y1[1] - floor[1])
        face = (*along, *high)
        self.quad([(ax, y0, az), (bx, y0, bz), (bx, y1, bz), (ax, y1, az)],
                  [(0.0, 0.0, *low), (*along, *low), (*along, *high), (0.0, 0.0, *high)], face, axis, part)

    def flat(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y: Pair, part: int = FLAT) -> None:
        face = (x1[0] - x0[0], x1[1] - x0[1], 0.0, 0.0)
        self.quad([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)],
                  [(0.0, 0.0, 0.0, 0.0), (face[0], face[1], 0.0, 0.0), (face[0], face[1], 0.0, 0.0),
                   (0.0, 0.0, 0.0, 0.0)], face, 0, part)

    def box(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y0: Pair, y1: Pair, sides=WALL, top: Optional[int] = None,
            footing: bool = False, top_at: Optional[Pair] = None, skip: str = "") -> None:
        """Four walls, ``sides`` one part or (front, right, back, left); ``top`` closes it.

        With ``footing`` the walls carry on below ``y0`` into the ground.
        ``top_at`` puts the lid lower than the walls' tops, leaving a parapet.
        ``skip`` names walls to leave out ("front", "right", "back", "left"):
        a wall built against another building's would lie in the same plane
        as it, and the two would flicker.
        """
        parts = (sides,) * 4 if isinstance(sides, int) else tuple(sides)
        low = (y0[0], y0[1] - FOOTING) if footing else y0
        if "front" not in skip:
            self.wall((x0, z1), (x1, z1), low, y1, parts[0], y0)      # at +z
        if "right" not in skip:
            self.wall((x1, z1), (x1, z0), low, y1, parts[1], y0)
        if "back" not in skip:
            self.wall((x1, z0), (x0, z0), low, y1, parts[2], y0)
        if "left" not in skip:
            self.wall((x0, z0), (x0, z1), low, y1, parts[3], y0)
        if top is not None:
            self.flat(x0, x1, z0, z1, top_at or y1, top)

    # -- roofs ----------------------------------------------------------------

    def _slope(self, corners, ridge_axis: int) -> None:
        """A roof slope; ``u`` runs along the ridge."""
        def along(p):
            return p[0] if ridge_axis == 0 else p[2]
        start = along(corners[0])
        uvs = [(along(p)[0] - start[0], along(p)[1] - start[1], 0.0, 0.0) for p in corners]
        if len(corners) == 3:
            self.tri(corners, uvs, (1.0, 0.0, 0.0, 0.0), ridge_axis, ROOF)
        else:
            self.quad(corners, uvs, (1.0, 0.0, 0.0, 0.0), ridge_axis, ROOF)

    def gable(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y: Pair, rise: float, eave: float = 0.4,
              along_x: bool = True, ends: int = GABLE) -> None:
        """Two slopes meeting at a ridge, and the two triangles of wall under its ends."""
        drop = 0.0                     # level with the wall's top, so the wall never shows through
        if along_x:
            mid = (0.5 * (z0[0] + z1[0]), 0.5 * (z0[1] + z1[1]))
            top, low = (y[0], y[1] + rise), (y[0], y[1] - drop)
            xa, xb = (x0[0], x0[1] - eave), (x1[0], x1[1] + eave)
            self._slope([(xa, low, (z1[0], z1[1] + eave)), (xb, low, (z1[0], z1[1] + eave)), (xb, top, mid), (xa, top, mid)], 0)
            self._slope([(xb, low, (z0[0], z0[1] - eave)), (xa, low, (z0[0], z0[1] - eave)), (xa, top, mid), (xb, top, mid)], 0)
            span = (z1[0] - z0[0], z1[1] - z0[1])
            for x, (za, zb) in ((x1, (z1, z0)), (x0, (z0, z1))):
                self.tri([(x, y, za), (x, y, zb), (x, top, mid)],
                         [(0.0, 0.0, 0.0, 0.0), (*span, 0.0, 0.0), (0.5 * span[0], 0.5 * span[1], 0.0, rise)],
                         (*span, 0.0, rise), 1, ends)
        else:
            mid = (0.5 * (x0[0] + x1[0]), 0.5 * (x0[1] + x1[1]))
            top, low = (y[0], y[1] + rise), (y[0], y[1] - drop)
            za, zb = (z0[0], z0[1] - eave), (z1[0], z1[1] + eave)
            self._slope([((x1[0], x1[1] + eave), low, zb), ((x1[0], x1[1] + eave), low, za), (mid, top, za), (mid, top, zb)], 1)
            self._slope([((x0[0], x0[1] - eave), low, za), ((x0[0], x0[1] - eave), low, zb), (mid, top, zb), (mid, top, za)], 1)
            span = (x1[0] - x0[0], x1[1] - x0[1])
            for z, (xa, xb) in ((z1, (x0, x1)), (z0, (x1, x0))):
                self.tri([(xa, y, z), (xb, y, z), (mid, top, z)],
                         [(0.0, 0.0, 0.0, 0.0), (*span, 0.0, 0.0), (0.5 * span[0], 0.5 * span[1], 0.0, rise)],
                         (*span, 0.0, rise), 0, ends)

    def hip(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y: Pair, rise: float, eave: float = 0.4,
            ridge: float = 0.4) -> None:
        """Four slopes; ``ridge`` is the ridge's share of the width (0 for a point)."""
        drop = 0.0                     # level with the wall's top, so the wall never shows through
        low, top = (y[0], y[1] - drop), (y[0], y[1] + rise)
        xa, xb = (x0[0], x0[1] - eave), (x1[0], x1[1] + eave)
        za, zb = (z0[0], z0[1] - eave), (z1[0], z1[1] + eave)
        mz = (0.5 * (z0[0] + z1[0]), 0.5 * (z0[1] + z1[1]))
        cx = 0.5 * (x0[0] + x1[0])
        half = 0.5 * ridge * (x1[0] - x0[0])
        ra, rb = (cx - half, 0.5 * (x0[1] + x1[1])), (cx + half, 0.5 * (x0[1] + x1[1]))
        if ridge > 1e-6:
            self._slope([(xa, low, zb), (xb, low, zb), (rb, top, mz), (ra, top, mz)], 0)
            self._slope([(xb, low, za), (xa, low, za), (ra, top, mz), (rb, top, mz)], 0)
        else:
            self._slope([(xa, low, zb), (xb, low, zb), (ra, top, mz)], 0)
            self._slope([(xb, low, za), (xa, low, za), (ra, top, mz)], 0)
        self._slope([(xb, low, zb), (xb, low, za), (rb, top, mz)], 1)
        self._slope([(xa, low, za), (xa, low, zb), (ra, top, mz)], 1)

    def shed(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y: Pair, rise: float, eave: float = 0.3,
             wall: int = BLANK) -> None:
        """One slope, high at the back, and the walls that fill in under it."""
        high, low = (y[0], y[1] + rise), (y[0], y[1] + 0.02)
        xa, xb = (x0[0], x0[1] - eave), (x1[0], x1[1] + eave)
        self._slope([(xa, low, (z1[0], z1[1] + eave)), (xb, low, (z1[0], z1[1] + eave)),
                     (xb, (y[0], y[1] + rise + 0.1), (z0[0], z0[1] - eave)), (xa, (y[0], y[1] + rise + 0.1), (z0[0], z0[1] - eave))], 0)
        span = (z1[0] - z0[0], z1[1] - z0[1])
        for x, (za, zb) in ((x1, (z1, z0)), (x0, (z0, z1))):
            back = zb if za is z1 else za
            self.tri([(x, y, z1), (x, y, z0), (x, high, z0)] if za is z1 else [(x, y, z0), (x, y, z1), (x, high, z0)],
                     [(0.0, 0.0, 0.0, 0.0), (*span, 0.0, 0.0), ((span[0], span[1], 0.0, rise) if za is z1 else (0.0, 0.0, 0.0, rise))],
                     (*span, 0.0, rise), 1, wall)
        self.wall((x1, z0), (x0, z0), y, high, wall)

    def gambrel(self, x0: Pair, x1: Pair, z0: Pair, z1: Pair, y: Pair, rise: float, eave: float = 0.4,
                ends: int = BARN) -> None:
        """A barn's roof: steep below, shallow above; the ridge runs front to back."""
        knee_y, top = (y[0], y[1] + 0.62 * rise), (y[0], y[1] + rise)
        za, zb = (z0[0], z0[1] - eave), (z1[0], z1[1] + eave)
        w = x1[0] - x0[0]
        mid = (0.5 * (x0[0] + x1[0]), 0.5 * (x0[1] + x1[1]))
        ka, kb = (x0[0] + 0.2 * w, x0[1]), (x1[0] - 0.2 * w, x1[1])
        ea, eb = (x0[0], x0[1] - 0.5 * eave), (x1[0], x1[1] + 0.5 * eave)
        low = (y[0], y[1] - 0.25)
        self._slope([(eb, low, zb), (eb, low, za), (kb, knee_y, za), (kb, knee_y, zb)], 1)
        self._slope([(kb, knee_y, zb), (kb, knee_y, za), (mid, top, za), (mid, top, zb)], 1)
        self._slope([(ea, low, za), (ea, low, zb), (ka, knee_y, zb), (ka, knee_y, za)], 1)
        self._slope([(ka, knee_y, za), (ka, knee_y, zb), (mid, top, zb), (mid, top, za)], 1)
        span = (w, x1[1] - x0[1])
        for z in (z1, z0):
            def uv(p, h):
                return (p[0] - x0[0], p[1] - x0[1], 0.0, h)
            face = (*span, 0.0, rise)
            self.quad([(x0, y, z), (x1, y, z), (kb, knee_y, z), (ka, knee_y, z)],
                      [uv(x0, 0.0), uv(x1, 0.0), uv(kb, 0.62 * rise), uv(ka, 0.62 * rise)], face, 0, ends)
            self.tri([(ka, knee_y, z), (kb, knee_y, z), (mid, top, z)],
                     [uv(ka, 0.62 * rise), uv(kb, 0.62 * rise), uv(mid, rise)], face, 0, ends)

    # -- fittings -------------------------------------------------------------

    def chimney(self, x: float, z: float, y: Pair, height: float, size: float = 0.7) -> None:
        h = 0.5 * size
        self.box((x, -h), (x, h), (z, -h), (z, h), (y[0], y[1] - 0.6), (y[0], y[1] + height), CHIMNEY, TRIM)

    def porch(self, x0: float, x1: float, front: Pair, depth: float, height: float = 2.5, posts: int = 2,
              roof: int = ROOF) -> None:
        """A step, a roof on posts, across shares ``x0``..``x1`` of the front."""
        z0, z1 = front, (front[0], front[1] + depth)
        a, b = (x0, 0.0), (x1, 0.0)
        self.porch_depth = max(self.porch_depth, depth)
        self.box(a, b, z0, z1, (0.0, -0.6), (0.0, 0.18), TRIM, TRIM, skip="back")
        self._slope([((x0, -0.2), (0.0, height), (z1[0], z1[1] + 0.25)), ((x1, 0.2), (0.0, height), (z1[0], z1[1] + 0.25)),
                     ((x1, 0.2), (0.0, height + 0.55), z0), ((x0, -0.2), (0.0, height + 0.55), z0)], 0)
        for k in range(posts):
            x = x0 + (x1 - x0) * (k / max(posts - 1, 1))
            inset = 0.12 if k == 0 else -0.12 if k == posts - 1 else 0.0
            self.box((x, inset - 0.07), (x, inset + 0.07), (z1[0], z1[1] - 0.2), (z1[0], z1[1] - 0.06),
                     (0.0, 0.18), (0.0, height + 0.05), TRIM)

    def awning(self, x0: Pair, x1: Pair, front: Pair, y: float, reach: float = 1.2, drop: float = 0.6) -> None:
        out = (front[0], front[1] + reach)
        hi, lo = (0.0, y), (0.0, y - drop)
        span = (x1[0] - x0[0], x1[1] - x0[1])
        self.quad([(x0, lo, out), (x1, lo, out), (x1, hi, front), (x0, hi, front)],
                  [(0.0, 0.0, 0.0, 0.0), (*span, 0.0, 0.0), (*span, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
                  (*span, 0.0, 1.0), 0, AWNING)
        for x in (x0, x1):
            self.tri([(x, lo, out), (x, hi, front), (x, lo, front)], [(0.0, 0.0, 0.0, 0.0)] * 3, (1.0, 0.0, 0.0, 1.0), 1, AWNING)

    def unit(self, x: float, z: float, y: Pair, size: Tuple[float, float, float]) -> None:
        """A box of plant on a roof."""
        sx, sy, sz = size
        self.box((x, -0.5 * sx), (x, 0.5 * sx), (z, -0.5 * sz), (z, 0.5 * sz), y, (y[0], y[1] + sy), UNIT, UNIT)

    def array(self) -> np.ndarray:
        return np.asarray(self.rows, dtype="f4").reshape(-1, VERTEX_FLOATS)


@dataclass
class BuildingModel:
    """One shape.  ``width``, ``depth`` and ``floors`` are the ranges it suits;
    ``above`` is how far its roof stands over its walls [m]."""

    kind: str
    vertices: np.ndarray
    width: Pair
    depth: Pair
    floors: Tuple[int, int]
    above: float = 0.0
    traits: Dict[str, float] = field(default_factory=dict)

    @property
    def triangles(self) -> int:
        return len(self.vertices) // 3


L, R, B, F = (-0.5, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.5, 0.0)      # left, right, back, front
GROUND, TOP = (0.0, 0.0), (1.0, 0.0)


def _house(rng) -> BuildingModel:
    s = Shape()
    wing = rng.random() < 0.4
    garage = wing and rng.random() < 0.6
    main_r = (0.12, 0.0) if wing else R
    front = (FRONT, WALL, WALL, WALL)
    s.box(L, main_r, B, F, GROUND, TOP, front, footing=True)
    rise = float(rng.uniform(1.5, 3.0))
    roof = rng.choice(["gable", "gable", "hip", "cross"])
    if roof == "hip":
        s.hip(L, main_r, B, F, TOP, rise, ridge=float(rng.uniform(0.3, 0.55)))
    else:
        s.gable(L, main_r, B, F, TOP, rise, along_x=roof == "gable")
    above = rise
    if wing:
        # A lower wing to one side, set back a little: often the garage.
        wing_top = (0.0, 2.7) if garage else (1.0, -0.4)
        wz = (0.5, -float(rng.uniform(0.8, 2.0)))
        s.box(main_r, R, (-0.3, 0.0), wz, GROUND, wing_top, (GARAGE if garage else WALL, WALL, WALL, BLANK), footing=True, skip="left")
        s.gable(main_r, R, (-0.3, 0.0), wz, wing_top, 0.7 * rise, along_x=False)
    if rng.random() < 0.6:
        s.chimney(float(rng.uniform(-0.38, -0.2)), float(rng.uniform(-0.3, 0.1)), TOP, rise + 0.5)
        above = rise + 0.5
    if rng.random() < 0.55:
        span = float(rng.uniform(0.18, 0.3 if wing else 0.45))
        centre = -0.19 if wing else 0.0
        s.porch(centre - span, centre + span, F, float(rng.uniform(1.4, 2.2)))
    return BuildingModel("house", s.array(), (9.0, 16.0) if wing else (7.0, 12.0), (6.5, 10.0), (1, 2), above,
                         {"door": -0.19 if wing else 0.0, "porch": s.porch_depth})


def _apartment(rng) -> BuildingModel:
    s = Shape()
    parapet = float(rng.uniform(0.5, 1.1))
    s.box(L, R, B, F, GROUND, (1.0, parapet), (FRONT, WALL, WALL, WALL), FLAT, footing=True, top_at=TOP)
    above = parapet
    if rng.random() < 0.7:              # the stair head
        s.box((-0.1, -1.5), (-0.1, 1.5), (-0.15, -1.6), (-0.15, 1.6), TOP, (1.0, 2.6), BLANK, FLAT)
        above = 2.6
    if rng.random() < 0.5:              # a canopy over the door
        s.box((0.0, -1.6), (0.0, 1.6), F, (0.5, 1.5), (0.0, 2.7), (0.0, 2.95), TRIM, TRIM, skip="back")
    for _ in range(int(rng.integers(0, 3))):
        s.unit(float(rng.uniform(0.1, 0.4)), float(rng.uniform(-0.35, 0.35)), TOP, (1.6, 1.0, 1.2))
    return BuildingModel("apartment", s.array(), (14.0, 30.0), (11.0, 17.0), (3, 7), above, {"door": 0.0})


def _small(rng) -> BuildingModel:
    s = Shape()
    style = rng.choice(["parapet", "parapet", "hip", "step"])
    above = 0.6
    if style == "hip":
        s.box(L, R, B, F, GROUND, TOP, (FRONT, WALL, WALL, WALL), footing=True)
        above = float(rng.uniform(1.2, 2.0))
        s.hip(L, R, B, F, TOP, above, eave=0.6, ridge=0.5)
    elif style == "step":
        # A taller block behind a lower front.
        s.box(L, R, (0.1, 0.0), F, GROUND, (0.6, 0.5), (FRONT, WALL, BLANK, WALL), FLAT, footing=True, top_at=(0.6, 0.0), skip="back")
        s.box(L, R, B, (0.1, 0.0), GROUND, (1.0, 0.6), (UPPER, WALL, WALL, WALL), FLAT, footing=True, top_at=TOP)
    else:
        s.box(L, R, B, F, GROUND, (1.0, 0.6), (FRONT, WALL, WALL, WALL), FLAT, footing=True, top_at=TOP)
    if style != "hip":
        for _ in range(int(rng.integers(1, 3))):
            s.unit(float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.4, -0.05)), TOP, (1.8, 0.9, 1.4))
        above = 1.0
    return BuildingModel("small", s.array(), (9.0, 22.0), (9.0, 16.0), (1, 3), above, {"door": 0.0})


def _store(rng) -> BuildingModel:
    s = Shape()
    style = rng.choice(["flat", "false", "flat", "gable"])
    parapet = float(rng.uniform(0.5, 1.0))
    above = parapet
    if style == "gable":
        s.box(L, R, B, F, GROUND, TOP, (SHOP, BLANK, WALL, BLANK), footing=True)
        above = float(rng.uniform(1.4, 2.2))
        s.gable(L, R, B, F, TOP, above, along_x=False, eave=0.3, ends=BLANK)
    else:
        s.box(L, R, B, F, GROUND, (1.0, parapet), (SHOP, BLANK, WALL, BLANK), FLAT, footing=True, top_at=TOP)
        if style == "false":            # a front taller than the building behind it
            above = parapet + float(rng.uniform(0.8, 1.6))
            s.wall((L, F), (R, F), (1.0, parapet), (1.0, above), TRIM)
        if rng.random() < 0.6:
            s.unit(float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.4, 0.0)), TOP, (1.8, 0.9, 1.4))
    if rng.random() < 0.65:
        s.awning((-0.5, 0.25), (0.5, -0.25), F, 3.15, reach=float(rng.uniform(0.9, 1.5)))
    return BuildingModel("store", s.array(), (6.0, 26.0), (9.0, 17.0), (1, 3), above, {"door": 0.0})


def _skyscraper(rng) -> BuildingModel:
    s = Shape()
    tiers = int(rng.integers(1, 4))
    cuts = {1: [1.0], 2: [float(rng.uniform(0.55, 0.8)), 1.0], 3: [float(rng.uniform(0.4, 0.55)), float(rng.uniform(0.7, 0.85)), 1.0]}[tiers]
    inset, y0 = 0.0, 0.0
    for k, cut in enumerate(cuts):
        a, b = (-0.5 + inset, 0.0), (0.5 - inset, 0.0)
        part = (FRONT, WALL, WALL, WALL) if k == 0 else UPPER
        s.box(a, b, a, b, (y0, 0.0), (cut, 0.0), part, FLAT, footing=k == 0)
        y0, inset = cut, inset + float(rng.uniform(0.07, 0.13))
    crown = rng.choice(["none", "spire", "box", "pyramid"])
    above = 0.0
    edge = 0.5 - (inset - 0.1)
    if crown == "spire":
        above = float(rng.uniform(8.0, 18.0))
        s.box((0.0, -0.35), (0.0, 0.35), (0.0, -0.35), (0.0, 0.35), TOP, (1.0, above), UNIT)
    elif crown == "box":
        above = float(rng.uniform(3.0, 5.0))
        s.box((-0.5 * edge, 0.0), (0.5 * edge, 0.0), (-0.5 * edge, 0.0), (0.5 * edge, 0.0), TOP, (1.0, above), BLANK, FLAT)
    elif crown == "pyramid":
        above = float(rng.uniform(5.0, 10.0))
        s.hip((-edge, 0.0), (edge, 0.0), (-edge, 0.0), (edge, 0.0), TOP, above, eave=0.0, ridge=0.0)
    return BuildingModel("skyscraper", s.array(), (18.0, 32.0), (18.0, 32.0), (12, 34), above, {"door": 0.0})


def _shack(rng) -> BuildingModel:
    s = Shape()
    lean = float(rng.uniform(-0.12, 0.12))          # it has settled to one side
    top = (1.0, 0.0)
    for (a, b, part) in (((L, F), (R, F), FRONT), ((R, F), (R, B), BLANK), ((R, B), (L, B), BLANK), ((L, B), (L, F), BLANK)):
        (ax, az), (bx, bz) = a, b
        s.wall(a, b, (0.0, -FOOTING), top, part, GROUND)
    # Push the tops of the walls over.
    rows = s.rows
    for row in rows:
        if row[1] > 0.5:
            row[3] += lean
    start = len(rows)
    if rng.random() < 0.6:
        s.shed(L, R, B, F, TOP, float(rng.uniform(0.4, 0.9)), eave=0.35)
        above = 1.0
    else:
        above = float(rng.uniform(0.7, 1.2))
        s.gable(L, R, B, F, TOP, above, eave=0.3, along_x=bool(rng.random() < 0.5), ends=BLANK)
    for row in rows[start:]:
        row[3] += lean
    return BuildingModel("shack", s.array(), (2.8, 5.0), (3.0, 6.0), (1, 1), above, {"door": 0.0})


def _farmhouse(rng) -> BuildingModel:
    s = Shape()
    s.box(L, R, B, F, GROUND, TOP, (FRONT, WALL, WALL, WALL), footing=True)
    rise = float(rng.uniform(2.6, 3.6))
    cross = rng.random() < 0.5
    s.gable(L, R, B, F, TOP, rise, eave=0.5, along_x=not cross)
    # A porch the width of the front, and a kitchen built on at the back.
    s.porch(-0.46, 0.46, F, float(rng.uniform(1.8, 2.4)), posts=int(rng.integers(3, 5)))
    if rng.random() < 0.7:
        s.box((-0.2, 0.0), (0.45, 0.0), (-0.5, -3.2), B, GROUND, (0.0, 2.5), (BLANK, WALL, WALL, WALL), footing=True, skip="front")
        s._slope([((0.45, 0.3), (0.0, 2.4), (-0.5, -3.5)), ((-0.2, -0.3), (0.0, 2.4), (-0.5, -3.5)),
                  ((-0.2, -0.3), (0.0, 3.5), B), ((0.45, 0.3), (0.0, 3.5), B)], 0)
        for x in ((-0.2, 0.0), (0.45, 0.0)):
            s.tri([(x, (0.0, 2.5), (-0.5, -3.2)), (x, (0.0, 2.5), B), (x, (0.0, 3.5), B)], [(0.0,) * 4] * 3, (1.0, 0.0, 0.0, 1.0), 1, BLANK)
    s.chimney(float(rng.choice([-0.4, 0.4])), 0.0, TOP, rise + 0.7, size=0.8)
    return BuildingModel("farmhouse", s.array(), (8.0, 12.0), (6.5, 9.0), (2, 2), rise + 0.7, {"door": 0.0, "porch": s.porch_depth})


def _barn(rng) -> BuildingModel:
    s = Shape()
    s.box(L, R, B, F, GROUND, TOP, (BARN, BLANK, BARN, BLANK), footing=True)
    rise = float(rng.uniform(3.2, 4.4))
    if rng.random() < 0.65:
        s.gambrel(L, R, B, F, TOP, rise)
    else:
        s.gable(L, R, B, F, TOP, rise, along_x=False, ends=BARN)
    if rng.random() < 0.5:              # a lean-to down one side
        s.box((0.5, 0.0), (0.5, 3.6), (-0.4, 0.0), (0.4, 0.0), GROUND, (0.0, 2.3), BLANK, footing=True, skip="left")
        s._slope([((0.5, 3.9), (0.0, 2.2), (0.4, 0.3)), ((0.5, 3.9), (0.0, 2.2), (-0.4, -0.3)),
                  ((0.5, 0.0), (0.0, 3.5), (-0.4, -0.3)), ((0.5, 0.0), (0.0, 3.5), (0.4, 0.3))], 1)
    return BuildingModel("barn", s.array(), (8.0, 12.0), (10.0, 18.0), (1, 1), rise, {"door": 0.0})


def _warehouse(rng) -> BuildingModel:
    s = Shape()
    s.box(L, R, B, F, GROUND, TOP, (GARAGE, BLANK, BLANK, BLANK), footing=True)
    rise = float(rng.uniform(1.0, 2.2))
    if rng.random() < 0.7:
        s.gable(L, R, B, F, TOP, rise, eave=0.2, along_x=False, ends=BLANK)
    else:
        rise = 0.5
        s.flat(L, R, B, F, TOP)
    if rng.random() < 0.5:              # an office on the corner
        s.box((-0.5, 0.0), (-0.5, 7.0), F, (0.5, 4.0), GROUND, (0.0, 3.3), (FRONT, WALL, BLANK, WALL), FLAT, footing=True, skip="back")
    return BuildingModel("warehouse", s.array(), (18.0, 40.0), (14.0, 30.0), (1, 1), rise, {"door": 0.0})


_MAKERS = {"house": _house, "apartment": _apartment, "small": _small, "store": _store, "skyscraper": _skyscraper,
           "shack": _shack, "farmhouse": _farmhouse, "barn": _barn, "warehouse": _warehouse}

#: How many shapes of each kind a scene makes.
MODEL_COUNTS = {"house": 6, "apartment": 3, "small": 4, "store": 4, "skyscraper": 4, "shack": 2, "farmhouse": 2,
                "barn": 2, "warehouse": 2}


def make_models(rng, counts: Optional[Dict[str, int]] = None) -> List[BuildingModel]:
    """The shapes of one scene."""
    out: List[BuildingModel] = []
    for kind, count in (counts or MODEL_COUNTS).items():
        out.extend(_MAKERS[kind](rng) for _ in range(count))
    return out


# -- one building --------------------------------------------------------------


@dataclass
class Building:
    """A model stood somewhere, with its own size and finish.

    ``width`` x ``depth`` is its footprint and ``height`` its walls' [m];
    ``top`` is the highest point of it.  ``rotation`` turns its front (local
    +z) to face ``(sin, cos)`` of it on the map.
    """

    kind: str
    model: int
    width: float
    depth: float
    height: float
    above: float
    wall: Tuple[float, float, float]
    trim: Tuple[float, float, float]
    roof: Tuple[float, float, float]
    accent: Tuple[float, float, float]
    wall_material: int
    roof_material: int
    age: float
    seed: float
    bay: float
    window: Tuple[float, float]
    floor_height: float
    ground_height: float
    window_kind: int
    door: float = 0.0
    porch: float = 0.0          # depth of a porch across the front [m], 0 for none
    max_slope: float = 2.5
    center: Tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0
    base_height: float = 0.0

    @property
    def top(self) -> float:
        return self.base_height + self.height + self.above

    def row(self) -> List[float]:
        """What the shader is given of it (see ``render.INSTANCE_FORMAT``)."""
        return [self.center[0], self.base_height, self.center[1], self.rotation, self.width, self.height, self.depth,
                *self.wall, *self.trim, *self.roof, *self.accent,
                float(self.wall_material), float(self.roof_material), self.age, self.seed,
                self.bay, self.window[0], self.window[1], self.floor_height,
                self.ground_height, float(self.window_kind), self.door]


def _rgb(hex_colour: str) -> np.ndarray:
    return np.array([int(hex_colour[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def _pick(rng, colours: Sequence[str], jitter: float = 0.035) -> Tuple[float, float, float]:
    base = _rgb(colours[int(rng.integers(len(colours)))])
    # Paints are stored as they look; the shader works in linear light.
    out = np.clip(base + rng.normal(0.0, jitter, 3) * 0.6 + rng.normal(0.0, jitter), 0.02, 0.98) ** 2.2
    return tuple(float(v) for v in out)


PAINT = ["f2efe6", "e8e0cc", "d9c9a3", "c9d4c0", "b9c7d6", "a8b3ad", "d6b8a0", "8f9aa3", "e3d7b8", "c2a383", "f4f1ea",
         "9fb0a0", "b0766a", "6f7f8c", "dcd3c6"]
BRICKS = ["8c4a3a", "9c5b45", "7a4033", "a8694f", "b9896a", "6e4a3f", "c2a27e", "874f3f"]
STUCCOS = ["e6d8c0", "d8c4a4", "e9e2d4", "cfc0a8", "c9b08e", "d9cdbb", "b8a896", "e2c9a8", "c4b7a6"]
CONCRETES = ["9a9a96", "aaa69e", "86888a", "b5b1a8", "7d7f80", "a39e94"]
STONES = ["8f8a80", "a39b8c", "7c786f", "b3a995"]
WOODS = ["7a6a58", "8b7b68", "6b5d4f", "9a8c7a", "5f554a", "a59682", "76685b"]
METALS = ["8c9399", "9aa39f", "7b868c", "b0b3ad", "6f7b88", "a89f8e", "7d8f86", "b7c0c4", "8a7566"]
RUST = ["8a5a3c", "7b4b32", "96694a", "6f5a4c", "8d7a68"]
GLASSES = ["3f5f78", "2f4a5c", "4a6b6f", "5a6a7a", "3b4d57", "6b5a45", "2e3d48", "4f7a86", "3a5a4e"]
ROOFS = ["3b3b3d", "4a4541", "5a4a40", "2f3438", "6a5a50", "44484d", "58514a"]
TILES = ["a5573e", "b56a48", "8f4a36", "9c6a4e"]
DOORS = ["7a2a25", "22354f", "2f4f3a", "1e1e20", "6b4a2f", "8a6a2a", "3c5a70", "5a2f4a", "e8e4da"]
TRIMS = ["f3f1ea", "e9e4d8", "2b2c2e", "4a4038", "d8d2c4", "f7f5f0", "3a3f45"]
SIGNS = ["b3312b", "1f5f8f", "2f7a4f", "d18a1f", "5a3a7a", "c2452d", "1f6f6f", "2b2b2f", "a8322f", "e0b020", "c75a8a"]
BARNS = ["8a2f28", "7a2a25", "9a3a2f", "6f6156", "8b7b68", "a04538"]


def sample(models: Sequence[BuildingModel], kind: str, rng, wide: bool = False) -> Building:
    """A building of ``kind``: one of the scene's shapes, sized and finished at random.

    ``wide`` asks for a long front (a row of shops rather than one).
    """
    choices = [i for i, m in enumerate(models) if m.kind == kind]
    index = choices[int(rng.integers(len(choices)))]
    model = models[index]
    width = float(rng.uniform(*model.width))
    depth = float(rng.uniform(*model.depth))
    floors = int(rng.integers(model.floors[0], model.floors[1] + 1))
    floor_height, ground = 2.9, 2.9
    bay, window, window_kind = 2.6, (1.1, 1.4), 1
    age = float(rng.uniform(0.0, 0.35))
    roof_material = SHINGLE
    trim = _pick(rng, TRIMS, 0.02)
    accent = _pick(rng, DOORS)
    roof = _pick(rng, ROOFS, 0.02)
    if kind == "house":
        wall_material = int(rng.choice([SIDING, SIDING, SIDING, BRICK, STUCCO, PLANKS]))
        wall = _pick(rng, {BRICK: BRICKS, STUCCO: STUCCOS}.get(wall_material, PAINT))
        floor_height = ground = float(rng.uniform(2.7, 3.0))
        bay, window = float(rng.uniform(2.6, 3.6)), (float(rng.uniform(0.9, 1.5)), float(rng.uniform(1.2, 1.5)))
        window_kind = int(rng.choice([1, 1, 2, 4]))
        if rng.random() < 0.25:
            roof, roof_material = _pick(rng, TILES), TILE
        elif rng.random() < 0.2:
            roof_material = SEAMED
    elif kind == "apartment":
        wall_material = int(rng.choice([BRICK, BRICK, STUCCO, CONCRETE, STONE]))
        wall = _pick(rng, {BRICK: BRICKS, STUCCO: STUCCOS, CONCRETE: CONCRETES, STONE: STONES}[wall_material])
        floor_height, ground = float(rng.uniform(2.9, 3.2)), float(rng.uniform(3.0, 3.8))
        bay, window = float(rng.uniform(2.4, 3.4)), (float(rng.uniform(1.0, 1.8)), float(rng.uniform(1.3, 1.7)))
        window_kind = int(rng.choice([1, 2, 2, 3, 4]))
        roof, roof_material = _pick(rng, CONCRETES, 0.02), GRAVEL
        age = float(rng.uniform(0.05, 0.5))
    elif kind == "small":
        wall_material = int(rng.choice([BRICK, STUCCO, CONCRETE, STONE, GLASS]))
        wall = _pick(rng, {BRICK: BRICKS, STUCCO: STUCCOS, CONCRETE: CONCRETES, STONE: STONES, GLASS: CONCRETES}[wall_material])
        floor_height, ground = float(rng.uniform(3.2, 3.8)), float(rng.uniform(3.6, 4.4))
        bay, window = float(rng.uniform(2.6, 4.0)), (float(rng.uniform(1.4, 2.8)), float(rng.uniform(1.4, 2.0)))
        window_kind = int(rng.choice([0, 2, 3, 3]))
        roof, roof_material = _pick(rng, CONCRETES, 0.02), GRAVEL
        if wall_material == GLASS:
            accent = _pick(rng, GLASSES)
    elif kind == "store":
        if wide:
            width = float(rng.uniform(max(model.width[0], 16.0), model.width[1]))
        else:
            width = float(rng.uniform(model.width[0], min(model.width[1], 13.0)))
        wall_material = int(rng.choice([BRICK, BRICK, STUCCO, STUCCO, PLANKS, CONCRETE, SIDING]))
        wall = _pick(rng, {BRICK: BRICKS, STUCCO: STUCCOS, CONCRETE: CONCRETES, PLANKS: PAINT, SIDING: PAINT}[wall_material])
        floors = 1 if wide else floors
        floor_height, ground = float(rng.uniform(3.0, 3.4)), float(rng.uniform(3.6, 4.1))
        bay, window = float(rng.uniform(2.4, 3.2)), (float(rng.uniform(1.0, 1.5)), float(rng.uniform(1.5, 1.9)))
        window_kind = int(rng.choice([1, 2, 4]))
        roof, roof_material = _pick(rng, CONCRETES, 0.02), GRAVEL
        accent = _pick(rng, SIGNS)
    elif kind == "skyscraper":
        wall_material = int(rng.choice([GLASS, GLASS, GLASS, CONCRETE, STONE]))
        wall = _pick(rng, {GLASS: CONCRETES + ["2b2f33", "d9d6cf"], CONCRETE: CONCRETES, STONE: STONES + STUCCOS}[wall_material], 0.02)
        accent = _pick(rng, GLASSES)
        floor_height, ground = float(rng.uniform(3.4, 4.0)), float(rng.uniform(5.0, 7.0))
        bay, window = float(rng.uniform(1.4, 3.0)), (float(rng.uniform(1.0, 1.6)), float(rng.uniform(1.9, 2.6)))
        window_kind = int(rng.choice([0, 0, 3]))
        roof, roof_material = _pick(rng, CONCRETES, 0.02), GRAVEL
        depth = float(np.clip(width * rng.uniform(0.75, 1.3), *model.depth))
        age = float(rng.uniform(0.0, 0.15))
    elif kind == "shack":
        wall_material = int(rng.choice([PLANKS, PLANKS, METAL]))
        wall = _pick(rng, WOODS if wall_material == PLANKS else RUST + METALS, 0.05)
        roof, roof_material = _pick(rng, RUST + METALS, 0.05), SEAMED
        floor_height = ground = float(rng.uniform(2.1, 2.6))
        bay, window, window_kind = 2.2, (0.6, 0.6), 0
        trim, accent = _pick(rng, WOODS, 0.04), _pick(rng, WOODS, 0.04)
        age = float(rng.uniform(0.6, 1.0))
    elif kind == "farmhouse":
        wall_material = int(rng.choice([SIDING, SIDING, PLANKS]))
        wall = _pick(rng, ["f0ece0", "e6dfc8", "d8d2c0", "c9c2ae", "e8dcb0", "b8b3a6"], 0.03)
        floor_height = ground = float(rng.uniform(2.8, 3.1))
        bay, window, window_kind = float(rng.uniform(2.4, 3.0)), (0.9, float(rng.uniform(1.5, 1.8))), 2
        if rng.random() < 0.6:
            roof, roof_material = _pick(rng, RUST + METALS, 0.04), SEAMED
        age = float(rng.uniform(0.45, 0.95))
    elif kind == "barn":
        wall_material = PLANKS
        wall = _pick(rng, BARNS, 0.04)
        roof, roof_material = _pick(rng, METALS + RUST + ROOFS, 0.04), SEAMED
        floor_height = ground = float(rng.uniform(4.5, 6.0))
        trim = _pick(rng, ["f0ece0", "e6dfc8", "d8d2c0"], 0.03)
        accent = trim
        window_kind = 0
        age = float(rng.uniform(0.4, 0.95))
    else:                                # warehouse
        wall_material = int(rng.choice([METAL, METAL, CONCRETE, BRICK]))
        wall = _pick(rng, {METAL: METALS, CONCRETE: CONCRETES, BRICK: BRICKS}[wall_material])
        roof, roof_material = _pick(rng, METALS, 0.03), SEAMED
        floor_height = ground = float(rng.uniform(6.0, 9.0))
        accent = _pick(rng, METALS + SIGNS, 0.03)
        bay, window, window_kind = 3.0, (1.6, 1.3), 3
        age = float(rng.uniform(0.2, 0.7))
    height = ground + (floors - 1) * floor_height
    return Building(
        kind=kind, model=index, width=width, depth=depth, height=height, above=model.above, wall=wall, trim=trim,
        roof=roof, accent=accent, wall_material=wall_material, roof_material=roof_material, age=age,
        seed=float(rng.uniform(1.0, 97.0)), bay=bay, window=window, floor_height=floor_height, ground_height=ground,
        window_kind=window_kind, door=float(model.traits.get("door", 0.0)),
        porch=float(model.traits.get("porch", 0.0)),
        max_slope={"skyscraper": 4.0, "warehouse": 3.0}.get(kind, 2.5))
