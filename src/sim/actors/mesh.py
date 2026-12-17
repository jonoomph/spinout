"""Meshes for traffic: flat-shaded triangles that know their part and their bone.

Every vertex carries, beside what the renderer draws (x y z, normal, r g b a),
the *part* it belongs to (paint, glass, skin, ...) and the *bone* that moves it
(a wheel, a shin, a crank).  Parts let one mesh be repainted for many
instances; bones let it be posed by a handful of matrices:

    model = build_person(random_person_spec(7))
    model.triangles                    # (n, 10) at rest, in the actor's frame
    model.posed(pose_person(model, "walk", 0.25))

The actor's frame is x right, y up, z forward, with the origin on the ground
under its middle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..fast import cross


class Part(IntEnum):
    PAINT = 0
    GLASS = 1
    TRIM = 2
    HEADLIGHT = 3
    TAILLIGHT = 4
    INDICATOR = 5
    PLATE = 6
    TYRE = 7
    RIM = 8
    CARGO = 9
    DECAL = 10
    CHROME = 11
    SKIN = 12
    HAIR = 13
    TOP = 14
    BOTTOM = 15
    SHOES = 16
    ACCESSORY = 17
    FRAME = 18


@dataclass(frozen=True)
class Wheel:
    """A wheel of a model: the bone that turns it, its hub and whether it steers."""

    bone: int
    hub: Tuple[float, float, float]
    radius: float
    steers: bool = False


@dataclass(frozen=True)
class Lamp:
    """A light on a model: ``kind`` is ``"head"``, ``"tail"`` or ``"marker"``."""

    kind: str
    position: Tuple[float, float, float]
    size: Tuple[float, float]


@dataclass
class ActorModel:
    """A mesh at rest with its parts, bones and the points other things attach to."""

    kind: str
    triangles: np.ndarray                 # (n, 10) x y z, normal, r g b a
    parts: np.ndarray                     # (n,) Part of each vertex
    bones: np.ndarray                     # (n,) bone of each vertex
    bone_names: Tuple[str, ...] = ("body",)
    wheels: Tuple[Wheel, ...] = ()
    lamps: Tuple[Lamp, ...] = ()
    anchors: Dict[str, np.ndarray] = field(default_factory=dict)
    trailer: Optional["ActorModel"] = None
    rig: Dict[str, object] = field(default_factory=dict)
    spec: object = None

    @property
    def size(self) -> Tuple[float, float, float]:
        """Width, height and length of the mesh at rest [m]."""
        points = self.triangles[:, :3]
        return tuple(float(v) for v in points.max(axis=0) - points.min(axis=0))

    @property
    def triangle_count(self) -> int:
        return len(self.triangles) // 3

    def posed(self, matrices: Optional[np.ndarray] = None) -> np.ndarray:
        """The triangles with each bone moved by its ``(4, 4)`` matrix."""
        if matrices is None:
            return self.triangles.copy()
        m = np.asarray(matrices, dtype=float)[self.bones]
        out = self.triangles.copy()
        out[:, :3] = np.einsum("nij,nj->ni", m[:, :3, :3], self.triangles[:, :3]) + m[:, :3, 3]
        out[:, 3:6] = np.einsum("nij,nj->ni", m[:, :3, :3], self.triangles[:, 3:6])
        return out

    def recoloured(self, part: Part, colour: Sequence[float]) -> np.ndarray:
        """The triangles with every vertex of ``part`` in another colour."""
        out = self.triangles.copy()
        out[self.parts == int(part), 6:9] = np.asarray(colour[:3], dtype="f4")
        return out


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def about(rotation: np.ndarray, moved_to: Sequence[float], rest: Optional[Sequence[float]] = None) -> np.ndarray:
    """The matrix that turns a bone about its joint: the joint goes from ``rest`` to ``moved_to``."""
    rest = moved_to if rest is None else rest
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = np.asarray(moved_to, dtype=float) - rotation @ np.asarray(rest, dtype=float)
    return out


def placed(triangles: np.ndarray, position=(0.0, 0.0, 0.0), yaw: float = 0.0) -> np.ndarray:
    """Triangles turned by ``yaw`` about the vertical and moved to ``position``."""
    r = rot_y(yaw)
    out = triangles.copy()
    out[:, :3] = triangles[:, :3] @ r.T + np.asarray(position, dtype=float)
    out[:, 3:6] = triangles[:, 3:6] @ r.T
    return out


class MeshBuilder:
    """Collects triangles; ``use`` sets the part, colour and bone of what follows."""

    def __init__(self) -> None:
        self._rows: List[np.ndarray] = []
        self._parts: List[int] = []
        self._bones: List[int] = []
        self.part = Part.PAINT
        self.colour = (0.5, 0.5, 0.5, 1.0)
        self.bone = 0

    def use(self, part: Part, colour: Sequence[float], bone: Optional[int] = None) -> "MeshBuilder":
        self.part = part
        self.colour = (float(colour[0]), float(colour[1]), float(colour[2]), 1.0)
        if bone is not None:
            self.bone = bone
        return self

    # -- primitives ----------------------------------------------------------

    def tri(self, a, b, c, out=None) -> None:
        """A triangle; with ``out`` given, wound so that its normal agrees with it."""
        a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
        normal = cross(c - a, b - a)
        size = np.linalg.norm(normal)
        if size < 1e-12:
            return
        normal /= size
        if out is not None and float(np.dot(normal, out)) < 0.0:
            b, c, normal = c, b, -normal
        for p in (a, b, c):
            self._rows.append(np.concatenate([p, normal, self.colour]))
            self._parts.append(int(self.part))
            self._bones.append(self.bone)

    def quad(self, a, b, c, d, out=None) -> None:
        self.tri(a, b, c, out)
        self.tri(a, c, d, out)

    def _facing(self, points, centre) -> np.ndarray:
        return np.mean(np.asarray(points, dtype=float), axis=0) - centre

    def box(self, centre, size) -> None:
        """A box with its sides along the axes."""
        cx, cy, cz = centre
        hx, hy, hz = (0.5 * s for s in size)
        p = [np.array([cx + sx * hx, cy + sy * hy, cz + sz * hz])
             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        mid = np.array([cx, cy, cz], dtype=float)
        for face in ((4, 6, 7, 5), (0, 1, 3, 2), (2, 3, 7, 6), (0, 4, 5, 1), (1, 5, 7, 3), (0, 2, 6, 4)):
            corners = [p[i] for i in face]
            self.quad(*corners, out=self._facing(corners, mid))

    def span(self, x0, x1, y0, y1, z0, z1) -> None:
        """A box by its extents."""
        self.box((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))

    def loft(self, rings: Sequence[Sequence], caps: bool = True) -> None:
        """Join rings of the same number of points into a skin, closed at both ends."""
        rings = [[np.asarray(p, dtype=float) for p in ring] for ring in rings]
        count = len(rings[0])
        for lower, upper in zip(rings[:-1], rings[1:]):
            mid = 0.5 * (np.mean(lower, axis=0) + np.mean(upper, axis=0))
            for i in range(count):
                j = (i + 1) % count
                corners = (lower[i], lower[j], upper[j], upper[i])
                out = self._facing(corners, mid)
                self.tri(lower[i], lower[j], upper[j], out)
                self.tri(lower[i], upper[j], upper[i], out)
        if caps:
            for ring, other in ((rings[0], rings[1]), (rings[-1], rings[-2])):
                centre = np.mean(ring, axis=0)
                out = centre - np.mean(other, axis=0)
                for i in range(count):
                    self.tri(centre, ring[i], ring[(i + 1) % count], out)

    def frustum(self, p0, p1, r0: float, r1: float, sides: int = 6, squash: float = 1.0, side=None) -> None:
        """A tapered limb or tube from ``p0`` to ``p1``.

        ``squash`` flattens it front to back; ``side`` names the direction its
        width runs in (the x axis unless the tube itself runs along x).
        """
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        axis = p1 - p0
        length = np.linalg.norm(axis)
        if length < 1e-9:
            return
        axis /= length
        u = np.array([1.0, 0.0, 0.0]) if side is None else np.asarray(side, dtype=float)
        if abs(float(np.dot(u, axis))) > 0.95:
            u = np.array([0.0, 0.0, 1.0])
        u = u - np.dot(u, axis) * axis
        u /= np.linalg.norm(u)
        v = cross(axis, u)
        angles = [2.0 * math.pi * (i + 0.5) / sides for i in range(sides)]
        rings = [[p + r * (math.cos(a) * u + squash * math.sin(a) * v) for a in angles]
                 for p, r in ((p0, r0), (p1, r1))]
        self.loft(rings)

    def prism(self, profile: Sequence[Tuple[float, float]], x0: float, x1: float) -> None:
        """A side view ``[(z, y), ...]`` (convex) pushed across the body from ``x0`` to ``x1``."""
        rings = [[np.array([x, y, z]) for z, y in profile] for x in (x0, x1)]
        self.loft(rings)

    def wedge(self, profile: Sequence[Tuple[float, float]], half0: Sequence[float]) -> None:
        """A side view ``[(z, y), ...]`` with its own half width at each point."""
        right = [np.array([w, y, z]) for (z, y), w in zip(profile, half0)]
        left = [np.array([-w, y, z]) for (z, y), w in zip(profile, half0)]
        self.loft([left, right])

    def ellipsoid(self, centre, radii, slices: int = 8, stacks: int = 5, lowest: float = -1.0) -> None:
        """A coarse ball; ``lowest`` above -1 cuts it off flat from below (a cap of hair)."""
        centre = np.asarray(centre, dtype=float)
        rx, ry, rz = radii
        lat0 = math.asin(max(-1.0, min(1.0, lowest)))
        rings = []
        for k in range(stacks + 1):
            lat = lat0 + (0.5 * math.pi - lat0) * k / stacks
            ring_r, y = math.cos(lat), math.sin(lat)
            if k == stacks:
                ring_r = 1e-4
            rings.append([centre + np.array([rx * ring_r * math.sin(2.0 * math.pi * i / slices), ry * y,
                                             rz * ring_r * math.cos(2.0 * math.pi * i / slices)])
                          for i in range(slices)])
        self.loft(rings)

    def card(self, corners: Sequence, out) -> None:
        """A flat panel of four corners facing ``out``."""
        self.quad(*corners, out=np.asarray(out, dtype=float))

    def add(self, triangles: np.ndarray, part, bone: Optional[int] = None, offset=(0.0, 0.0, 0.0)) -> None:
        """Add ready-made ``(n, 10)`` triangles: ``part`` is one part or one per vertex."""
        rows = np.asarray(triangles, dtype=float).copy()
        rows[:, :3] += np.asarray(offset, dtype=float)
        bone = self.bone if bone is None else bone
        parts = np.broadcast_to(np.asarray(part, dtype=int), (len(rows),))
        self._rows.extend(rows)
        self._parts.extend(int(v) for v in parts)
        self._bones.extend([bone] * len(rows))

    # -- result --------------------------------------------------------------

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._rows:
            return np.zeros((0, 10), dtype="f4"), np.zeros(0, dtype="u1"), np.zeros(0, dtype="u1")
        return (np.asarray(self._rows, dtype="f4"), np.asarray(self._parts, dtype="u1"),
                np.asarray(self._bones, dtype="u1"))


def merge(kind: str, models: Sequence[ActorModel], **extra) -> ActorModel:
    """Several models as one, each keeping its own bones after the ones before it."""
    triangles, parts, bones, names, wheels, lamps = [], [], [], [], [], []
    anchors: Dict[str, np.ndarray] = {}
    for model in models:
        shift = len(names)
        triangles.append(model.triangles)
        parts.append(model.parts)
        bones.append(model.bones + shift)
        names += list(model.bone_names)
        wheels += [Wheel(w.bone + shift, w.hub, w.radius, w.steers) for w in model.wheels]
        lamps += list(model.lamps)
        anchors.update(model.anchors)
    return ActorModel(
        kind=kind, triangles=np.concatenate(triangles), parts=np.concatenate(parts),
        bones=np.concatenate(bones).astype("u1"), bone_names=tuple(names), wheels=tuple(wheels),
        lamps=tuple(lamps), anchors=anchors, **extra,
    )


def lamps_of(triangles: np.ndarray, parts: np.ndarray) -> Tuple[Lamp, ...]:
    """Where the lights of a mesh are: a left and a right lamp of each kind, or
    one lamp when they all sit on the centre line (a motorcycle)."""
    found: List[Lamp] = []
    for part, kind in ((Part.HEADLIGHT, "head"), (Part.TAILLIGHT, "tail"), (Part.INDICATOR, "marker")):
        points = triangles[parts == int(part), :3]
        if not len(points):
            continue
        if np.abs(points[:, 0]).max() < 0.3:
            groups = [points]
        else:
            groups = [points[points[:, 0] < 0.0], points[points[:, 0] > 0.0]]
        for pick in groups:
            if len(pick):
                lo, hi = pick.min(axis=0), pick.max(axis=0)
                found.append(Lamp(kind, tuple(float(v) for v in 0.5 * (lo + hi)),
                                  (float(hi[0] - lo[0]), float(hi[1] - lo[1]))))
    return tuple(found)


def wheel_pose(model: ActorModel, spin: float = 0.0, steer: float = 0.0, count: Optional[int] = None) -> np.ndarray:
    """Bone matrices with every wheel turned by ``spin`` and the steered ones by ``steer`` [rad]."""
    matrices = np.tile(np.eye(4), (count or len(model.bone_names), 1, 1))
    for wheel in model.wheels:
        rotation = rot_x(spin)
        if wheel.steers and steer:
            rotation = rot_y(steer) @ rotation
        matrices[wheel.bone] = about(rotation, wheel.hub)
    return matrices


__all__ = [
    "ActorModel", "Lamp", "MeshBuilder", "Part", "Wheel", "about", "lamps_of", "merge", "placed",
    "rot_x", "rot_y", "rot_z", "wheel_pose",
]
