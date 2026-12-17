"""Signs and signals placed along a road network.

Placement only: what each sign looks like comes from :mod:`src.sim.signs`.
Every sign is a post plus a textured quad; every signal is a head (with lamps
that are redrawn as the signal changes) on a post, mast arm or span wire.
Big freeways also get overhead signs on gantries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..signs import build as signs
from ..signs import signals
from .assemble import BuiltEdge, BuiltNetwork
from .conventions import Convention, US
from .junctions import approaches, mouth_half, signal_program
from .route import edge_speed_limits, travel_lanes

POST_COLOUR = [0.55, 0.56, 0.57, 1.0]
SIGN_CLEAR = 1.6        # m from the edge of the shoulder to a sign
EXIT_SIGN_AHEAD = 170.0   # m before a ramp that its first exit sign stands
WARNING_LEAD = 110.0    # m before a junction for its warning sign
# How far from upright a sign's post leans, as the usual angle in degrees: a
# town keeps its signs straight (though never perfectly); out in the country
# frost, soft verges and the odd bumper leave them every which way.
LEAN_DEG = {"town": 0.55, "highway": 1.0, "ramp": 1.0, "arterial": 1.5, "street": 1.5, "rural": 2.8}
LEAN_KNOCKED = (0.14, 4.0, 9.5)   # chance a country sign has been knocked, and how far over [deg]

GANTRY_STEEL = (0.50, 0.52, 0.54, 1.0)
GANTRY_DARK = (0.30, 0.31, 0.33, 1.0)
GANTRY_CLEAR = 5.5        # m from the road to the bottom of an overhead sign
GANTRY_POST_OUT = 1.9     # m from the edge of the shoulder to a gantry's post
# A sign hangs clear of its beam.  Two flat things a couple of centimetres apart cannot be told
# apart from a few hundred metres off, and flicker through each other: nothing lies flat within
# PANEL_BOX of the back of a sign's face.
PANEL_OUT = 0.26          # m from the face of the beam to the face of the sign
PANEL_BOX = 0.09          # m, how deep the box behind the face is
GANTRY_SPACING = (380.0, 640.0)   # m between gantries along a freeway
GANTRY_EXIT_AHEAD = 265.0  # m before an exit that its overhead sign hangs
GANTRY_MIN_LANES = 4


@dataclass
class Sign:
    """One sign: ``kind`` and ``seed`` choose the face, ``verts`` is its quad."""

    kind: str
    seed: int
    text: Optional[str]
    position: Tuple[float, float, float]
    verts: np.ndarray       # 6 vertices of x y z u v
    size: Tuple[float, float]
    # Hung over the road from a gantry: nothing stands under it, and it reads from further off.
    overhead: bool = False
    # The approach a stop sign is for, as the route's stops name it: ``("junction", id, edge, direction)``.
    ref: Optional[tuple] = None

    @property
    def texture_key(self) -> Tuple[str, int, Optional[str]]:
        return (self.kind, self.seed, self.text)


@dataclass
class SignalHead:
    """One signal head and the junction approach it controls."""

    junction: int
    group: str
    spec: signals.SignalHeadSpec
    lamps: List[dict]
    position: Tuple[float, float, float]
    # The approach it is for, as the route's stops name it: ``("junction", id, edge, direction)``.
    ref: Optional[tuple] = None


@dataclass
class Furniture:
    signs: List[Sign] = field(default_factory=list)
    posts: np.ndarray = field(default_factory=lambda: np.zeros((0, 7), dtype="f4"))
    heads: List[SignalHead] = field(default_factory=list)
    # Where each signal's pole stands: x, y, z of its foot.
    poles: List[Tuple[float, float, float]] = field(default_factory=list)
    signal_static: np.ndarray = field(default_factory=lambda: np.zeros((0, 10), dtype="f4"))
    programs: Dict[int, object] = field(default_factory=dict)
    # Lamps that are simply on: street lights and tunnel lights (``x y z r g b a``).
    glow: np.ndarray = field(default_factory=lambda: np.zeros((0, 7), dtype="f4"))
    _lamp_cache: Dict[Tuple[int, int, bool], np.ndarray] = field(default_factory=dict, repr=False)

    def lamp_vertices(self, time: float) -> np.ndarray:
        """Triangles (``x y z r g b a``) of every lamp as it shows at ``time``."""
        parts = []
        for h, head in enumerate(self.heads):
            state = self.programs[head.junction].state(head.group, time)
            lit = signals.lamps_lit(head.spec, state, time)
            for k, lamp in enumerate(head.lamps):
                on = lamp["name"] in lit
                key = (h, k, on)
                verts = self._lamp_cache.get(key)
                if verts is None:
                    colour = signals.LAMP_COLORS[lamp["name"]][0 if on else 1]
                    verts = signals.lamp_disc_vertices(lamp, colour).astype("f4")
                    self._lamp_cache[key] = verts
                parts.append(verts)
        if len(self.glow):
            parts.append(self.glow)
        return np.concatenate(parts) if parts else np.zeros((0, 7), dtype="f4")

    def lit_lamps(self, time: float) -> List[Tuple[Tuple[float, float, float], str]]:
        """Position and name of each lamp that is on (for glow or tests)."""
        out = []
        for head in self.heads:
            state = self.programs[head.junction].state(head.group, time)
            lit = signals.lamps_lit(head.spec, state, time)
            out += [(tuple(lamp["center"]), lamp["name"]) for lamp in head.lamps if lamp["name"] in lit]
        return out


def post_lean(xz, lean_deg: float) -> np.ndarray:
    """How one post leans, as a rotation about its foot.  Fixed by where it stands.

    Most lean by about ``lean_deg`` (sideways, forwards and twisted a little);
    where that is country-sized, a few have been knocked well over.
    """
    if lean_deg <= 0.0:
        return np.eye(3)
    rng = np.random.default_rng([int(round(float(xz[0]) * 20.0)) & 0x7FFFFFFF, int(round(float(xz[1]) * 20.0)) & 0x7FFFFFFF, 3391])
    roll, pitch = np.clip(rng.normal(0.0, lean_deg, 2), -2.5 * lean_deg, 2.5 * lean_deg)
    yaw = float(np.clip(rng.normal(0.0, 2.0 * lean_deg), -6.0 * lean_deg, 6.0 * lean_deg))
    chance, least, most = LEAN_KNOCKED
    if lean_deg >= 2.0 and rng.random() < chance:
        way, far = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(least, most))
        roll, pitch = roll + far * math.cos(way), pitch + far * math.sin(way)
    return _rotation((0.0, 1.0, 0.0), yaw) @ _rotation((1.0, 0.0, 0.0), pitch) @ _rotation((0.0, 0.0, 1.0), roll)


def _rotation(axis, degrees: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _beam(p, q, thick: float, colour, deep: Optional[float] = None, side=None, open_face: bool = False) -> np.ndarray:
    """A square bar from ``p`` to ``q``: lit triangles, ``thick`` up and ``deep`` (the same if left out) across.

    ``side`` is the way "across" points (level and square to the bar if left out); with ``open_face``
    the long face on the far side from it is left off, for something else to close.
    """
    from .streetscape import _quad

    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    along = q - p
    along /= max(np.linalg.norm(along), 1e-9)
    side = np.cross(along, [0.0, 1.0, 0.0]) if side is None else np.asarray(side, dtype=float)
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    rise = np.cross(side, along)
    hu, hs = 0.5 * thick * rise, 0.5 * (thick if deep is None else deep) * side
    ring = [-hu - hs, -hu + hs, hu + hs, hu - hs]
    parts = [_quad(p + ring[i], q + ring[i], q + ring[(i + 1) % 4], p + ring[(i + 1) % 4], colour)
             for i in range(3 if open_face else 4)]
    parts += [_quad(*(e + r for r in ring), colour) for e in (p, q)]
    return np.vstack(parts)


class _Gantry:
    """One overhead sign structure across (or reaching out over) a freeway."""

    def __init__(self, placer: "_Placer", b: BuiltEdge, s: float):
        self.placer, self.b, self.s = placer, b, float(s)
        edge = b.edge
        self.along = edge.direction_at(self.s, span=4.0)
        self.left = np.array([-self.along[1], self.along[0]])
        self.centre = edge.point_at(self.s)
        self.level = b.height_at(self.s)
        self.parts: List[np.ndarray] = []
        self.feet: List[Tuple[float, float, float]] = []

    def at(self, offset: float, height: float, ahead: float = 0.0) -> np.ndarray:
        xz = self.centre + self.left * offset + self.along * ahead
        return np.array([xz[0], self.level + height, xz[1]])

    def post(self, offset: float, top: float, radius: float) -> bool:
        """A post beside the road; False (and nothing built) if its foot would land on pavement."""
        from .streetscape import _lathe

        placer = self.placer
        xz = self.centre + self.left * offset
        if not (3.0 < xz[0] < placer.terrain.width - 3.0 and 3.0 < xz[1] < placer.terrain.height - 3.0):
            return False
        if any(placer.built.surface.on_deck(xz[0] + dx, xz[1] + dz)
               for dx, dz in ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))):
            return False
        ground = placer.ground(xz[0], xz[1], self.level + 1.0)
        base = np.array([xz[0], ground - 0.3, xz[1]])
        height = self.level + top - base[1]
        self.parts.append(_lathe(base, [(radius * 1.15, 0.0), (radius, 0.5), (radius * 0.9, height)], 8, GANTRY_STEEL))
        # A concrete footing, as every one of them has.
        self.parts.append(_lathe(base, [(radius * 2.4, 0.0), (radius * 2.4, 0.75), (0.0, 0.75)], 8, (0.62, 0.61, 0.58, 1.0)))
        self.feet.append((float(xz[0]), float(ground), float(xz[1])))
        return True

    def truss(self, o0: float, o1: float, low: float, high: float, depth: float = 1.1) -> None:
        """A box truss between two offsets: four chords, braced on every face."""
        count = max(2, int(round(abs(o1 - o0) / 2.2)))
        across = np.linspace(o0, o1, count + 1)
        for ahead in (-0.5 * depth, 0.5 * depth):
            for height in (low, high):
                self.parts.append(_beam(self.at(o0, height, ahead), self.at(o1, height, ahead), 0.16, GANTRY_STEEL))
            for k, o in enumerate(across):
                self.parts.append(_beam(self.at(o, low, ahead), self.at(o, high, ahead), 0.08, GANTRY_STEEL))
                if k < count:
                    a, c = (low, high) if k % 2 == 0 else (high, low)
                    self.parts.append(_beam(self.at(o, a, ahead), self.at(across[k + 1], c, ahead), 0.07, GANTRY_STEEL))
        for k, o in enumerate(across):
            for height in (low, high):
                self.parts.append(_beam(self.at(o, height, -0.5 * depth), self.at(o, height, 0.5 * depth), 0.07, GANTRY_STEEL))

    def tube(self, o0: float, o1: float, height: float, thick: float = 0.42) -> None:
        self.parts.append(_beam(self.at(o0, height), self.at(o1, height), thick, GANTRY_STEEL))

    def panel(self, direction: int, offset: float, kind: str, seed: int, text: str, beam_low: float, beam_high: float,
              depth: float) -> None:
        """A sign over the lane at ``offset``, facing traffic going ``direction``."""
        placer = self.placer
        name = placer.convention.sign_set
        width, height = signs.sign_size_m(kind, seed, name)
        travel = self.along * direction
        middle = GANTRY_CLEAR + 0.5 * height
        # In front of the face of the beam that traffic comes towards.
        out = -direction * (0.5 * depth + PANEL_OUT)
        centre = self.at(offset, middle, out)
        right = np.array([travel[1], 0.0, -travel[0]])
        up = np.array([0.0, 1.0, 0.0])
        hw, hh = 0.5 * width, 0.5 * height
        a, b_, c, d = (centre - right * hw - up * hh, centre + right * hw - up * hh,
                       centre - right * hw + up * hh, centre + right * hw + up * hh)
        verts = np.array(
            [*a, 0.0, 1.0, *b_, 1.0, 1.0, *c, 0.0, 0.0, *b_, 1.0, 1.0, *d, 1.0, 0.0, *c, 0.0, 0.0],
            dtype="f4",
        )
        placer.signs.append(Sign(kind, int(seed), text, tuple(centre), verts, (width, height), overhead=True))
        # Its back is a shallow box that the face closes, and uprights hold that to the beam: they
        # run from inside the beam to just inside the back of the box.
        onward = np.array([travel[0], 0.0, travel[1]])
        back = centre + onward * (0.5 * PANEL_BOX)
        self.parts.append(_beam(back - right * hw, back + right * hw, height, GANTRY_DARK, deep=PANEL_BOX,
                                side=onward, open_face=True))
        reach = PANEL_OUT - PANEL_BOX + 0.03
        held = -direction * (0.5 * depth + 0.5 * reach - 0.02)
        for side in (-0.7, 0.7):
            x = offset - direction * side * hw
            self.parts.append(_beam(self.at(x, min(GANTRY_CLEAR + 0.15, beam_low), held),
                                    self.at(x, max(GANTRY_CLEAR + height - 0.15, beam_high), held), 0.09, GANTRY_STEEL,
                                    deep=reach, side=onward))


def _gantry_panels(gantry: _Gantry, spec, convention: Convention, direction: int, rng, exit_side: Optional[float],
                   low: float, high: float, depth: float, reach: Optional[Tuple[float, float]] = None) -> None:
    """Hang the signs one direction of traffic reads.

    ``exit_side`` is the edge-frame side an exit leaves from just ahead (None
    for none); ``reach`` limits the signs to between two offsets (a cantilever's arm).
    """
    lanes = sorted(travel_lanes(spec, direction, convention))
    offsets = [direction * lane for lane in lanes]
    lo, hi = min(offsets) - 0.5 * spec.lane_width, max(offsets) + 0.5 * spec.lane_width
    if reach is not None:
        lo, hi = max(lo, min(reach)), min(hi, max(reach))
    seed = int(rng.integers(0, 1 << 30))
    name = convention.sign_set
    wanted = []
    if exit_side is not None:
        # Over the lane beside the exit.
        wanted.append(("overhead_exit", signs.overhead_text("overhead_exit", seed, exit_only=rng.random() < 0.5), exit_side))
    if reach is None or exit_side is None:
        roll = rng.random()
        kind = "overhead_distance" if roll < 0.3 and exit_side is None else "overhead_guide"
        through = len(lanes) - (1 if exit_side is not None else 0)
        wanted.append((kind, signs.overhead_text(kind, seed + 1, lanes=min(max(through, 1), 3)), None if exit_side is None else -exit_side))
    widths = [signs.sign_size_m(kind, seed + k, name)[0] for k, (kind, _, _) in enumerate(wanted)]
    room = hi - lo
    while len(wanted) > 1 and sum(widths) + 0.5 > room:
        wanted.pop()
        widths.pop()
    if not wanted or widths[0] > room + 1.5:
        return
    if len(wanted) == 1:
        kind, text, side = wanted[0]
        at = 0.5 * (lo + hi)
        if side is not None:
            at = (hi - 0.5 * widths[0]) if side > 0 else (lo + 0.5 * widths[0])
        gantry.panel(direction, at, kind, seed, text, low, high, depth)
        return
    gap = (room - sum(widths)) / 3.0
    order = sorted(range(2), key=lambda k: -(wanted[k][2] or 0.0))     # whichever belongs on the right (lower offset) last
    at = hi - gap
    for k in order:
        kind, text, _ = wanted[k]
        gantry.panel(direction, at - 0.5 * widths[k], kind, seed + k, text, low, high, depth)
        at -= widths[k] + gap


def _place_gantries(placer: "_Placer", furniture: "Furniture", static: List[np.ndarray]) -> None:
    """Overhead signs on the big freeways: before each exit, and every so often between.

    Three kinds of structure: a box truss right across the road, a single
    tube right across it, and a cantilever reaching out over one side.
    """
    from .roadworks import network_seed

    net, built, convention = placer.net, placer.built, placer.convention
    if net.template == "town" or net.template.startswith("track"):
        return
    for key in sorted(built.edges):
        b = built.edges[key]
        edge, spec = b.edge, b.edge.spec
        if spec.road_class != "highway" or spec.lanes < GANTRY_MIN_LANES or edge.length < 300.0:
            continue
        rng = np.random.default_rng([network_seed(net) & 0x7FFFFFFF, int(edge.id), 8821])
        # Where none may stand: at junctions, on bridges, in tunnels, under a bridge.
        keep_out = [(j.major_s - 95.0, j.major_s + 95.0) for j in net.junctions_on(edge.id)]
        keep_out += [(sp.start_s - 30.0, sp.end_s + 30.0) for sp in edge.spans]
        for other in built.edges.values():
            for sp in other.edge.spans:
                if sp.over == edge.id:
                    at = edge.locate(other.edge.point_at(0.5 * (sp.start_s + sp.end_s)))[0]
                    keep_out.append((at - 70.0, at + 70.0))
        wanted: List[Tuple[float, Optional[int], Optional[float]]] = []    # station, direction of an exit ahead, its side
        for junction in net.junctions_on(edge.id):
            if junction.kind != "ramp":
                continue
            for leg in junction.legs:
                if leg.end == "start":
                    d = int(leg.side * convention.side_sign)
                    wanted.append((junction.major_s - d * GANTRY_EXIT_AHEAD, d, float(leg.side)))
        at = float(rng.uniform(120.0, 320.0))
        while at < edge.length - 100.0:
            wanted.append((at, None, None))
            at += float(rng.uniform(*GANTRY_SPACING))
        placed: List[float] = []
        for s, exit_dir, exit_side in wanted:
            for shift in (0.0, -25.0, 25.0, -50.0, 50.0):
                spot = s + shift
                if not 60.0 < spot < edge.length - 60.0:
                    continue
                if any(lo < spot < hi for lo, hi in keep_out) or any(abs(spot - p) < 150.0 for p in placed):
                    continue
                if _gantry(placer, furniture, static, b, spot, rng, exit_dir, exit_side):
                    placed.append(spot)
                    break


def _gantry(placer, furniture, static, b: BuiltEdge, s: float, rng, exit_dir: Optional[int], exit_side: Optional[float]) -> bool:
    spec, convention = b.edge.spec, placer.convention
    gantry = _Gantry(placer, b, s)
    out = spec.half_width + GANTRY_POST_OUT
    style = str(rng.choice(["truss", "tube", "cantilever"], p=[0.45, 0.25, 0.30]))
    signs_before = len(placer.signs)
    if style == "cantilever":
        # One post, on the side of the exit if there is one, and an arm over that side's lanes.
        direction = exit_dir if exit_dir is not None else (1 if rng.random() < 0.6 else -1)
        if direction < 0 and spec.one_way:
            direction = 1
        side = direction * convention.side_sign
        lanes = [direction * lane for lane in travel_lanes(spec, direction, convention)]
        tip = (min(lanes, key=abs) if len(lanes) > 2 else 0.0) - side * 0.3
        low, high, depth = GANTRY_CLEAR + 0.9, GANTRY_CLEAR + 2.1, 0.9
        if not gantry.post(side * out, high + 0.35, 0.30):
            return False
        gantry.truss(side * out, tip, low, high, depth)
        _gantry_panels(gantry, spec, convention, direction, rng, exit_side if exit_dir == direction else None,
                       low, high, depth, reach=(side * (spec.half_width - 0.2), tip))
    else:
        if style == "truss":
            low, high, depth = GANTRY_CLEAR + 0.8, GANTRY_CLEAR + 2.2, 1.1
        else:
            low = high = GANTRY_CLEAR + 1.5
            depth = 0.42
        top = high + (0.35 if style == "truss" else 0.0)
        if not (gantry.post(out, top, 0.24) and gantry.post(-out, top, 0.24)):
            return False
        if style == "truss":
            gantry.truss(-out, out, low, high, depth)
        else:
            gantry.tube(-out, out, low)
        for direction in (1, -1):
            if direction < 0 and spec.one_way:
                continue
            _gantry_panels(gantry, spec, convention, direction, rng, exit_side if exit_dir == direction else None,
                           low, high, depth)
    if len(placer.signs) == signs_before:
        return False
    static.append(np.vstack(gantry.parts))
    furniture.poles.extend(gantry.feet)
    return True


class _Placer:
    def __init__(self, terrain, built: BuiltNetwork, convention: Convention):
        self.terrain = terrain
        self.built = built
        self.net = built.network
        self.convention = convention
        self.signs: List[Sign] = []
        self.posts: List[np.ndarray] = []

    def ground(self, x: float, z: float, y: Optional[float] = None) -> float:
        x = min(max(x, 0.0), self.terrain.width - 1e-3)
        z = min(max(z, 0.0), self.terrain.height - 1e-3)
        return float(self.terrain.get_height(x, z, y=y))

    def kerb(self, b: BuiltEdge, direction: int, extra: float = SIGN_CLEAR) -> float:
        """Edge-frame offset of a point beside the road on the driver's own side."""
        return direction * self.convention.side_sign * (b.edge.spec.half_width + extra)

    def sign(self, b: BuiltEdge, s: float, direction: int, kind: str, seed: int,
             text: Optional[str] = None, offset: Optional[float] = None, stack: float = 0.0,
             ref: Optional[tuple] = None) -> None:
        """A sign beside ``b`` at station ``s`` facing traffic going ``direction``."""
        edge = b.edge
        s = float(np.clip(s, 0.0, edge.length))
        if offset is None:
            offset = self.kerb(b, direction)
        # Never on pavement (another road's, say): try a little further along.
        for shift in (0.0, -8.0, 8.0, -16.0, 16.0):
            at = float(np.clip(s + shift, 0.0, edge.length))
            xz = edge.offset_point(at, offset)
            if not any(
                self.built.surface.on_deck(xz[0] + dx, xz[1] + dz)
                for dx, dz in ((0.0, 0.0), (0.8, 0.0), (-0.8, 0.0), (0.0, 0.8), (0.0, -0.8))
            ):
                s = at
                break
        else:
            return
        if not (2.0 < xz[0] < self.terrain.width - 2.0 and 2.0 < xz[1] < self.terrain.height - 2.0):
            return
        travel = edge.direction_at(s) * direction
        place = "town" if self.net.template == "town" else edge.spec.road_class
        self.sign_at(xz, travel, kind, seed, text, level=b.height_at(s), stack=stack, lean=LEAN_DEG.get(place, 1.5),
                     ref=ref)

    def sign_at(self, xz, travel, kind: str, seed: int, text: Optional[str] = None,
                level: Optional[float] = None, stack: float = 0.0, lean: float = 0.0,
                ref: Optional[tuple] = None) -> None:
        """A sign on a post at ``xz``, facing traffic going ``travel``.

        ``lean`` is how far from upright posts here usually stand, in degrees.
        Signs stacked on one post lean together.
        """
        name = self.convention.sign_set
        width, height = signs.sign_size_m(kind, seed, name)
        ground = self.ground(xz[0], xz[1], None if level is None else level + 1.0)
        centre_y = ground + signs.sign_mount_height_m(kind, seed, name) + stack
        centre = np.array([xz[0], centre_y, xz[1]])
        # The face looks back along the road; ``right`` is the driver's right.
        right = np.array([travel[1], 0.0, -travel[0]])
        up = np.array([0.0, 1.0, 0.0])
        hw, hh = 0.5 * width, 0.5 * height
        foot = np.array([xz[0], ground, xz[1]])
        turn = post_lean(xz, lean)
        tilt = lambda p: foot + turn @ (p - foot)
        a, b_, c, d = (tilt(p) for p in (centre - right * hw - up * hh, centre + right * hw - up * hh,
                                         centre - right * hw + up * hh, centre + right * hw + up * hh))
        centre = tilt(centre)
        verts = np.array(
            [*a, 0.0, 1.0, *b_, 1.0, 1.0, *c, 0.0, 0.0, *b_, 1.0, 1.0, *d, 1.0, 0.0, *c, 0.0, 0.0],
            dtype="f4",
        )
        self.signs.append(Sign(kind, int(seed), text, tuple(centre), verts, (width, height), ref=ref))
        if stack == 0.0:
            # The post stands just behind the face.
            back = np.array([travel[0], 0.0, travel[1]]) * 0.03
            base = np.array([xz[0], ground, xz[1]]) + back
            top = base + up * (centre_y + hh - ground)
            pw = right * 0.04
            quad = np.array([tilt(p) for p in (base - pw, base + pw, top - pw, top - pw, base + pw, top + pw)])
            self.posts.append(np.hstack([quad, np.tile(POST_COLOUR, (6, 1))]))


def _signal_heads(placer: _Placer, furniture: Furniture, junction, static: List[np.ndarray]) -> None:
    net, built, convention = placer.net, placer.built, placer.convention
    program = signal_program(junction)
    furniture.programs[junction.id] = program
    spec = signals.random_signal_spec(junction.seed, allow_arrows=False)
    major = net.edges[junction.major]
    reach = mouth_half(net, junction) + junction.corner_radius
    for approach in approaches(net, junction):
        b = built.edges[approach.edge]
        edge = b.edge
        d = approach.direction
        lanes = travel_lanes(edge.spec, d, convention)
        lane_mid = d * 0.5 * (min(lanes) + max(lanes))
        kerb = placer.kerb(b, d, 1.2)
        if approach.is_major:
            far_s = junction.major_s + d * (reach + 1.5)
            near_s = approach.line_s
            if not 0.0 < far_s < edge.length:
                continue
            at = far_s if convention.signal_far_side else near_s
            head_xz = edge.offset_point(at, lane_mid)
            pole_xz = edge.offset_point(at, kerb)
            far_xz = np.asarray(edge.offset_point(at, -kerb))
            travel = edge.direction_at(at) * d
            level = b.height_at(at)
        else:
            tip = edge.length if d > 0 else 0.0
            travel = edge.direction_at(tip) * d
            left = np.array([-travel[1], travel[0]])
            across = 2.0 * major.spec.half_road + junction.corner_radius + 1.5
            if convention.signal_far_side:
                origin = edge.point_at(tip) + travel * across
            else:
                origin = edge.point_at(approach.line_s)
            head_xz = origin + left * (lane_mid * d)
            pole_xz = origin + left * (kerb * d)
            far_xz = origin + left * (-kerb * d)
            level = b.height_at(tip)
        ground = placer.ground(pole_xz[0], pole_xz[1], level + 1.0)
        if spec.mount == "post":
            head_xz = pole_xz + (head_xz - pole_xz) / max(np.linalg.norm(head_xz - pole_xz), 1e-6) * 0.35
        origin3 = (float(head_xz[0]), ground + spec.mount_height_m, float(head_xz[1]))
        facing = (-float(travel[0]), -float(travel[1]))
        head = signals.build_signal_head(spec, origin3, facing, sign_set=convention.sign_set)
        static.append(np.asarray(head["static"], dtype="f4"))
        base = (float(pole_xz[0]), ground, float(pole_xz[1]))
        furniture.poles.append(base)
        span_to = None
        if spec.mount == "span_wire":
            # The wire's second pole stands across the road on the other kerb,
            # never out in the lanes.
            other = far_xz
            span_to = (float(other[0]), placer.ground(other[0], other[1], level + 1.0), float(other[1]))
            furniture.poles.append(span_to)
        static.append(np.asarray(signals.build_signal_mount(spec, base, [origin3], span_to=span_to), dtype="f4"))
        furniture.heads.append(SignalHead(junction.id, approach.group, spec, head["lamps"], origin3,
                                          ref=("junction", junction.id, approach.edge, approach.direction)))


def place_furniture(terrain, built: BuiltNetwork, convention: Convention = US) -> Furniture:
    """Stand signs and signals along every road of the network."""
    placer = _Placer(terrain, built, convention)
    net = built.network
    furniture = Furniture()
    static: List[np.ndarray] = []

    for junction in net.junctions.values():
        seed = junction.seed
        if junction.kind == "ramp":
            leg = junction.legs[0]
            ramp = built.edges[leg.edge]
            highway = built.edges[junction.major]
            if leg.end == "start":
                # Exit sign in the gore, where the ramp has parted from the road.
                s = min(junction.taper + 12.0, ramp.edge.length - 5.0)
                placer.sign(ramp, s, 1, "exit", seed, offset=-leg.side * 0 + placer.kerb(ramp, 1) * -1.0)
                placer.sign(ramp, min(s + 35.0, ramp.edge.length - 5.0), 1, "speed_limit", seed + 1,
                            text=str(int(ramp.edge.spec.speed_mph)))
                # ...and on the highway itself: one well ahead, one where the
                # exit lane begins, both on the side the ramp leaves from.
                d = int(leg.side * convention.side_sign)
                for k, ahead in enumerate((EXIT_SIGN_AHEAD, 45.0)):
                    at = junction.major_s - d * ahead
                    if 5.0 < at < highway.edge.length - 5.0:
                        placer.sign(highway, at, d, "exit", seed + 2 + k)
            else:
                s = max(ramp.edge.length - junction.taper - 25.0, 5.0)
                placer.sign(ramp, s, 1, "warn_merge", seed)
            continue
        if junction.control == "signal":
            _signal_heads(placer, furniture, junction, static)
        four_way = len({leg.side for leg in junction.legs}) > 1
        for k, approach in enumerate(approaches(net, junction)):
            b = built.edges[approach.edge]
            d = approach.direction
            if approach.control == "stop_sign":
                kind = "stop_all_way" if junction.control == "all_way" else "stop"
                placer.sign(b, approach.line_s - d * 0.5, d, kind, seed + 11 * k,
                            ref=("junction", junction.id, approach.edge, approach.direction))
            ahead = approach.line_s - d * WARNING_LEAD
            long_enough = 0.0 < ahead < b.edge.length and b.edge.spec.road_class != "street"
            if long_enough and approach.control == "stop_sign":
                placer.sign(b, ahead, d, "warn_stop_ahead", seed + 11 * k + 1)
            elif long_enough and approach.control == "signal":
                placer.sign(b, ahead, d, "warn_signal_ahead", seed + 11 * k + 1)
            elif long_enough and approach.is_major:
                placer.sign(b, ahead, d, "warn_cross" if four_way else "warn_tee", seed + 11 * k + 1)
            if not approach.is_major and net.edges[approach.edge].spec.one_way:
                # The end of an off-ramp: no entry for traffic on the cross road.
                placer.sign(b, approach.line_s + d * 2.0, -d, "do_not_enter", seed + 11 * k + 2)
        if net.template == "town":
            major = built.edges[junction.major]
            corner = mouth_half(net, junction) + junction.corner_radius + 0.8
            placer.sign(major, junction.major_s - corner, 1, "street_name", seed + 5)

    # Speed limits: at the start of each road and wherever the limit changes.
    for b in built.edges.values():
        edge = b.edge
        if edge.spec.road_class == "ramp" or edge.length < 140.0:
            continue
        starts, mph = edge_speed_limits(built, b, terrain)
        for d in (1, -1):
            if d < 0 and edge.spec.one_way:
                continue
            order = range(len(starts)) if d > 0 else range(len(starts) - 1, -1, -1)
            previous = None
            for i in order:
                if previous is not None and mph[i] == previous:
                    continue
                previous = mph[i]
                end = float(starts[i + 1]) if i + 1 < len(starts) else edge.length
                at = float(starts[i]) + 22.0 if d > 0 else end - 22.0
                placer.sign(b, at, d, "speed_limit", edge.id * 131 + i, text=str(int(mph[i])))

    _place_gantries(placer, furniture, static)
    furniture.signs = placer.signs
    if placer.posts:
        furniture.posts = np.vstack(placer.posts).astype("f4")
    if static:
        furniture.signal_static = np.vstack(static).astype("f4")
    return furniture


__all__ = ["Furniture", "Sign", "SignalHead", "place_furniture"]
