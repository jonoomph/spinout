"""Signs and signals placed along a road network.

Placement only: what each sign looks like comes from :mod:`src.sim.signs`.
Every sign is a post plus a textured quad; every signal is a head (with lamps
that are redrawn as the signal changes) on a post, mast arm or span wire.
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


@dataclass
class Sign:
    """One sign: ``kind`` and ``seed`` choose the face, ``verts`` is its quad."""

    kind: str
    seed: int
    text: Optional[str]
    position: Tuple[float, float, float]
    verts: np.ndarray       # 6 vertices of x y z u v
    size: Tuple[float, float]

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
             text: Optional[str] = None, offset: Optional[float] = None, stack: float = 0.0) -> None:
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
        self.sign_at(xz, travel, kind, seed, text, level=b.height_at(s), stack=stack)

    def sign_at(self, xz, travel, kind: str, seed: int, text: Optional[str] = None,
                level: Optional[float] = None, stack: float = 0.0) -> None:
        name = self.convention.sign_set
        width, height = signs.sign_size_m(kind, seed, name)
        ground = self.ground(xz[0], xz[1], None if level is None else level + 1.0)
        centre_y = ground + signs.sign_mount_height_m(kind, seed, name) + stack
        centre = np.array([xz[0], centre_y, xz[1]])
        # The face looks back along the road; ``right`` is the driver's right.
        right = np.array([travel[1], 0.0, -travel[0]])
        up = np.array([0.0, 1.0, 0.0])
        hw, hh = 0.5 * width, 0.5 * height
        a, b_, c, d = (centre - right * hw - up * hh, centre + right * hw - up * hh,
                       centre - right * hw + up * hh, centre + right * hw + up * hh)
        verts = np.array(
            [*a, 0.0, 1.0, *b_, 1.0, 1.0, *c, 0.0, 0.0, *b_, 1.0, 1.0, *d, 1.0, 0.0, *c, 0.0, 0.0],
            dtype="f4",
        )
        self.signs.append(Sign(kind, int(seed), text, tuple(centre), verts, (width, height)))
        if stack == 0.0:
            # The post stands just behind the face.
            back = np.array([travel[0], 0.0, travel[1]]) * 0.03
            base = np.array([xz[0], ground, xz[1]]) + back
            top = base + up * (centre_y + hh - ground)
            pw = right * 0.04
            quad = np.array([base - pw, base + pw, top - pw, top - pw, base + pw, top + pw])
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
        furniture.heads.append(SignalHead(junction.id, approach.group, spec, head["lamps"], origin3))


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
                placer.sign(b, approach.line_s - d * 0.5, d, kind, seed + 11 * k)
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

    furniture.signs = placer.signs
    if placer.posts:
        furniture.posts = np.vstack(placer.posts).astype("f4")
    if static:
        furniture.signal_static = np.vstack(static).astype("f4")
    return furniture


__all__ = ["Furniture", "Sign", "SignalHead", "place_furniture"]
