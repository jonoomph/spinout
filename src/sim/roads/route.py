"""A drive through the road network.

The route is a seeded walk: it starts at one of the network's entries, and at
every junction it meets it picks a way on (straight, a turn, a ramp).  The
result is one continuous driving line with everything the planner needs
attached to stations along it: speed limits, stop points, the cross slope of
the road and the surface height (so a line on a bridge is not mistaken for
the road below it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import plan as cfg
from .assemble import BuiltEdge, BuiltNetwork
from .conventions import Convention, US
from .junctions import approach_for, mouth_half, signal_program
from .network import Edge, Junction, RoadSpec

STEP = 1.0             # m between driving-line points on a road
TURN_STEP = 0.5        # m between points through a turn
TURN_EASE = 1.0        # m a turn starts before, and ends after, the corner itself:
                       # a wider arc than the kerb's that a car can steer comfortably
TURN_KERB_CLEAR = 1.7  # m a town turn's line keeps from the corner's kerb: half the car, and the
                       # inside rear wheel's cut across the corner (it runs inside the front)
TURN_WIDEN = 0.8       # m furthest a turn is moved out to keep that clearance (the car stays in its half)
TURN_WIDEN_SPREAD = 5.0  # m either side of a shortfall over which that move is spread
TURN_WIDEN_LEAD = 12.0   # m of the lane before and after a turn over which that move fades in and out
CLOSURE_MARGIN = 75.0  # m to be out of a closed lane before its closure (cones start 45 m ahead)
LANE_SETTLE = 60.0     # m to be in the right lane before a turn or exit
EXIT_LEAD = 2.0        # s at highway speed to be in the exit lane before braking for the ramp
END_MARGIN = 12.0      # m before the end of the road where the route stops
STOP_DWELL = 1.0       # s to wait at a stop sign once stopped (it stands about 1.5 s in all)
ROAD_SMOOTHING = 12    # passes of the 1-2-1 average along the line (about a 2.5 m Gaussian on roads)
SMOOTH_TURNS = True    # junction turns too (points 0.5 m apart: about a 1 m Gaussian)
INTENT_REACH = 300.0   # m ahead at which a coming maneuver becomes the route intent

# What the route means to do next, in the order of openpilot's ``Desire``.
INTENTS = ("none", "turn_left", "turn_right", "lane_change_left", "lane_change_right", "keep_left", "keep_right")


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def travel_lanes(spec: RoadSpec, direction: int, convention: Convention = US) -> List[float]:
    """Lane centres usable in one direction, as offsets left of *travel*.

    Ordered from the lane nearest the middle of the road to the kerb lane.
    The middle lane of a two-way road with an odd number of lanes belongs to
    neither direction: it is painted yellow on both sides and nobody drives
    along it (both directions once did, head on).
    """
    lanes, width = spec.lanes, spec.lane_width
    half = 0.5 * lanes * width
    if spec.one_way or lanes == 1:
        index = list(range(lanes))
    elif lanes % 2:
        index = list(range(lanes // 2 + 1, lanes))
    else:
        index = list(range(lanes // 2, lanes))
    # Offsets for keeping right, measured left of travel (kerb lane most negative).
    offsets = [half - 0.5 * width - i * width for i in index]
    if convention.drive_side == "left":
        offsets = [-o for o in offsets]
    return offsets


def exit_settle(highway_mph: float, ramp_mph: float, taper: float, decel: float = 2.0) -> float:
    """How far before an exit the car is to be in the exit lane [m].

    Into the exit lane at the speed of traffic, then slow down: the lane change
    is done before the braking for the ramp begins, never in the middle of it.
    The ramp's limit starts halfway along the taper; braking down to it at the
    speed plan's comfortable ``decel`` (ComfortLimits.decel) reaches back from
    there, and ``EXIT_LEAD`` seconds more allows for the plan easing in early.
    """
    fast, slow = highway_mph * 0.44704, min(ramp_mph, highway_mph) * 0.44704
    braking = (fast * fast - slow * slow) / (2.0 * decel) + EXIT_LEAD * fast
    return max(LANE_SETTLE, braking - 0.5 * taper)


def edge_speed_limits(built: BuiltNetwork, b: BuiltEdge, terrain) -> Tuple[np.ndarray, np.ndarray]:
    """Posted limit along an edge: ``(start stations, mph)``.

    Long roads get lower limits through their bends and over sharp crests, as
    the single-road generator does; short ones carry their class's limit.
    """
    cached = getattr(b, "_limits", None)
    if cached is not None:
        return cached
    spec = b.edge.spec
    starts, mph = [0.0], [int(spec.speed_mph)]
    if spec.road_class != "ramp" and b.edge.length > 220.0 and terrain is not None:
        segments = cfg._compute_speed_limits(b.edge.path, terrain, built.road_friction)
        if segments:
            starts = [float(seg["start_s"]) for seg in segments]
            mph = [min(int(seg["speed_mph"]), int(spec.speed_mph)) for seg in segments]
    b._limits = (np.asarray(starts, dtype=float), np.asarray(mph, dtype=float))
    return b._limits


@dataclass
class Route:
    """One drive: a line through the network and what happens along it."""

    points: np.ndarray                 # (n, 2) driving line
    s: np.ndarray                      # station of each point
    height: np.ndarray                 # road surface height under each point
    roll: np.ndarray                   # rise of the road to the left of travel [rad]
    mph: np.ndarray                    # posted limit at each point
    stops: List[dict] = field(default_factory=list)
    maneuvers: List[dict] = field(default_factory=list)
    # Each move into another lane: ``{"s", "end_s", "side", "reason"}``,
    # side "left" or "right", reason "turn", "exit", "closure" or "route".
    lane_changes: List[dict] = field(default_factory=list)
    # Sideways step [m, left-positive] from the driving line to the next lane
    # over on the passing side (the left where traffic keeps right) that runs
    # the same way and is open; 0 where there is none (one lane, a turn, a
    # lane change, a closure).
    pass_shift: np.ndarray = field(default_factory=lambda: np.zeros(0))
    legs: List[Tuple[int, int, float, float]] = field(default_factory=list)
    # Painted lines and pavement edges beside each point, as world (x, y, z):
    # ``lines[i]`` is left far, left near, right near, right far of the lane
    # the line is in; ``edges[i]`` is the left and right edge of the lanes.
    # NaN where there is none (across junctions, and beyond the outer lanes).
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 3)))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    # How far the driving line is from a kerb on the side traffic keeps to
    # [m]: the room there is to move over before a wheel meets it.  Infinite
    # where that side has none (a shoulder, verge or ditch), 0 across a town
    # junction, whose corners are kerbed.
    kerb_room: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def kerb_room_over(self, s0: float, s1: float) -> float:
        """The least :attr:`kerb_room` from station ``s0`` to ``s1``."""
        room = self.kerb_room
        if len(room) != len(self.s) or not len(room):
            return math.inf
        i0, i1 = np.searchsorted(self.s, [s0, s1])
        span = room[max(i0 - 1, 0):min(i1 + 1, len(room))]
        return float(np.min(span)) if span.size else math.inf

    def intent_at(self, s: float, reach: float = INTENT_REACH) -> Tuple[str, float]:
        """What the route does next from station ``s``: ``(intent, metres to it)``.

        The intent is one of :data:`INTENTS`: a turn, a lane change, or keeping
        to one side for an exit or a merge, while it is under way or begins
        within ``reach``; ``("none", nan)`` otherwise.  Going straight across a
        junction is ``"none"``.
        """
        best: Optional[Tuple[float, str]] = None
        for item in self.maneuvers:
            kind = item["kind"]
            if kind in ("left", "right"):
                name = "turn_" + kind
            elif kind in ("exit", "merge") and item.get("side"):
                name = "keep_" + item["side"]
            else:
                continue
            if item.get("end_s", item["s"]) >= s and item["s"] - s <= reach:
                best = min(best, (item["s"], name)) if best else (item["s"], name)
        for item in self.lane_changes:
            if item["end_s"] >= s and item["s"] - s <= reach:
                name = "lane_change_" + item["side"]
                best = min(best, (item["s"], name)) if best else (item["s"], name)
        if best is None:
            return "none", float("nan")
        return best[1], max(best[0] - s, 0.0)

    @property
    def length(self) -> float:
        return float(self.s[-1]) if len(self.s) else 0.0

    @property
    def drive_line(self) -> List[Tuple[float, float]]:
        return [(float(x), float(z)) for x, z in self.points]

    def height_at(self, s: float) -> float:
        return float(np.interp(s, self.s, self.height))

    def roll_at(self, s: float) -> float:
        return float(np.interp(s, self.s, self.roll))

    def speed_limits(self) -> List[dict]:
        """Runs of equal limit: ``{"start_s", "end_s", "speed_mph"}``."""
        if not len(self.s):
            return []
        change = np.where(np.diff(self.mph) != 0)[0] + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(self.s) - 1]))
        return [
            {
                "start_s": float(self.s[a]),
                "end_s": float(self.s[b]),
                "speed_mph": int(self.mph[a]),
                "start_idx": int(a),
                "end_idx": int(b),
                "sign_idx": -1,
            }
            for a, b in zip(starts, ends)
        ]


class _Builder:
    def __init__(self, built: BuiltNetwork, terrain, convention: Convention):
        self.built = built
        self.net = built.network
        self.terrain = terrain
        self.convention = convention
        self.pts: List[np.ndarray] = []
        self.height: List[np.ndarray] = []
        self.roll: List[np.ndarray] = []
        self.mph: List[np.ndarray] = []
        self.markings: List[np.ndarray] = []
        self.passing: List[np.ndarray] = []
        self.kerb: List[np.ndarray] = []
        self.town_turns: List[Tuple[int, np.ndarray, np.ndarray]] = []   # (chunk, direction in, direction out)
        self.widen_turns = True
        self.road_chunk: List[bool] = []                # a stretch of road, not a turn or taper
        self.marks: List[Tuple[int, int, dict]] = []   # (chunk, index in chunk, stop)
        self.maneuvers: List[Tuple[int, dict]] = []     # (chunk, maneuver)
        self.lane_moves: List[Tuple[int, int, int, dict]] = []   # (chunk, start, end, lane change)
        self.legs: List[Tuple[int, int, float, float]] = []
        self.total = 0.0

    # -- pieces ---------------------------------------------------------

    def _lane_plan(self, length, off_start, off_end, lanes, change_len, rng, wander, closed=(),
                   lane_settle=LANE_SETTLE):
        """Lane changes over a stretch: ``[(from dist, to dist, from off, to off, why)]``.

        ``why`` is "closure" (out of a shut lane), "route" (wandering) or
        "end" (into the lane wanted at the end of the stretch).

        ``closed`` lists lanes shut for roadworks as ``(from dist, to dist,
        offset)``; the plan is out of each well before its cones begin.
        """
        moves = []
        current, pos = off_start, 0.0
        settle = change_len + lane_settle if off_end is not None else 40.0
        guard = [(a - CLOSURE_MARGIN, b + 15.0, o) for a, b, o in closed]

        def shut(lane, a, b):
            return any(g0 < b and g1 > a and abs(lane - o) < 1e-3 for g0, g1, o in guard)

        if len(lanes) > 1 and (wander or guard):
            step = cfg.LANE_CHANGE_MIN_DIST
            pos = step if wander else 0.0
            if shut(current, 0.0, 2.0 * change_len + step):
                pos = 0.0
            while pos + change_len < length - settle or (shut(current, pos, length) and pos < length):
                # Far enough ahead that the next decision is still in time.
                ahead = pos + 2.0 * change_len + step
                near = [o for o in lanes if abs(abs(o - current) - abs(lanes[0] - lanes[1])) < 1e-3]
                near = [o for o in near if not shut(o, pos, ahead)]
                why = "route"
                if shut(current, pos, ahead):
                    choice = near or [current]
                    target = choice[0]
                    why = "closure"
                elif wander and pos + change_len < length - settle:
                    choice = [current] + near
                    target = choice[int(rng.integers(len(choice)))]
                else:
                    target = current
                if abs(target - current) > 1e-6:
                    moves.append((pos, pos + change_len, current, target, why))
                    current = target
                    pos += change_len
                pos += cfg.LANE_CHANGE_MIN_DIST
        if off_end is not None and abs(off_end - current) > 1e-6:
            last = moves[-1][1] if moves else 0.0
            span = change_len * max(1.0, abs(off_end - current) / max(abs(lanes[0] - lanes[-1]) / max(len(lanes) - 1, 1), 1.0) * 0.6)
            start = max(last, length - lane_settle - span)
            end = min(start + span, length)
            moves.append((start, max(end, start + 1e-3), current, off_end, "end"))
        return moves

    def road(self, b: BuiltEdge, d: int, s_a: float, s_b: float, off_start: float,
             off_end: Optional[float], rng, *, wander: bool = False, stop: Optional[dict] = None,
             stop_s: Optional[float] = None, reason: str = "turn",
             lane_settle: float = LANE_SETTLE) -> float:
        """Drive along an edge from ``s_a`` to ``s_b``; returns the lane offset at the end.

        The car changes lanes only for a reason: to be in the lane it needs
        at ``off_end`` (``reason`` says why: a turn or an exit) and to get out
        of a lane closed ahead.  ``wander`` also lets it move between lanes
        at random, which no driver does without a reason the camera can see.
        """
        length = (s_b - s_a) * d
        if length <= 1e-6:
            return off_start
        spec = b.edge.spec
        lanes = travel_lanes(spec, d, self.convention)
        change_len = float(np.interp(spec.speed_mph, [25, 80], [40.0, 120.0]))
        closed = [
            ((c.start_s - s_a) * d, (c.end_s - s_a) * d, c.lane)
            for c in getattr(self.built.network, "closures", [])
            if c.edge == b.edge.id and c.direction == d
        ]
        moves = self._lane_plan(length, off_start, off_end, lanes, change_len, rng, wander, closed,
                                lane_settle)
        dist = np.arange(0.0, length, STEP)
        extra = [length]
        stop_dist = None
        if stop is not None and stop_s is not None:
            stop_dist = min(max((stop_s - s_a) * d, 0.0), length)
            extra.append(stop_dist)
        dist = np.unique(np.concatenate((dist, extra)))
        off = np.full(len(dist), float(off_start))
        for a, e, o0, o1, _ in moves:
            t = _smooth((dist - a) / max(e - a, 1e-6))
            off = np.where(dist >= a, o0 + (o1 - o0) * t, off)
        s_edge = s_a + d * dist
        off_edge = d * off
        pts = b.edge.points_at(s_edge, off_edge)
        pitch = np.interp(s_edge, b.s, b.pitch)
        centre = np.interp(s_edge, b.s, b.surface_y)
        if spec.cross_pitch_mode == "bank":
            height = centre + np.tan(pitch) * off_edge
            roll = pitch * d
        else:
            height = centre - np.tan(pitch) * np.abs(off_edge)
            roll = -np.sign(off) * pitch
        starts, limits = edge_speed_limits(self.built, b, self.terrain)
        mph = limits[np.clip(np.searchsorted(starts, s_edge, side="right") - 1, 0, len(limits) - 1)]
        chunk = self._add(pts, height, roll, mph, self._markings(b, d, s_edge, off, pitch, centre),
                          self._passing(dist, off, lanes, spec.lane_width, closed), self._kerb_room(b, d, off))
        for a, e, o0, o1, why in moves:
            if abs(o1 - o0) < 0.5 * spec.lane_width:
                continue
            because = reason if why == "end" else why
            self.lane_moves.append((chunk, int(np.argmin(np.abs(dist - a))), int(np.argmin(np.abs(dist - e))),
                                    {"side": "left" if o1 > o0 else "right", "reason": because}))
        if stop_dist is not None:
            self.marks.append((chunk, int(np.argmin(np.abs(dist - stop_dist))), stop))
        self.legs.append((b.edge.id, d, float(s_a), float(s_b)))
        return float(off[-1])

    def _passing(self, dist, off, lanes, width, closed) -> np.ndarray:
        """Step to the open lane on the passing side at each point, or 0."""
        side = 1.0 if self.convention.drive_side == "right" else -1.0
        lanes = np.asarray(lanes, dtype=float)
        off = np.asarray(off, dtype=float)
        target = off + side * width
        centred = np.min(np.abs(off[:, None] - lanes[None, :]), axis=1) < 0.3
        there = np.min(np.abs(target[:, None] - lanes[None, :]), axis=1) < 0.3
        for c0, c1, lane in closed:
            there &= ~((dist >= c0 - CLOSURE_MARGIN) & (dist <= c1 + 15.0) & (np.abs(target - lane) < 0.3))
        return np.where(centred & there, side * width, 0.0)

    def _kerb_room(self, b: BuiltEdge, d: int, off) -> np.ndarray:
        """Distance from the driving line to the kerb on the side traffic keeps to, or inf.

        A town street is kerbed both sides; elsewhere a road with a sidewalk on
        that side (see ``streetscape.sidewalk_stretches``).  The kerb stands at
        the paved edge, shoulder included.  ``off`` is left of travel.
        """
        spec = b.edge.spec
        keep = -1.0 if self.convention.drive_side == "right" else 1.0      # left of travel
        edge_side = keep * d                                                # the same side, in the edge's own frame
        kerbed = self.net.template == "town" or (
            spec.sidewalk > 0.0 and spec.sidewalk_side in (0, int(edge_side)))
        if not kerbed:
            return np.full(len(off), math.inf)
        return np.maximum(spec.half_width - keep * np.asarray(off, dtype=float), 0.0)

    def _markings(self, b: BuiltEdge, d: int, s_edge, off, pitch, centre) -> np.ndarray:
        """Lane lines and pavement edges beside a stretch of road, ``(n, 6, 3)``.

        ``off`` is the driving line's offset left of travel.  The lane is the
        one that offset is in; its lines, the next ones out, then the edges.
        """
        spec = b.edge.spec
        width = spec.lane_width
        half = 0.5 * spec.lanes * width
        index = np.clip(np.floor((np.asarray(off) + half) / width), 0, spec.lanes - 1)
        right = -half + index * width
        left = right + width
        columns = [left + width, left, right, right - width, np.full(len(right), half), np.full(len(right), -half)]
        out = np.full((len(right), 6, 3), np.nan)
        for k, column in enumerate(columns):
            ok = (column <= half + 1e-6) & (column >= -half - 1e-6)
            off_edge = d * column
            pts = b.edge.points_at(s_edge, off_edge)
            if spec.cross_pitch_mode == "bank":
                y = centre + np.tan(pitch) * off_edge
            else:
                y = centre - np.tan(pitch) * np.abs(off_edge)
            out[ok, k, 0], out[ok, k, 1], out[ok, k, 2] = pts[ok, 0], y[ok], pts[ok, 1]
        return out

    def _add(self, pts, height, roll, mph, markings=None, passing=None, kerb=None) -> int:
        self.road_chunk.append(markings is not None)
        self.passing.append(np.zeros(len(pts)) if passing is None else np.asarray(passing, dtype=float))
        if kerb is None:
            kerb = np.full(len(pts), math.inf)
        self.kerb.append(np.asarray(kerb, dtype=float))
        self.markings.append(
            np.full((len(pts), 6, 3), np.nan) if markings is None else np.asarray(markings, dtype=float)
        )
        self.pts.append(np.asarray(pts, dtype=float))
        self.height.append(np.asarray(height, dtype=float))
        self.roll.append(np.asarray(roll, dtype=float))
        self.mph.append(np.asarray(mph, dtype=float))
        if len(pts) > 1:
            self.total += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        return len(self.pts) - 1

    def turn(self, p0, d0, h0, p1, d1, h1, mph: float) -> None:
        """A smooth curve from one lane to another across a junction."""
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        dist = float(np.linalg.norm(p1 - p0))
        if dist < 1e-3:
            return
        reach = 0.38 * dist
        c0, c1 = p0 + np.asarray(d0) * reach, p1 - np.asarray(d1) * reach
        t = np.linspace(0.0, 1.0, max(6, int(1.3 * dist / TURN_STEP)))[:, None]
        pts = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * c0 + 3 * (1 - t) * t * t * c1 + (t ** 3) * p1
        if self.net.template == "town" and self.widen_turns:
            self.town_turns.append((len(self.pts), np.asarray(d0, dtype=float), np.asarray(d1, dtype=float)))
        height = h0 + (h1 - h0) * t[:, 0]
        # The junction's own surface, where it can be found near that height.
        for i, (x, z) in enumerate(pts):
            hit = self.built.surface.query(float(x), float(z), False, None, float(height[i]) + 1.0)
            if hit is not None and abs(hit[0] - height[i]) < 1.5:
                height[i] = hit[0]
        self._add(pts, height, np.zeros(len(pts)), np.full(len(pts), float(mph)),
                  kerb=self._turn_kerb(d0, d1, len(pts)))

    def _widen(self, pts: np.ndarray, taper: np.ndarray, d0, d1) -> np.ndarray:
        """Move a turn out from the corner where it runs closer to the kerb than :data:`TURN_KERB_CLEAR`.

        The curve eases round inside the arc of the kerb, and the inside rear
        wheel cuts further in than the line: on a tight town corner it would
        mount the kerb.  So, as a driver swings a little wide, the line is moved
        out where it is short of room, the move spread smoothly along it.
        ``pts`` are the turn with a stretch of lane either side, over which
        ``taper`` (0 to 1) fades the move in and out: within the lane, so the
        turn itself keeps its radius.
        """
        turn = float(d0[0] * d1[1] - d0[1] * d1[0])
        if abs(turn) < 0.3 or len(pts) < 5:
            return pts
        tangent = np.gradient(pts, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        # Towards the corner (the inside of the turn).
        inside = np.sign(turn) * np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
        surface = self.built.surface
        steps = np.arange(0.1, TURN_KERB_CLEAR + 1e-9, 0.1)

        def room(line):
            out = np.full(len(line), TURN_KERB_CLEAR)
            for i, (x, z) in enumerate(line):
                for step in steps:
                    if not surface.on_deck(float(x + inside[i, 0] * step), float(z + inside[i, 1] * step)):
                        out[i] = step - 0.1
                        break
            return out

        # Spread over a few metres, so the line bends out and back gently.
        half = max(int(round(TURN_WIDEN_SPREAD / TURN_STEP)), 1)
        window = np.hanning(2 * half + 3)[1:-1]
        window /= window.sum()
        shift = np.zeros(len(pts))
        line = pts
        for _ in range(4):
            short = np.clip(TURN_KERB_CLEAR - room(line), 0.0, None)
            if short.max() < 0.05:
                break
            want = np.clip(shift + short, 0.0, TURN_WIDEN)
            # Each shortfall widened to the spread first, so smoothing keeps its
            # peak: a narrow notch in the corner is cleared in full, not in part.
            padded = np.pad(want, half, mode="edge")
            held = np.max(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)
            spread = np.convolve(np.pad(held, half, mode="edge"), window, mode="valid")
            shift = np.clip(np.maximum(spread, shift), 0.0, TURN_WIDEN) * taper
            line = pts - inside * shift[:, None]
        return line

    def _widen_turn(self, pts: np.ndarray, offsets, chunk: int, d0, d1) -> np.ndarray:
        """:meth:`_widen` one turn of the whole line, with :data:`TURN_WIDEN_LEAD` of lane either side."""
        a, b = int(offsets[chunk]), int(offsets[chunk + 1])
        if b - a < 3:
            return pts
        step = np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1)]
        along = np.cumsum(step)
        i0 = int(np.searchsorted(along, along[a] - TURN_WIDEN_LEAD))
        i1 = int(np.searchsorted(along, along[b - 1] + TURN_WIDEN_LEAD, side="right"))
        u = along[i0:i1]
        lead_in, lead_out = max(along[a] - u[0], 1e-6), max(u[-1] - along[b - 1], 1e-6)
        taper = _smooth((u - u[0]) / lead_in) * _smooth((u[-1] - u) / lead_out)
        pts = pts.copy()
        pts[i0:i1] = self._widen(pts[i0:i1], taper, d0, d1)
        return pts

    def _turn_kerb(self, d0, d1, n: int) -> np.ndarray:
        """Kerb room across a junction: none on a town turn towards the car's own side.

        That turn hugs the corner, which in town is kerbed; going straight on or
        turning across the road the corners are well clear, and the room is the
        road's on the way in.  Outside town the corners are open ground.
        """
        before = self.kerb[-1][-1] if self.kerb and len(self.kerb[-1]) else math.inf
        if self.net.template != "town":
            return np.full(n, math.inf)
        keep = -1.0 if self.convention.drive_side == "right" else 1.0
        d0, d1 = np.asarray(d0, dtype=float), np.asarray(d1, dtype=float)
        towards_left = float(d1[0] * -d0[1] + d1[1] * d0[0])      # d1 along the left of d0
        return np.full(n, 0.0 if keep * towards_left > 0.3 else before)

    def blend(self, pts_a, pts_b, h_a, h_b, roll, mph_a: float, mph_b: float) -> None:
        """Slide sideways from one line to another running beside it (a ramp taper)."""
        t = _smooth(np.linspace(0.0, 1.0, len(pts_a)))
        pts = pts_a + (pts_b - pts_a) * t[:, None]
        mph = np.where(t < 0.5, mph_a, mph_b)
        self._add(pts, h_a + (h_b - h_a) * t, roll, mph)

    def mark_maneuver(self, kind: str, junction: Junction, side: Optional[str] = None) -> None:
        """A maneuver made over the next piece added (a turn or a taper)."""
        item = {"kind": kind, "junction": junction.id}
        if side:
            item["side"] = side
        self.maneuvers.append((len(self.pts), item))

    # -- result ---------------------------------------------------------

    def finish(self) -> Route:
        offsets = np.cumsum([0] + [len(p) for p in self.pts])
        pts = np.concatenate(self.pts)
        for chunk, d0, d1 in self.town_turns:
            pts = self._widen_turn(pts, offsets, chunk, d0, d1)
        height = np.concatenate(self.height)
        roll = np.concatenate(self.roll)
        mph = np.concatenate(self.mph)
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.05
        index = np.cumsum(keep) - 1  # new index of every old point
        pts, height, roll, mph = pts[keep], height[keep], roll[keep], mph[keep]
        markings = np.concatenate(self.markings)[keep]
        passing = np.concatenate(self.passing)[keep]
        kerb_room = np.concatenate(self.kerb)[keep]
        on_road = np.concatenate([np.full(len(c), r) for c, r in zip(self.pts, self.road_chunk)])[keep]
        # Roads are polylines, so a lane sampled from one turns a little at
        # some points and not at all at others.  Averaging each point with its
        # neighbours evens that out (and moves nothing by more than a few
        # centimetres), which is what lets a controller read the curvature.
        if len(pts) > 4:
            pts = pts.copy()
            pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
            # Along roads the corners of the polyline are metres apart, and
            # one pass leaves each as a sharp flick of the wheel (and of the
            # path a driving model learns).  Spread them over a few metres:
            # roads bend gently, so the line moves by a centimetre or two.
            # Junction turns are drawn smooth already and are left as they are.
            inner = np.ones(len(pts), dtype=bool) if SMOOTH_TURNS else on_road.copy()
            inner[0] = inner[-1] = False
            for _ in range(ROAD_SMOOTHING):
                avg = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
                pts[1:-1] = np.where(inner[1:-1, None], avg, pts[1:-1])
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
        stops = []
        for chunk, local, stop in self.marks:
            stop = dict(stop)
            stop["s"] = float(s[index[offsets[chunk] + local]])
            stops.append(stop)
        maneuvers = []
        for chunk, item in self.maneuvers:
            item = dict(item)
            at = min(int(offsets[min(chunk, len(offsets) - 1)]), len(index) - 1)
            item["s"] = float(s[index[at]])
            if item["kind"] == "straight" or chunk + 1 >= len(offsets):
                item["end_s"] = item["s"]
            else:
                item["end_s"] = float(s[index[min(int(offsets[chunk + 1]) - 1, len(index) - 1)]])
            maneuvers.append(item)
        lane_changes = []
        for chunk, a, e, item in self.lane_moves:
            item = dict(item)
            item["s"] = float(s[index[offsets[chunk] + a]])
            item["end_s"] = float(s[index[offsets[chunk] + e]])
            lane_changes.append(item)
        lane_changes.sort(key=lambda item: item["s"])
        stops.sort(key=lambda item: item["s"])
        return Route(points=pts, s=s, height=height, roll=roll, mph=mph, stops=stops,
                     maneuvers=maneuvers, lane_changes=lane_changes, pass_shift=passing, legs=self.legs,
                     lines=markings[:, :4], edges=markings[:, 4:], kerb_room=kerb_room)


def _stop_for(approach, junction: Junction) -> Optional[dict]:
    if approach is None or approach.control is None:
        return None
    if approach.control == "signal":
        program = signal_program(junction)
        return {
            "kind": "signal",
            "dwell": 0.0,
            "state_fn": program.state_fn(approach.group),
            "ref": ("junction", junction.id, approach.edge, approach.direction),
        }
    return {
        "kind": "stop_sign",
        "dwell": STOP_DWELL,
        "ref": ("junction", junction.id, approach.edge, approach.direction),
    }


def _left_of(direction: np.ndarray) -> np.ndarray:
    return np.array([-direction[1], direction[0]])


def build_route(
    built: BuiltNetwork,
    rng,
    terrain=None,
    *,
    convention: Convention = US,
    max_length: float = 3200.0,
    min_length: float = 900.0,
    start: Optional[Tuple[int, int]] = None,
    max_events: int = 40,
    widen_turns: bool = True,
) -> Route:
    """Pick a drive through ``built`` and return its driving line.

    ``start`` is ``(edge id, direction)``; left out, one of the network's
    entries is drawn.  The same ``rng`` state always gives the same route.
    ``widen_turns`` swings town turns wide of the corner's kerb (see
    ``_Builder._widen``); traffic's own paths are left as drawn.
    """
    net = built.network
    out = _Builder(built, terrain, convention)
    out.widen_turns = widen_turns
    if start is None:
        entries = net.entries or [(next(iter(net.edges)), 1)]
        # The first entry is the template's main road: usually start there.
        pick = 0 if float(rng.random()) < 0.6 else int(rng.integers(len(entries)))
        start = entries[pick]
    edge = net.edges[start[0]]
    d = int(start[1])
    s = 0.0 if d > 0 else edge.length
    lanes = travel_lanes(edge.spec, d, convention)
    off = lanes[int(rng.integers(len(lanes)))]
    visited: set = set()
    passed: set = set()
    kerb = -1  # index of the kerb lane in ``travel_lanes``

    def b_of(e: Edge) -> BuiltEdge:
        return built.edges[e.id]

    def events(e: Edge, direction: int, at: float):
        found = []
        for j in net.junctions_on(e.id):
            dist = (j.major_s - at) * direction
            if dist > 1e-6 and j.id not in passed:
                found.append((dist, "major", j))
        end_dist = (e.length - at) if direction > 0 else at
        end_id = e.end_junction if direction > 0 else e.start_junction
        found.append((end_dist, "end", net.junctions.get(end_id) if end_id is not None else None))
        return sorted(found, key=lambda item: item[0])

    def weigh(base: float, e: Edge, direction: int, at: float) -> float:
        """Favour ways on that lead somewhere while the drive is still short."""
        more = any((j.major_s - at) * direction > 30.0 for j in net.junctions_on(e.id))
        end_id = e.end_junction if direction > 0 else e.start_junction
        remaining = (e.length - at) if direction > 0 else at
        if more or end_id is not None or out.total + remaining >= min_length:
            return base
        return 0.08 * base

    for _ in range(max_events):
        ahead = events(edge, d, s)
        dist, kind, junction = ahead[0]
        b = b_of(edge)

        if out.total > max_length:
            run = min(dist - 30.0, 90.0)
            if run > 25.0:
                out.road(b, d, s, s + d * run, off, None, rng, wander=False)
                break

        if kind == "end" and junction is None:
            out.road(b, d, s, s + d * max(dist - END_MARGIN, 0.0), off, None, rng)
            break

        if kind == "major" and junction.kind == "ramp":
            leg = junction.legs[0]
            ramp = net.edges[leg.edge]
            can_exit = (
                leg.end == "start"
                and leg.side == int(convention.side_sign) * d
                and junction.id not in visited
                and out.total < max_length
            )
            passed.add(junction.id)
            if not (can_exit and float(rng.random()) < 0.8):
                continue
            visited.add(junction.id)
            lanes = travel_lanes(edge.spec, d, convention)
            taper = min(junction.taper, ramp.length - 5.0)
            off = out.road(b, d, s, junction.major_s, off, lanes[kerb], rng, reason="exit",
                           lane_settle=exit_settle(edge.spec.speed_mph, ramp.spec.speed_mph, taper))
            out.mark_maneuver("exit", junction, side=convention.drive_side)
            along = np.arange(0.0, taper + 1e-6, STEP)
            rb = b_of(ramp)
            hw_s = junction.major_s + d * along
            pts_a = edge.points_at(hw_s, d * off)
            pts_b = ramp.points_at(along, 0.0)
            h_a = np.array([b.surface_height(v, d * off) for v in hw_s])
            h_b = np.interp(along, rb.s, rb.surface_y)
            roll = np.interp(hw_s, b.s, b.pitch) * (d if edge.spec.cross_pitch_mode == "bank" else 1.0)
            out.blend(pts_a, pts_b, h_a, h_b, roll, float(edge.spec.speed_mph), float(ramp.spec.speed_mph))
            edge, d, s, off = ramp, 1, float(along[-1]), 0.0
            passed = set()
            continue

        if kind == "major":
            approach = approach_for(net, junction, edge.id, d)
            passed.add(junction.id)
            if approach is None:
                continue
            options: List[Tuple[float, object]] = []
            fresh = junction.id not in visited and out.total < max_length
            options.append((weigh(1.0, edge, d, junction.major_s + d * 31.0), None))
            if fresh:
                for leg in junction.legs:
                    target = net.edges[leg.edge]
                    d_leg = 1 if leg.end == "start" else -1
                    if d_leg < 0 and target.spec.one_way:
                        continue
                    if target.length < 3.0 * junction.corner_radius + 20.0:
                        continue
                    options.append((weigh(0.55, target, d_leg, 0.0 if d_leg > 0 else target.length), leg))
            weights = np.array([w for w, _ in options])
            choice = options[int(rng.choice(len(options), p=weights / weights.sum()))][1]
            visited.add(junction.id)
            stop = _stop_for(approach, junction)
            lanes = travel_lanes(edge.spec, d, convention)
            if choice is None:
                if stop is not None:
                    off = out.road(b, d, s, approach.line_s, off, None, rng, stop=stop, stop_s=approach.line_s)
                    s = approach.line_s
                out.mark_maneuver("straight", junction)
                continue
            leg = choice
            target = net.edges[leg.edge]
            d_leg = 1 if leg.end == "start" else -1
            left = leg.side * d > 0
            lane_in = lanes[0] if left else lanes[kerb]
            turn_s = approach.corner_s - d * TURN_EASE
            off = out.road(b, d, s, turn_s, off, lane_in, rng, stop=stop, stop_s=approach.line_s)
            out.mark_maneuver("left" if left else "right", junction)
            tip = 0.0 if leg.end == "start" else target.length
            s_out = tip + d_leg * (junction.corner_radius + TURN_EASE)
            lanes_out = travel_lanes(target.spec, d_leg, convention)
            lane_out = lanes_out[0] if left else lanes_out[kerb]
            tb = b_of(target)
            out.turn(
                edge.offset_point(turn_s, d * off), edge.direction_at(turn_s) * d,
                b.surface_height(turn_s, d * off),
                target.offset_point(s_out, d_leg * lane_out), target.direction_at(s_out) * d_leg,
                tb.surface_height(s_out, d_leg * lane_out),
                min(edge.spec.speed_mph, target.spec.speed_mph),
            )
            edge, d, s, off = target, d_leg, s_out, lane_out
            passed = set()
            continue

        # The end of this road, at a junction.
        if junction.kind == "ramp":
            highway = net.edges[junction.major]
            hb = b_of(highway)
            ramp_dir = edge.direction_at(edge.length - 2.0)
            d_hw = 1 if float(np.dot(ramp_dir, highway.direction_at(junction.major_s))) >= 0.0 else -1
            taper = min(junction.taper, edge.length - 5.0)
            out.road(b, d, s, edge.length - taper, off, 0.0, rng, wander=False)
            out.mark_maneuver("merge", junction, side="left" if convention.drive_side == "right" else "right")
            along = np.arange(0.0, taper + 1e-6, STEP)
            lanes = travel_lanes(highway.spec, d_hw, convention)
            lane = lanes[kerb]
            hw_s = junction.major_s - d_hw * (taper - along)
            pts_a = edge.points_at(edge.length - taper + along, 0.0)
            pts_b = highway.points_at(hw_s, d_hw * lane)
            h_a = np.interp(edge.length - taper + along, b.s, b.surface_y)
            h_b = np.array([hb.surface_height(v, d_hw * lane) for v in hw_s])
            roll = np.interp(hw_s, hb.s, hb.pitch) * (d_hw if highway.spec.cross_pitch_mode == "bank" else 1.0)
            out.blend(pts_a, pts_b, h_a, h_b, roll, float(edge.spec.speed_mph), float(highway.spec.speed_mph))
            visited.add(junction.id)
            edge, d, s, off = highway, d_hw, float(junction.major_s), lane
            passed = {junction.id}
            continue

        approach = approach_for(net, junction, edge.id, d)
        leg = junction.leg_for(edge.id)
        major = net.edges[junction.major]
        mb = b_of(major)
        tip = edge.length if d > 0 else 0.0
        corner_s = (approach.corner_s if approach is not None else tip - d * junction.corner_radius) - d * TURN_EASE
        heading = edge.direction_at(tip) * d
        reach = mouth_half(net, junction) + junction.corner_radius + TURN_EASE
        options = []
        for d_new in (1, -1):
            if d_new < 0 and major.spec.one_way:
                continue
            s_exit = junction.major_s + d_new * reach
            if not 10.0 < s_exit < major.length - 10.0:
                continue
            turn_left = float(np.dot(major.direction_at(s_exit) * d_new, _left_of(heading))) > 0.0
            options.append((weigh(1.0, major, d_new, s_exit), ("major", d_new, turn_left)))
        for other in junction.legs:
            if other.edge == edge.id or other.side == leg.side:
                continue
            target = net.edges[other.edge]
            d_leg = 1 if other.end == "start" else -1
            if d_leg < 0 and target.spec.one_way:
                continue
            options.append((weigh(1.2, target, d_leg, 0.0 if d_leg > 0 else target.length), ("across", other, d_leg)))
        if not options:
            out.road(b, d, s, tip - d * END_MARGIN, off, None, rng)
            break
        weights = np.array([w for w, _ in options])
        choice = options[int(rng.choice(len(options), p=weights / weights.sum()))][1]
        visited.add(junction.id)
        stop = _stop_for(approach, junction)
        stop_s = approach.line_s if approach is not None else None
        lanes = travel_lanes(edge.spec, d, convention)
        if choice[0] == "major":
            _, d_new, turn_left = choice
            lane_in = lanes[0] if turn_left else lanes[kerb]
            off = out.road(b, d, s, corner_s, off, lane_in, rng, wander=False, stop=stop, stop_s=stop_s)
            out.mark_maneuver("left" if turn_left else "right", junction)
            s_exit = junction.major_s + d_new * reach
            lanes_out = travel_lanes(major.spec, d_new, convention)
            lane_out = lanes_out[0] if turn_left else lanes_out[kerb]
            out.turn(
                edge.offset_point(corner_s, d * off), edge.direction_at(corner_s) * d,
                b.surface_height(corner_s, d * off),
                major.offset_point(s_exit, d_new * lane_out), major.direction_at(s_exit) * d_new,
                mb.surface_height(s_exit, d_new * lane_out),
                min(edge.spec.speed_mph, major.spec.speed_mph),
            )
            edge, d, s, off = major, d_new, s_exit, lane_out
            passed = {junction.id}
        else:
            _, other, d_leg = choice
            target = net.edges[other.edge]
            tb = b_of(target)
            off = out.road(b, d, s, corner_s, off, None, rng, wander=False, stop=stop, stop_s=stop_s)
            out.mark_maneuver("straight", junction)
            tip_out = 0.0 if other.end == "start" else target.length
            s_out = tip_out + d_leg * (junction.corner_radius + TURN_EASE)
            lanes_out = travel_lanes(target.spec, d_leg, convention)
            lane_out = min(lanes_out, key=lambda o: abs(o - off))
            out.turn(
                edge.offset_point(corner_s, d * off), edge.direction_at(corner_s) * d,
                b.surface_height(corner_s, d * off),
                target.offset_point(s_out, d_leg * lane_out), target.direction_at(s_out) * d_leg,
                tb.surface_height(s_out, d_leg * lane_out),
                min(edge.spec.speed_mph, target.spec.speed_mph),
            )
            edge, d, s, off = target, d_leg, s_out, lane_out
            passed = set()

    route = out.finish()
    if route.length > 12.0:
        route.stops.append({"s": route.length - 2.0, "kind": "end", "dwell": 0.0, "setback": 0.0})
    return route


def route_plan(built: BuiltNetwork, route: Route, start_edge: Optional[Edge] = None) -> Dict:
    """The plan record the planner and renderer read, for a route."""
    first = built.network.edges[route.legs[0][0]] if route.legs else next(iter(built.network.edges.values()))
    spec = first.spec
    return {
        "lane_width": spec.lane_width,
        "lanes": spec.lanes,
        "shoulder": spec.shoulder,
        "road_height": spec.road_height,
        "road_class": spec.road_class,
        "cross_pitch": spec.cross_pitch,
        "cross_pitch_profile": route.roll_at,
        "cross_pitch_mode": "bank",
        "ditch_width": spec.ditch_width,
        "ditch_depth": spec.ditch_depth,
        "road_friction": built.road_friction,
        "speed_limits": route.speed_limits(),
        "drive_line": route.drive_line,
        "stops": route.stops,
        "route": route,
        "template": built.network.template,
    }


__all__ = ["Route", "build_route", "edge_speed_limits", "route_plan", "travel_lanes"]
