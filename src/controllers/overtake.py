"""Passing a slow car: over to the next lane, by it, and back.

A driver held up by a slower car, with an open lane beside and no turn or
exit coming, signals, eases over well before reaching it, goes by at their
own speed, and comes back once there is a comfortable gap behind.  That is
what :class:`Passer` decides, a control period at a time.  The move itself is
a :class:`~src.sim.lane_move.LaneMove` laid along the road, so the planner,
its preview and the plan show it ahead of the car.

It passes only:
  - a moving vehicle (not a person, and not a queue at a stop) that is
    clearly slower than the car wants to go,
  - where the lane on the passing side runs the same way, is open, and stays
    so for the whole pass,
  - with no turn, exit, lane change or stop on the route before the car
    would be back in its lane,
  - when nothing slower is in the passing lane ahead.

What is ahead is known as a driver sees it through the windscreen (see
``src.sim.truth``): the car being passed is tracked by dead reckoning once it
is alongside.  What is beside and behind is known as the car's blind-spot
monitor reports it (see ``src.sim.blindspot``), as a driver checks the
mirrors: it does not pull out while someone is beside or coming up in the
passing lane (calling off a pull-out that has not begun), and does not come
back in while someone is beside it on that side.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from src.sim.lane_move import LaneMove, lane_change_length

_VEHICLE = 4


@dataclass
class PassGains:
    """When and how the car passes.

      slower_by: pass only something at least this much slower than the car wants to go [m/s]
      min_lead_speed: and moving at least this fast (not a queue) [m/s]
      min_want: and only where the car wants at least this speed [m/s]
      start_gap: begin to pull out this many seconds (at the car's speed) behind it
      return_gap: come back with this many seconds (at its speed) of room behind
      return_min: and at least this many metres
      vehicle_length: length taken for the car being passed [m]
      max_pass_seconds: give up on a pass that would take longer than this [s]
      margin: road beyond the pass kept clear of maneuvers and lane ends [m]
      lane_half: half-width of a lane for telling which one something is in [m]
      cooldown: time after a pass before another [s]
      max_hold: longest stay in the passing lane [s]
      give_up: held up this long in the passing lane, drop back behind the car [s]
    """

    slower_by: float = 3.0
    min_lead_speed: float = 3.0
    min_want: float = 11.0
    start_gap: float = 3.5
    return_gap: float = 1.0
    return_min: float = 10.0
    vehicle_length: float = 6.0
    max_pass_seconds: float = 25.0
    margin: float = 100.0
    lane_half: float = 1.7
    cooldown: float = 8.0
    max_hold: float = 45.0
    give_up: float = 4.0


class RouteAhead:
    """What the passer asks of the route: lanes, maneuvers and stops ahead."""

    def __init__(self, route) -> None:
        self.route = route

    def pass_shift(self, s0: float, s1: float) -> float:
        """The passing lane's step if it is open all the way from ``s0`` to ``s1``, else 0."""
        route = self.route
        shift = getattr(route, "pass_shift", None)
        if shift is None or len(shift) != len(route.s) or s1 > route.s[-1]:
            return 0.0
        i0, i1 = np.searchsorted(route.s, [s0, s1])
        span = shift[max(i0 - 1, 0):min(i1 + 1, len(shift))]
        if span.size == 0 or not np.all(span == span[0]):
            return 0.0
        return float(span[0])

    def clear(self, s: float, reach: float) -> bool:
        """No maneuver, lane change or stop in the next ``reach`` metres."""
        name, _ = self.route.intent_at(s, reach=reach)
        if name != "none":
            return False
        return not any(s < stop["s"] <= s + reach for stop in self.route.stops)


@dataclass
class _Target:
    """The car being passed: how far ahead of the car's front it is, and its speed."""

    distance: float
    speed: float


class Passer:
    """Decides when to pull out, and when to come back."""

    def __init__(self, gains: Optional[PassGains] = None) -> None:
        self.gains = gains or PassGains()
        self.reset()

    def reset(self) -> None:
        self.move: Optional[LaneMove] = None
        self.target: Optional[_Target] = None
        self._since = math.inf          # time since the last pass ended
        self._held = 0.0
        self._stuck = 0.0
        self.reason = ""
        self.home_lead: Optional[Tuple[float, float, int]] = None

    @property
    def active(self) -> bool:
        return self.move is not None

    def _lanes(self, seen, s: float, line_shift: float) -> Optional[Tuple[np.ndarray, ...]]:
        """Road users as ``(ahead, sideways from the route's lane, speed, kind)``."""
        if seen is None or not len(seen[0]):
            return None
        ahead, left, speed, kind = (np.asarray(a, dtype=float) for a in seen)
        move = self.move
        shift = np.array([move.sample(s + a)[0] for a in ahead]) if move is not None else 0.0
        return ahead, left + shift + line_shift, speed, kind

    def step(self, *, s: float, v: float, want: float, lead, seen, road: RouteAhead,
             line_shift: float = 0.0, dt: float = 0.1, blindspot: Tuple[bool, bool] = (False, False)
             ) -> Optional[LaneMove]:
        """One control period.  Returns the lane move to drive (or None).

        ``s`` is the car's station and ``v`` its speed, ``want`` the speed it
        would hold with the road to itself.  ``lead`` is the follower's lead
        and ``seen`` every road user ahead, sideways from the driving line
        (``line_shift`` is how far that line was moved
        over for other reasons; see ``avoid.py``).  ``blindspot`` is the
        blind-spot monitor's ``(left, right)``.
        """
        g = self.gains
        occupied = lambda width: bool(blindspot[0] if width > 0.0 else blindspot[1])
        tracks = self._lanes(seen, s, line_shift)
        self.home_lead = None
        if self.move is None:
            self._since += dt
            self.reason = ""
            if self._since >= g.cooldown:
                self._consider(s, v, want, lead, tracks, road)
                if self.move is not None and occupied(self.move.width):
                    self.move, self.target = None, None
                    self.reason = "waiting for a gap to pass"
            return self.move
        move = self.move
        if move.done(s):
            self.move, self.target, self._since = None, None, 0.0
            self.reason = ""
            return None
        if math.isfinite(move.back_s):
            self.reason = "back into its lane"
            self.home_lead = self._home_lead(tracks)
            return move
        self._held += dt
        self._track(v, tracks, dt)
        width = move.width
        if s < move.start_s:
            # Not yet moving over: call it off if the passing lane has filled.
            if self._blocked(tracks, width, v, want, ahead_to=self._window()):
                self.reset_move()
                return None
            if occupied(width):
                self.reset_move()
                self.reason = "waiting for a gap to pass"
                return None
            self.reason = "pulling out to pass"
            return move
        back_len = lane_change_length(width, v)
        must = road.pass_shift(s, s + back_len + 30.0) != width or not road.clear(s, back_len + g.margin)
        past = self.target is None or self.target.distance < -(g.return_min + g.vehicle_length
                                                                + g.return_gap * max(self.target.speed, 0.0))
        if past and tracks is not None:
            # Something else slow in the lane it came from: stay out and pass that too.
            ahead, lane, speed, kind = tracks
            room = max(g.start_gap * v, 30.0)
            slow = (np.abs(lane) < g.lane_half) & (ahead > 0.0) & (ahead < room) & (speed < want - g.slower_by)
            if slow.any() and not must and self._held < g.max_hold:
                i = int(np.flatnonzero(slow)[np.argmin(ahead[slow])])
                self.target = _Target(float(ahead[i]), float(speed[i]))
                past = False
        # Something slow in the passing lane too: stuck there a while, give up.
        held_up = s >= move.out_end and lead is not None and lead.speed < want - g.slower_by
        self._stuck = self._stuck + dt if held_up else 0.0
        alongside = self.target is not None and not past and self.target.distance <= 3.0
        if must or self._stuck >= g.give_up:
            # Come back now if still behind it (the follower drops in behind);
            # alongside, carry on until clear of it.
            go_back = not alongside
        else:
            # Never cut back in beside the car being passed.
            go_back = past or (self._held >= g.max_hold and not alongside)
        if must or go_back:
            # Coming back: whatever is in the lane it comes back to is followed from now, from
            # the passing lane, so that it drops in behind it rather than arriving on it at speed.
            self.home_lead = self._home_lead(tracks)
        if go_back and occupied(-width):
            self.reason = "waiting for a gap to get back in"
            return move
        if go_back:
            move.begin_back(s + 0.5 * v, back_len)
            self.reason = "back into its lane"
            return move
        self.reason = "passing"
        return move

    def reset_move(self) -> None:
        self.move, self.target, self._since = None, None, 0.0

    # ------------------------------------------------------------------

    def _home_lead(self, tracks) -> Optional[Tuple[float, float, int]]:
        """The nearest road user ahead in the lane the car came from: ``(metres ahead, speed, kind)``."""
        if tracks is None:
            return None
        ahead, lane, speed, kind = tracks
        there = (np.abs(lane) < self.gains.lane_half) & (ahead > 0.0) & (kind == _VEHICLE)
        if not there.any():
            return None
        i = int(np.flatnonzero(there)[np.argmin(ahead[there])])
        return float(ahead[i]), float(speed[i]), int(kind[i])

    def _window(self) -> float:
        """How far ahead the passing lane must be free: to where the car is back in its lane."""
        g, t = self.gains, self.target
        return t.distance + g.vehicle_length + g.return_min + g.return_gap * max(t.speed, 0.0) + 40.0

    def _blocked(self, tracks, width: float, v: float, want: float, ahead_to: float) -> bool:
        """Something in the passing lane ahead that is slower than the pass would be."""
        if tracks is None:
            return False
        ahead, lane, speed, _ = tracks
        there = (np.abs(lane - width) < self.gains.lane_half) & (ahead > -2.0) & (ahead < ahead_to)
        if self.target is not None:
            # The car being passed may wander towards the line; it is not in the way.
            there &= np.abs(ahead - self.target.distance) > self.gains.vehicle_length + 2.0
        return bool(np.any(there & (speed < want - 1.0)))

    def _track(self, v: float, tracks, dt: float) -> None:
        """Follow the car being passed: by sight while it is ahead, by reckoning once beside."""
        t = self.target
        if t is None:
            return
        t.distance -= (v - t.speed) * dt
        if tracks is None:
            return
        ahead, lane, speed, kind = tracks
        match = (np.abs(lane) < self.gains.lane_half) & (np.abs(ahead - t.distance) < 8.0) & (kind == _VEHICLE)
        if match.any():
            i = int(np.flatnonzero(match)[np.argmin(np.abs(ahead[match] - t.distance))])
            t.distance, t.speed = float(ahead[i]), float(speed[i])

    def _consider(self, s: float, v: float, want: float, lead, tracks, road: RouteAhead) -> None:
        g = self.gains
        if lead is None or int(lead.kind) != _VEHICLE or want < g.min_want:
            return
        if lead.speed < g.min_lead_speed or want - lead.speed < g.slower_by:
            return
        if lead.distance > max(g.start_gap * max(v, want), 35.0):
            return                                   # not close enough to matter yet
        width_guess = road.pass_shift(s, s + 1.0)
        if width_guess == 0.0:
            return
        closing = want - lead.speed
        gap_back = g.return_min + g.return_gap * lead.speed
        relative = lead.distance + g.vehicle_length + gap_back
        seconds = relative / closing
        if seconds > g.max_pass_seconds:
            return
        change = lane_change_length(width_guess, want)
        need = want * seconds + 2.0 * change + 30.0
        if road.pass_shift(s, s + need) != width_guess or not road.clear(s, need + g.margin):
            return
        self.target = _Target(float(lead.distance), float(lead.speed))
        if self._blocked(tracks, width_guess, v, want, ahead_to=self._window()):
            self.target = None
            return
        start = s + max(0.5 * v, 3.0)
        self.move = LaneMove(start_s=start, width=width_guess, length=lane_change_length(width_guess, max(v, 0.6 * want)))
        self._held = self._stuck = 0.0
        self.reason = "pulling out to pass"


__all__ = ["PassGains", "Passer", "RouteAhead"]
