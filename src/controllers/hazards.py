"""Everything else on the road, and what to do about it: one decision each control period.

Three steps, always in this order:

  see         the road users the driver knows of (``src.sim.truth``: only what is in view, a
              reaction time late)
  understand  where each will be on the ground over the next few seconds, and where that is
              from the car's own path (``Decider._understand``)
  decide      whether any will be where the car will be when the car is there, and if so the
              least that keeps clear of it (``Decider.step``)

One question is asked of everything, whatever it is (a car, a person, a dog, a tyre): will it and
the car be in the same place at the same time?  What will not is not acted on at all: an oncoming
car that keeps to its lane never moves the line and never slows the car, however near it passes.

What a thing is matters only to how it is carried on:

  a vehicle keeping to its road   goes the way it points, round the bend its road is taking it;
                                  only a steady drift off that counts, and that for a moment
                                  ahead, not a wobble in its lane
  anything else that moves        carries on the way it is going, for a few seconds
  anything slowing                is taken to go on slowing, to a stop
  a vehicle with a stop sign or   is taken to stop at it, while it still can (one going too fast
  a red light of its own ahead    to stop is not)
  a vehicle turning               is only carried on a moment: where it ends up is not known

When something will be in the way, the cheapest thing that clears it is taken, in this order:

  1. move the line over, at the speed planned
  2. slow to pass (people and things, close by), or stop short and wait
  3. brake hard, at once
  4. swerve, when braking alone cannot stop the car in time

How much is done goes by what it is for.  Something merely close (nearer the car's side than is
comfortable at its speed, but not where the car will be) gets a little: the line eased over
within the car's own lane, the speed eased gently, both at once if need be; never a move out of
the lane, a stop or hard braking.  Only what the car would otherwise run into takes it out of
its lane (the road being clear), stops it, or brakes it hard.

Not hitting anything comes before everything else.  Where that cannot be had: people first,
then property (vehicles, and whatever is beyond the kerb), then animals, then junk in the road.

What is ahead in the car's own path and going its way is followed, not stopped for (``follow.py``);
a vehicle moving over into the path is followed from the moment it is seen to be coming.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set, Tuple

import numpy as np

from src.sim.lane_move import Nudge, nudge_length
from src.sim.truth import Known

VEHICLE, PERSON, CYCLIST, THING = 4, 5, 6, 7
_PEOPLE = (PERSON, CYCLIST)
_WHAT = {VEHICLE: "a vehicle", THING: "something in the road"}


@dataclass
class Users:
    """Road users ahead, from the car's path (see ``LeadFinder.users``).

    ``ahead`` is how far along the path each one's middle is from the front of the car and
    ``beside`` how far left of the path; ``along`` and ``across`` half its size along the path
    and across it; ``speed`` and ``cross`` its velocity along the path and to the left of it;
    ``accel`` how fast it is gaining speed (losing it, negative) [m/s^2].
    """

    uid: np.ndarray
    kind: np.ndarray
    ahead: np.ndarray
    beside: np.ndarray
    along: np.ndarray
    across: np.ndarray
    speed: np.ndarray
    cross: np.ndarray
    accel: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.accel is None:
            self.accel = np.zeros(len(self.uid))


class Path:
    """The road's own line ahead of the car, as the car sees it.

    ``points`` are ``(ahead, left)`` of the front of the car, about a metre apart, and
    ``normal`` the line's left-pointing normal at each, in the same frame.  ``place`` says
    where anything on the ground is from the line: how far along it from the front of the
    car, how far left of it, and which way the line runs there.
    """

    def __init__(self, points: np.ndarray, normal: np.ndarray) -> None:
        self.points = np.asarray(points, dtype=float).reshape(-1, 2)
        self.normal = np.asarray(normal, dtype=float).reshape(-1, 2)
        self.tangent = np.column_stack([self.normal[:, 1], -self.normal[:, 0]])
        #: The line's heading at each point, less the car's (as ``Known.heading`` is reckoned).
        self.heading = np.arctan2(-self.tangent[:, 1], self.tangent[:, 0])
        gaps = np.hypot(*np.diff(self.points, axis=0).T) if len(self.points) > 1 else np.zeros(0)
        self.along = np.concatenate([[0.0], np.cumsum(gaps)])
        self.along = self.along - float(self.place(np.zeros(1), np.zeros(1))[0][0])

    @classmethod
    def straight(cls, length: float = 260.0, behind: float = 10.0) -> "Path":
        ahead = np.arange(-behind, length + 1e-9, 1.0)
        return cls(np.column_stack([ahead, np.zeros(len(ahead))]), np.tile([0.0, 1.0], (len(ahead), 1)))

    def place(self, ahead, left) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = np.shape(ahead)
        p = np.column_stack([np.ravel(ahead), np.ravel(left)])
        d = p[:, None, :] - self.points[None, :, :]
        j = np.argmin(np.einsum("nmk,nmk->nm", d, d), axis=1)
        rel = p - self.points[j]
        along = getattr(self, "along", np.zeros(len(self.points)))[j] + np.einsum("nk,nk->n", rel, self.tangent[j])
        beside = np.einsum("nk,nk->n", rel, self.normal[j])
        return along.reshape(shape), beside.reshape(shape), self.heading[j].reshape(shape)


@dataclass
class Gains:
    """How the car keeps clear.

    Looking ahead:
      horizon / tick: how far ahead in time everything is carried on, and in what steps [s]
      reach: how far ahead anything is considered [m]
    How others are carried on:
      keeps_lane: a vehicle moving sideways slower than this share of its speed the way it
        points is keeping to its road
      drift / drift_for: such a vehicle counts as moving over only when it is moving sideways
        faster than this [m/s], and is carried sideways for this long [s]
      turns_for: how long it is taken to go on round the bend its road is taking it [s]
      people_for: how long anything that is not a vehicle is carried on the way it is going [s]
      stops_at / line_reach: a vehicle with a stop line of its own ahead is taken to stop at
        it if that takes no more braking than this [m/s^2]; lines further on than the reach
        are not looked for [m]
      same_road: a vehicle pointing within this (the sine of the angle) of the way the path
        runs where it is, is on the car's own road
      along_road: someone moving within this (the sine of the angle) of the way the path
        runs where they are, is going along the road, and follows it round its bends
      gathers_for: how long anything speeding up is taken to go on doing so [s]
      before / after: the car does not pass less than this long before something moving across
        gets there, or after it has gone [s]
    Room kept:
      margin: air between the car and a vehicle it passes [m]
      slow / slow_margin: air kept from things in the road, by the speed the car passes at
      people_speed / people_margin: the same from people and cyclists, over their own speed
      fore: how near in front of or behind something still counts as being where it is [m]
    Moving the line:
      max_own / max_cross: furthest it goes towards the car's own side of the road, and towards
        the middle [m]
      step: spacing of the places tried for it [m]
      lat_accel: sideways acceleration the move peaks at [m/s^2]
      clear: how far past something the line holds before easing back [m]
      switch / cross_cost: what going round on the other side from before costs, and each metre
        towards the middle [m of move]
      replan: a change of place worth laying the line again for [m]
      kerb_margin: air kept between the car's side and a kerb [m]
    Speed:
      gap: how far short of something the front of the car stops [m]
      pull_away: acceleration taken for the car's own progress when slow [m/s^2]
      plan_decel: braking it takes for a bend or a limit ahead [m/s^2]
      pass_decel: firmest braking taken to give way to what is crossing [m/s^2]
      ease_decel: firmest braking to be down to passing speed for something merely close [m/s^2]
      in_lane: furthest the line moves for something merely close: the car stays in its lane [m]
      emergency: braking needed above which the brakes go on at once, not through the plan [m/s^2]
      max_brake / sure_brake: hardest braking, and the share of it relied on when judging
        whether the car can still stop at all
    Swerving (only when it cannot stop):
      swerve_reach / swerve_lat_accel / swerve_margin: how far, how sharply, with how little air
    Steadiness:
      settle: how long something must seem in the way before the car acts, unless urgent [s]
      hold: how long it keeps waiting after the way last seemed blocked [s]
      cut_in: how soon a vehicle must be coming into the path to be followed already [s]
    """

    car_half: float = 0.92
    car_len: float = 4.6
    horizon: float = 5.0
    tick: float = 0.25
    reach: float = 160.0
    keeps_lane: float = 0.25
    drift: float = 0.6
    drift_for: float = 1.5
    turns_for: float = 2.0
    same_road: float = 0.26
    along_road: float = 0.34
    people_for: float = 3.0
    stops_at: float = 3.5
    line_reach: float = 60.0
    gathers_for: float = 2.0
    before: float = 1.5
    after: float = 1.0
    margin: float = 0.25
    slow: Tuple[float, ...] = (3.0, 6.0)
    slow_margin: Tuple[float, ...] = (0.3, 0.5)
    people_speed: Tuple[float, ...] = (2.5, 6.0, 10.0, 20.0)
    people_margin: Tuple[float, ...] = (0.4, 0.7, 1.0, 1.6)
    fore: float = 1.0
    max_own: float = 1.8
    max_cross: float = 1.6
    step: float = 0.2
    lat_accel: float = 1.0
    clear: float = 6.0
    switch: float = 1.0
    cross_cost: float = 0.3
    replan: float = 0.3
    kerb_margin: float = 0.3
    gap: float = 3.0
    pull_away: float = 1.5
    plan_decel: float = 2.0
    pass_decel: float = 2.5
    ease_decel: float = 1.2
    in_lane: float = 0.5
    emergency: float = 3.5
    max_brake: float = 8.0
    sure_brake: float = 0.85
    swerve_reach: float = 2.6
    swerve_lat_accel: float = 8.0
    swerve_margin: float = 0.2
    settle: float = 0.5
    hold: float = 1.0
    cut_in: float = 2.0


@dataclass
class Decision:
    """What the car does this control period.

    ``nudge`` is the line eased over (None: the road's own line); ``stops`` where the front of
    the car should stop, metres ahead, by whom it is for; ``cap`` an acceleration not to be
    exceeded (None: the speed plan stands); ``joining`` a vehicle coming into the path, as
    ``(metres ahead, its speed along the path, its kind)``.
    """

    nudge: Optional[Nudge] = None
    stops: Optional[Dict[int, float]] = None
    cap: Optional[float] = None
    joining: Optional[Tuple[float, float, int]] = None


@dataclass
class _Scene:
    """Those that could matter, carried on over the horizon (rows: who; columns: time steps)."""

    idx: np.ndarray            # which of the users each row is
    a_lo: np.ndarray           # along the path, from the front of the car now: near and far end
    a_hi: np.ndarray
    b_lo: np.ndarray           # across it, from the road's own line: right and left side
    b_hi: np.ndarray
    bare_lo: np.ndarray        # the same, without the room in time given to what is crossing
    bare_hi: np.ndarray
    uid: np.ndarray
    kind: np.ndarray
    speed: np.ndarray          # how fast each is going along the path now
    middle: np.ndarray         # where its middle is along the path at each time (one more column)
    half: np.ndarray           # half its length along the path, at each time
    with_us: np.ndarray        # going the car's way: followed or passed, never stopped for
    mine: np.ndarray           # in the car's own path and going its way: the one followed
    crossing: np.ndarray       # moving across the road: waited for, not gone round
    margin: np.ndarray         # air wanted from each at the car's present speed
    least: np.ndarray          # and the least it may be passed with at all, slowly
    ego: np.ndarray            # how far the front of the car will have gone at each time
    pace: np.ndarray           # how fast the car will be going when it comes level with each
    athwart: np.ndarray        # a vehicle on the move that is not following the car's road


class Decider:
    """Decides, once a control period, what the car does about everything else on the road."""

    def __init__(self, gains: Optional[Gains] = None) -> None:
        self.gains = gains or Gains()
        self._t = np.arange(0.0, self.gains.horizon + 1e-9, self.gains.tick)
        # ...and on a little, for where whatever is crossing will be a moment after.
        self._long = np.arange(0.0, self.gains.horizon + self.gains.before + 1e-9, self.gains.tick)
        self.reset()

    def reset(self) -> None:
        self.nudge: Optional[Nudge] = None
        self.reason = ""
        self.cannot_stop = False
        #: How many of the road users in view were carried on at the last step (the rest could not matter).
        self.weighed = 0
        self._side = 0.0
        self._why = ""                                       # why the line is where it is
        self._clock = 0.0
        self._trouble = 0.0                                  # how long the way has seemed blocked
        self._idle = 0.0                                     # how long the line has been over for nothing
        self._held: Dict[int, Tuple[float, float]] = {}      # who is waited for: (station of the stop, until)
        self._pace: Optional[Tuple[np.ndarray, np.ndarray]] = None   # the speed planned, by distance ahead

    def _speed_at(self, v: float, ahead) -> np.ndarray:
        """The speed the car will be doing each distance ahead (its own now, with no plan to go by)."""
        if self._pace is None:
            return np.full(np.shape(ahead), max(v, 0.0))
        return np.interp(ahead, *self._pace)

    # ------------------------------------------------------------------ carrying things on
    def _travel(self, v: float, want: float, limit: float, brake: Optional[float] = None,
                pace: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        """How far the front of the car goes by each time: at the speed planned, or braking.

        ``pace`` is the speed the road itself allows at each distance ahead (its limit, its
        bends): the car slows for those in good time whatever else is about, so that is the
        speed it meets things at, and when.
        """
        t, v = self._t, max(v, 0.0)
        if brake is None and pace is not None and len(pace[0]) > 1:
            g = self.gains
            d = np.asarray(pace[0], dtype=float)
            sq = np.minimum(np.asarray(pace[1], dtype=float), max(want, 1.0)) ** 2
            # Slowing in time for each slower place ahead; gathering speed from the car's own.
            sq = np.minimum.accumulate((sq + 2.0 * g.plan_decel * d)[::-1])[::-1] - 2.0 * g.plan_decel * d
            sq[0] = min(sq[0], v * v) if v * v < sq[0] else sq[0]
            sq = np.minimum.accumulate(sq - 2.0 * g.pull_away * d) + 2.0 * g.pull_away * d
            speed = np.sqrt(np.maximum(sq, 0.0))
            took = np.concatenate([[0.0], np.cumsum(np.diff(d) / np.maximum(0.5 * (speed[:-1] + speed[1:]), 0.05))])
            gone = np.where(t <= took[-1], np.interp(t, took, d), d[-1] + speed[-1] * (t - took[-1]))
            self._pace = (d, speed)
            return np.minimum(gone, max(limit, 0.0))
        if brake is None:
            a = self.gains.pull_away
            up = np.minimum(t, (max(v, want, 1.0) - v) / a)
            gone = v * t + a * (up * t - 0.5 * up * up)
        else:
            on = np.minimum(t, v / max(brake, 1e-3))
            gone = v * on - 0.5 * brake * on * on
        return np.minimum(gone, max(limit, 0.0))

    def _understand(self, k: Known, path: Path, s: float, v: float, want: float, limit: float,
                    lines: Optional[np.ndarray] = None,
                    pace: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                    kerb: Optional[Callable[[float, float], float]] = None, side: float = -1.0) -> Optional[_Scene]:
        g = self.gains
        self._pace = None
        ego = self._travel(v, want, limit, pace=pace)
        going = np.hypot(k.speed, k.cross)
        # Out of it before anything is carried on: too far off to be met inside the horizon...
        idx = np.flatnonzero(np.hypot(k.centre_ahead, k.centre_left) - k.half_len
                             < np.minimum(g.reach, (max(v, want) + going) * g.horizon + 15.0))
        if idx.size == 0:
            return None
        # ...behind, or too far to the side to get near the widest the car could go.
        a0, b0, _ = path.place(k.centre_ahead[idx], k.centre_left[idx])
        wide = g.car_half + g.swerve_reach + 1.2
        idx = idx[(a0 + k.half_len[idx] > -g.car_len) & (np.abs(b0) - k.half_len[idx] - going[idx] * g.horizon < wide)]
        if idx.size == 0:
            return None
        kind, going = k.kind[idx], going[idx]
        speed, cross, heading = k.speed[idx], k.cross[idx], k.heading[idx]
        vehicle = kind == VEHICLE
        t, tick = self._long, g.tick
        v0 = going[:, None]
        # Anything may be slowing to a stop; only a vehicle is taken to go on gathering speed.
        accel = np.clip(k.accel[idx], -g.max_brake, np.where(vehicle, 3.0, 0.0))
        accel = np.where((np.abs(accel) < 0.5) | (going < 0.3), 0.0, accel)[:, None]
        on = np.minimum(t[None, :], np.where(accel < 0.0, v0 / np.maximum(-accel, 1e-6), np.inf))
        up = np.minimum(t[None, :], g.gathers_for)
        gone = np.where(accel < 0.0, v0 * on + 0.5 * accel * on * on,
                        v0 * t[None, :] + accel * (up * t[None, :] - 0.5 * up * up))
        gone = np.where(v0 > 0.3, gone, 0.0)                              # how far each has gone by each time
        # People and loose things change their minds: carried on only so far, then taken to stay there.
        gone = np.minimum(gone, np.where(vehicle, np.inf, going * g.people_for)[:, None])
        if lines is not None and len(lines):
            # A vehicle with a stop line of its own ahead (a sign, a light not green) stops at
            # it, if it still can: its nose short of the line, in the line's lane, facing it.
            fa, fl = np.cos(heading), -np.sin(heading)
            da = lines[None, :, 0] - (k.centre_ahead[idx] + fa * k.half_len[idx])[:, None]
            dl = lines[None, :, 1] - (k.centre_left[idx] + fl * k.half_len[idx])[:, None]
            to_line = da * lines[None, :, 2] + dl * lines[None, :, 3]
            beside = np.abs(dl * lines[None, :, 2] - da * lines[None, :, 3])
            facing = fa[:, None] * lines[None, :, 2] + fl[:, None] * lines[None, :, 3] > 0.7
            its = facing & (beside < 2.5) & (to_line > -1.0) & (to_line < g.line_reach) & vehicle[:, None]
            room = np.where(its, np.maximum(to_line, 0.0), np.inf).min(axis=1)
            can = going * going < 2.0 * g.stops_at * np.maximum(room, 0.5)
            gone = np.minimum(gone, np.where(can, room, np.inf)[:, None])
        # A vehicle keeping to its road goes the way it points, round the bend the road is
        # taking it; whatever else moves carries on the way it is going.
        fwd = speed * np.cos(heading) - cross * np.sin(heading)           # its speed the way it points
        drift = speed * np.sin(heading) + cross * np.cos(heading)         # and to the left of that
        road = vehicle & (np.abs(fwd) > 2.0) & (np.abs(drift) < g.keeps_lane * np.abs(fwd))
        mid = 0.5 * (t[:-1] + t[1:])
        way = heading[:, None] + np.where(road, k.turn[idx], 0.0)[:, None] * np.minimum(mid, g.turns_for)[None, :]
        step = np.diff(gone, axis=1) / np.maximum(v0, 1e-3)
        along_road = np.where(road, fwd, 0.0)[:, None] * step
        freely = np.where(road, 0.0, 1.0)[:, None] * step
        zero = np.zeros((len(idx), 1))
        counted = np.where(road & (np.abs(drift) > g.drift), drift, 0.0)[:, None] * np.minimum(
            gone / np.maximum(v0, 1e-3), g.drift_for)                     # a steady drift, for a moment ahead
        x = (k.centre_ahead[idx][:, None] + counted * np.sin(heading)[:, None]
             + np.hstack([zero, np.cumsum(along_road * np.cos(way) + freely * speed[:, None], axis=1)]))
        y = (k.centre_left[idx][:, None] + counted * np.cos(heading)[:, None]
             + np.hstack([zero, np.cumsum(-along_road * np.sin(way) + freely * cross[:, None], axis=1)]))
        # Where that is from the car's path, and how much of the path each takes up.
        a, b, line = path.place(x, y)
        turned = np.hstack([heading[:, None], way]) - line
        # One keeping to the car's own road (pointing along the path, either way) stays as far
        # from the path as it is, however the road bends: it is following the same road.
        # (One too slow to tell which way it is going, but pointing along the road, likewise.)
        ours = vehicle & (road | (going < 2.0)) & (np.abs(np.sin(turned[:, 0])) < g.same_road)
        if ours.any():
            way_on = np.cos(turned[ours, 0])[:, None]
            secs = gone[ours] / np.maximum(v0[ours], 1e-3)
            a[ours] = a[ours, :1] + fwd[ours][:, None] * way_on * secs
            b[ours] = b[ours, :1] + counted[ours] * way_on
            # ...square to it: in its lane it is as wide as it is, however the path turns beside it.
            turned[ours] = np.where(np.cos(turned[ours, :1]) < 0.0, np.pi, 0.0)
        # Someone walking or riding along the road keeps to it as well, round its bends (the
        # sidewalk and the shoulder bend with it), as far from it as they are: carried on in a
        # straight line they would seem to walk into the lane.  One who turns into the road
        # is no longer going along it.
        # (Which way they face says it; where their feet take them from step to step wanders.)
        bearing = heading - line[:, 0]
        beside = ~vehicle & (going > 0.3) & (np.abs(np.sin(bearing)) < g.along_road)
        if beside.any():
            secs = gone[beside] / np.maximum(v0[beside], 1e-3)
            a[beside] = a[beside, :1] + (going[beside] * np.cos(bearing[beside]))[:, None] * secs
            b[beside] = b[beside, :1]
        along = k.half_len[idx][:, None] * np.abs(np.cos(turned)) + k.half_wid[idx][:, None] * np.abs(np.sin(turned))
        across = k.half_len[idx][:, None] * np.abs(np.sin(turned)) + k.half_wid[idx][:, None] * np.abs(np.cos(turned))
        n = len(self._t)
        swing = np.ptp(b[:, :n], axis=1)
        gained = a[:, n - 1] - a[:, 0]
        speed_along = (a[:, 1] - a[:, 0]) / tick
        # Going the car's way (or standing): more along the path than across it, and not towards the car.
        # A vehicle on the move that does not point along the path is going across it, wherever
        # that takes it along the path meanwhile (turning through a junction, say).
        athwart = vehicle & (going > 0.5) & (np.abs(np.sin(turned[:, 0])) >= g.same_road)
        with_us = np.where(vehicle, ~athwart & (speed_along >= -1.0) & (swing < np.maximum(1.5, 0.5 * np.abs(gained))),
                           (kind != THING) & (speed_along > 2.0) & (swing < 2.5))
        # Moving across the path: waited for, never gone round.  Only what keeps its place
        # across the road (standing, or going along it either way) can be gone round.
        crossing = ~with_us & np.where(vehicle, athwart | ((swing > 1.0) & (swing > 0.5 * np.abs(gained))), swing > 1.0)
        laid = self._laid(s, a[:, 0])
        mine = with_us & (np.abs(b[:, 0] - laid) - across[:, 0] < g.car_half + 0.33)
        # Not just in front of something moving across, nor just behind it: where it will
        # be a moment later, and where it was a moment before, are its as well.
        fore, aft = int(round(g.before / tick)), int(round(g.after / tick))
        cols = np.arange(n)
        later = np.where(crossing[:, None], b[:, cols + fore], b[:, :n])
        sooner = np.where(crossing[:, None], b[:, np.maximum(cols - aft, 0)], b[:, :n])
        a, b, along, across = a[:, :n], b[:, :n], along[:, :n], across[:, :n]
        b_lo, b_hi = np.minimum(np.minimum(b, later), sooner) - across, np.maximum(np.maximum(b, later), sooner) + across
        bare_lo, bare_hi = b - across, b + across
        people = np.isin(kind, _PEOPLE)
        # Air is wanted by the speed the car will be doing when it comes level with each,
        # not the speed it is doing now, a corner or a stop sign short of them.
        level = (a - along)[:, :-1] - g.fore < ego[None, 1:]
        when = np.where(level.any(axis=1), np.argmax(level, axis=1), n - 2)
        pace_there = self._speed_at(v, ego[when])
        passing = np.maximum(pace_there - np.maximum(speed_along, 0.0), 0.0)
        margin = np.where(vehicle, g.margin, np.where(people, np.interp(passing, g.people_speed, g.people_margin),
                                                      np.interp(passing, g.slow, g.slow_margin)))
        least = np.where(vehicle, g.margin, np.where(people, g.people_margin[0], g.slow_margin[0]))
        if kerb is not None:
            # Someone going along the road beyond its kerb is on the sidewalk: the kerb is what
            # keeps the car from them, and the car keeps to its lane as it passes.  (One who
            # turns towards the road is no longer going along it, and is carried on into it.)
            for i in np.flatnonzero(beside):
                room = kerb(s + float(a[i, 0]) - 3.0, s + float(a[i, 0]) + 3.0)
                if math.isfinite(room) and side * float(b[i, 0]) > room:
                    margin[i] = least[i]
        self.weighed = int(idx.size)
        a_lo = np.minimum((a - along)[:, :-1], (a - along)[:, 1:]) - g.fore
        a_hi = np.maximum((a + along)[:, :-1], (a + along)[:, 1:]) + g.fore
        # Where a turning vehicle ends up is not known: it is carried on only a moment.
        unsure = (road & ~ours & (np.abs(k.turn[idx]) > 0.05))[:, None] & (self._t[None, :-1] >= g.turns_for)
        a_lo, a_hi = np.where(unsure, np.inf, a_lo), np.where(unsure, -np.inf, a_hi)
        return _Scene(idx=idx, uid=k.uid[idx], kind=kind, speed=speed_along, a_lo=a_lo, a_hi=a_hi,
                      b_lo=np.minimum(b_lo[:, :-1], b_lo[:, 1:]), b_hi=np.maximum(b_hi[:, :-1], b_hi[:, 1:]),
                      bare_lo=np.minimum(bare_lo[:, :-1], bare_lo[:, 1:]),
                      bare_hi=np.maximum(bare_hi[:, :-1], bare_hi[:, 1:]),
                      middle=a, half=along, with_us=with_us, mine=mine, crossing=crossing, margin=margin,
                      least=least, ego=ego, pace=pace_there, athwart=athwart)

    def _meets(self, sc: _Scene, ego: np.ndarray, line: bool) -> np.ndarray:
        """When the car and each are level with one another (who, time step).

        On the road's own line whatever goes the car's way is left to be followed; anywhere
        else the line must also keep off those of them it could come alongside.
        """
        g = self.gains
        level = (sc.a_lo < ego[None, 1:]) & (sc.a_hi > ego[None, :-1] - g.car_len)
        if line:
            return level & ~sc.with_us[:, None]
        near = sc.a_lo[:, :1] < max(float(ego[-1]), 10.0)
        return np.where(sc.with_us[:, None], near & ~sc.mine[:, None], level)

    def _air(self, sc: _Scene, meets: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Least air between the car and each while level with it, the car's middle at ``d`` over time.

        ``d`` is ``(times,)`` or ``(places, times)``; returns the air ``(.., who)`` (inf for
        whoever it is never level with) and the first time step it is level and too near.
        """
        half = self.gains.car_half
        d_lo = np.minimum(d[..., :-1], d[..., 1:]) - half
        d_hi = np.maximum(d[..., :-1], d[..., 1:]) + half
        gap = np.maximum(sc.b_lo - d_hi[..., None, :], d_lo[..., None, :] - sc.b_hi)
        gap = np.where(meets, gap, np.inf)
        return gap.min(axis=-1), np.argmax(gap < sc.margin[:, None], axis=-1)

    # ------------------------------------------------------------------ deciding
    def step(self, known: Optional[Known], path: Optional[Path], s: float, v: float, want: float, side: float,
             dt: float, kerb: Optional[Callable[[float, float], float]] = None,
             stop_ahead: float = math.inf, line_ahead: float = math.inf,
             lines: Optional[np.ndarray] = None,
             pace: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Decision:
        """One control period.

        ``known`` are the road users the driver knows of, about the car (``src.sim.truth``),
        and ``path`` the road's own line ahead of it (not as this has eased it over).  The
        car is at station ``s`` doing ``v``, and would do ``want``.  ``side`` is -1 where
        traffic keeps right.  ``kerb(s0, s1)`` is the least room
        from the road's line to a kerb on the car's own side over a stretch.  ``stop_ahead`` is
        how far on the plan stops the car anyway (a stop sign, a red light): nothing beyond it
        is the car's to meet yet.  ``line_ahead`` is how far on the next stop line is, whatever
        it shows (nothing, while the car still stands at one): the place to wait for whatever is
        crossing beyond it.  ``lines`` are the stop lines others must stop at now (stop signs,
        lights not green), about the car as ``(ahead, left, the way each faces)``.  ``pace`` is
        the speed the road itself allows ahead, as ``(metres ahead, speed)``: its limit and bends.
        """
        g = self.gains
        self._clock += dt
        self.cannot_stop, self.weighed = False, 0
        if self.nudge is not None and self.nudge.done(s):
            self.nudge, self._side, self._why = None, 0.0, ""
        self.reason = self._why if self.nudge is not None else ""
        sc = None if known is None or path is None or not len(known.uid) else self._understand(
            known, path, s, v, want, stop_ahead, lines, pace, kerb, side)
        if sc is None:
            self._trouble = 0.0
            self._release(None, None, s, v, dt)
            return Decision(self.nudge, self._steady({}, set(), s))
        on_line = self._meets(sc, sc.ego, line=True)
        self._release(sc, on_line, s, v, dt)
        laid = self._laid(s, sc.ego)
        air, first = self._air(sc, on_line, laid)
        joining = self._joining(sc, laid)
        clash = air < sc.margin
        if not clash.any():
            self._trouble = 0.0
            return Decision(self.nudge, self._steady({}, set(), s), joining=joining)
        self._trouble += dt
        settled = self._trouble >= g.settle - 1e-9 or self.nudge is not None or bool(self._held)
        # 1. Move the line over, for what is not itself moving across the road.  How far goes
        # by what it is for: for something merely close, a little, within the car's own lane;
        # out of the lane only for what the car would otherwise run into.
        if (clash & ~sc.crossing).any() and settled:
            room = self._room(sc, clash & ~sc.crossing, first)
            bare, _ = self._air(sc, on_line, np.zeros(len(sc.ego)))
            in_the_way = (~sc.crossing & (bare < sc.least)).any()
            target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room,
                                     within=None if in_the_way else g.in_lane)
            if target is None and (clash & ~sc.crossing & (sc.speed < -1.0)).any():
                # Coming at the car, and no clearing it: as far over as the road allows, while it stops.
                target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room, most=True)
            if target is not None:
                self._aim(sc, clash & ~sc.crossing, s, v, target, float(laid[0]), room)
                laid = self._laid(s, sc.ego)
                air, first = self._air(sc, on_line, laid)
                clash = air < sc.margin
        if self.nudge is not None and clash.any():
            # Moved over, and now in the way of something the road's own line is clear of (an
            # oncoming car that was out of sight when the line was laid): the move is given up.
            # Back in its lane the car slows for what it was going round instead.
            bare = np.zeros(len(sc.ego))
            air0, first0 = self._air(sc, on_line, bare)
            if (clash & (air0 >= sc.margin)).any():
                here = float(self.nudge.sample(s)[0])
                length = float(self._length(-here, v, self._room(sc, clash & (air0 >= sc.margin), first), False))
                self.nudge = Nudge(start_s=s, start_offset=here, offset=0.0, length=length, back_s=s + length,
                                   back_length=6.0)
                self._why = self.reason = "back into lane for oncoming traffic"
                part = np.clip(sc.ego / max(length, 1e-6), 0.0, 1.0)
                laid = here * (1.0 - part * part * (3.0 - 2.0 * part))
                air, first = self._air(sc, on_line, laid)
                # What is still in the way once back: only what the road's own line meets.
                clash = (air < sc.margin) & (air0 < sc.margin)
                air, first = np.where(clash, air0, air), np.where(clash, first0, first)
        # 2, 3. Slow to pass, or stop short; at once if it is urgent.
        stops: Dict[int, float] = {}
        urgent: Set[int] = set()
        cap: Optional[float] = None
        worst = 0.0
        for i in np.flatnonzero(clash):
            k = int(first[i])
            near = float(sc.a_lo[i, k]) + g.fore
            if near < -0.5:
                continue                                    # beside or behind the front of the car
            who, kind = int(sc.uid[i]), int(sc.kind[i])
            if air[i] >= sc.least[i]:
                # Room to go by, but not at this speed.
                table = (g.people_margin, g.people_speed) if kind in _PEOPLE else (g.slow_margin, g.slow)
                by = float(np.interp(air[i], *table)) + max(float(sc.speed[i]), 0.0)
                if max(v, float(sc.pace[i])) > by:
                    ask = -min((v * v - by * by) / (2.0 * max(near - g.gap, 1.0)), g.ease_decel)
                    if cap is None or ask < cap:
                        cap = ask
                    if not self.reason:
                        self.reason = "slowing to pass " + ("someone" if kind in _PEOPLE else "something in the road")
                continue
            stop = max(near - g.gap, 0.0)
            if sc.crossing[i]:
                # Waited for at the stop line, not out in the junction.
                if 0.0 <= line_ahead < near:
                    stop = min(stop, line_ahead)
            needed = v * v / (2.0 * max(stop, 0.3))
            if sc.crossing[i] and needed > g.pass_decel and not self._touches(sc, i, on_line[i], laid):
                # Only too close in time for manners, and too near to give way to gently: the
                # car goes on ahead of it.  Hard braking is for what it would otherwise hit.
                continue
            stops[who] = stop
            if needed > worst or not self.reason:
                worst = max(worst, needed)
                verb = "braking hard for " if needed > g.emergency else (
                    "giving way to " if sc.crossing[i] else "stopping for ")
                self.reason = verb + _WHAT.get(kind, "someone in the road")
            if needed > g.emergency:
                urgent.add(who)
                ask = -min(needed * 1.15, g.max_brake)
                cap = ask if cap is None else min(cap, ask)
            if v * v / (2.0 * max(near - 0.5, 0.1)) > g.sure_brake * g.max_brake:
                self.cannot_stop = True
        # 4. Swerve, when the brakes alone will not do it.
        if self.cannot_stop:
            braking = self._travel(v, want, stop_ahead, brake=g.sure_brake * g.max_brake)
            room = self._room(sc, clash, first)
            here = float(self._laid(s, sc.ego[:1])[0])
            target = self._way_round(sc, braking, here, side, s, v, kerb, room, swerve=True)
            if target is not None:
                self._aim(sc, clash, s, v, target, here, room, swerve=True)
        if not settled and not urgent:
            stops, cap = {}, None
        return Decision(self.nudge, self._steady(stops, urgent, s), cap, joining)

    def _release(self, sc: Optional[_Scene], on_line: Optional[np.ndarray], s: float, v: float, dt: float) -> None:
        """Bring the line back as soon as what it was moved for is no longer there to go round.

        Otherwise it is held to the place it was first laid to, however things have gone since:
        the car left standing out of its lane, facing whoever it made room for.
        """
        if self.nudge is None or s >= self.nudge.back_s:
            self._idle = 0.0
            return
        needed = False
        if sc is not None:
            air, _ = self._air(sc, on_line, np.zeros(len(sc.ego)))
            needed = bool(((air < sc.margin) & ~sc.crossing).any())
        self._idle = 0.0 if needed else self._idle + dt
        if self._idle >= self.gains.hold:
            here = float(self.nudge.sample(s)[0])
            length = nudge_length(here, v, self.gains.lat_accel)
            self.nudge = Nudge(start_s=s, start_offset=here, offset=0.0, length=length, back_s=s + length, back_length=6.0)
            self._idle = 0.0

    def _touches(self, sc: _Scene, i: int, meets: np.ndarray, d: np.ndarray) -> bool:
        """Whether the car and ``i`` would truly be in the same place, with no room in time given."""
        half = self.gains.car_half
        d_lo, d_hi = np.minimum(d[:-1], d[1:]) - half, np.maximum(d[:-1], d[1:]) + half
        gap = np.maximum(sc.bare_lo[i] - d_hi, d_lo - sc.bare_hi[i])
        return bool(np.any(meets & (gap < sc.least[i])))

    def _joining(self, sc: _Scene, laid: np.ndarray) -> Optional[Tuple[float, float, int]]:
        """The nearest vehicle going the car's way that is coming over into its path."""
        g = self.gains
        soon = (self._t[1:] <= g.cut_in)[None, :]
        coming = sc.with_us & ~sc.mine & (sc.a_lo[:, 0] + g.fore > 0.0) & (sc.kind == VEHICLE)
        if not coming.any():
            return None
        air, _ = self._air(sc, coming[:, None] & soon, laid)
        into = np.flatnonzero(air < 0.1)
        if into.size == 0:
            return None
        i = int(into[np.argmin(sc.a_lo[into, 0])])
        return float(sc.a_lo[i, 0] + g.fore), float(sc.speed[i]), int(sc.kind[i])

    def _room(self, sc: _Scene, whom: np.ndarray, first: np.ndarray) -> float:
        """How far on the nearest of ``whom`` is when the car first comes level with it [m]."""
        rows = np.flatnonzero(whom)
        return max(float(np.min(sc.a_lo[rows, first[rows]])) + self.gains.fore, 0.0) if rows.size else math.inf

    def _length(self, change, v: float, room: float, swerve: bool):
        """Road taken to ease the line over by ``change``: calmly, or as firmly as it may if they are close."""
        g = self.gains
        lat, least = (g.swerve_lat_accel, 2.0) if swerve else (g.lat_accel, 6.0)
        length = np.maximum(least, max(v, 0.0) * np.sqrt(5.77 * np.abs(change) / lat))
        if swerve:
            return length
        firm = np.maximum(least, max(v, 0.0) * np.sqrt(5.77 * np.abs(change) / (2.0 * lat)))
        return np.where(room < length, np.maximum(room, firm), length)

    def _way_round(self, sc: _Scene, ego: np.ndarray, here: float, side: float, s: float, v: float, kerb,
                   room: float, swerve: bool = False, most: bool = False,
                   within: Optional[float] = None) -> Optional[float]:
        """Where to put the line to clear everything, or None if nowhere does.

        ``within`` keeps it that near the road's own line (the car in its lane), and then the
        place that gives the most room is taken even if it is not all the room wanted: the
        rest is made up by slowing.

        The least far over that fits; towards the middle costs a little more, and the other
        side from before more still.  A swerve takes open road if there is any, and failing
        that what does least harm: people before property before junk.
        """
        g = self.gains
        own, cross = (g.swerve_reach, g.swerve_reach) if swerve else (g.max_own, g.max_cross)
        on_road = math.inf                 # how far towards its own side keeps the car off the kerb
        if kerb is not None:
            ahead = max(float(ego[-1]), 30.0) + nudge_length(g.max_own, v, g.lat_accel)
            on_road = max(kerb(s, s + ahead) - g.car_half - g.kerb_margin, 0.0)
        if swerve:
            # Only as far over as the car can get before it is there.
            reachable = g.swerve_lat_accel * (room / max(v, 1.0)) ** 2 / 5.77
            own, cross = min(own, reachable), min(cross, reachable)
        else:
            # Not up onto the sidewalk, from here until back in line.
            own = min(own, on_road)
            if (sc.athwart & (sc.middle[:, 0] + sc.half[:, 0] > 0.0)).any():
                # Nor out towards the other lane while a vehicle ahead is turning or crossing:
                # where it will end up is not known, and that lane is one of the places.
                cross = min(cross, max(-side * here, 0.0))
            if within is not None:
                own, cross = min(own, within), min(cross, within)
        lo, hi = sorted((side * own, -side * cross))
        places = np.arange(math.ceil(lo / g.step - 1e-9), math.floor(hi / g.step + 1e-9) + 1) * g.step
        if places.size == 0:
            return None
        # The line is laid along the road: how far over the car is follows from how far it has gone.
        part = np.clip(ego[None, :] / self._length(places - here, v, room, swerve)[:, None], 0.0, 1.0)
        d = here + (places[:, None] - here) * part * part * (3.0 - 2.0 * part)
        air, _ = self._air(sc, self._meets(sc, ego, line=False), d)
        need = np.full(len(sc.margin), g.swerve_margin) if swerve else sc.margin
        fits = (air >= need[None, :]).all(axis=1)
        if swerve or (most and not fits.any()):
            # What matters, in order: people; then property (vehicles, and what is beyond the
            # kerb: the sidewalk, signs, buildings); then, when there are any, animals; then junk
            # (cones, barrels, bins).  A place that spares the higher is taken over any that does
            # not, whatever it costs the lower; open road, and the least move, when there is any.
            short = air - need[None, :]

            def spared(which: np.ndarray) -> np.ndarray:
                return np.minimum(np.where(which[None, :], short, np.inf).min(axis=1), 0.0)

            people, vehicles = np.isin(sc.kind, _PEOPLE), sc.kind == VEHICLE
            off_road = np.maximum(side * places - on_road, 0.0)
            worth = (1e6 * spared(people) + 1e3 * np.minimum(spared(vehicles), -off_road)
                     + spared(~people & ~vehicles) - 1e-3 * np.abs(places))
            return float(places[int(np.argmax(worth))])
        if not fits.any() and within is not None:
            # No place in the lane gives all the room wanted: the one that gives most, as long
            # as it takes none from a vehicle and leaves everyone the least they may be passed with.
            vehicle = sc.kind == VEHICLE
            ok = ((air >= need[None, :]) | ~vehicle[None, :]).all(axis=1) & (air >= sc.least[None, :]).all(axis=1)
            if not ok.any():
                return None
            short = np.where(vehicle[None, :], np.inf, air - need[None, :]).min(axis=1)
            worth = np.where(ok, short - 0.05 * np.abs(places), -np.inf)
            if self.nudge is not None:
                kept = ok & (np.abs(places - self.nudge.offset) < 0.5 * g.step)
                if kept.any() and short[kept].max() > worth.max() - 0.1:
                    return float(self.nudge.offset)
            return float(places[int(np.argmax(worth))])
        if not fits.any():
            return None
        if self.nudge is not None and not swerve:
            # Committed: the way round already taken is kept while it still fits.
            kept = fits & (np.abs(places - self.nudge.offset) < 0.5 * g.step)
            if kept.any():
                return float(self.nudge.offset)
        cost = np.abs(places) + g.cross_cost * np.maximum(-side * places, 0.0)
        if self._side != 0.0 and not swerve:
            cost = cost + g.switch * (np.sign(places) * self._side < 0)
        return float(places[int(np.argmin(np.where(fits, cost, np.inf)))])

    def _laid(self, s: float, ahead: np.ndarray) -> np.ndarray:
        """How far the line has been eased over, at each distance ahead of the car."""
        return np.array([self.nudge.sample(s + float(e))[0] for e in ahead]) if self.nudge is not None \
            else np.zeros(len(ahead))

    def _aim(self, sc: _Scene, round_whom: np.ndarray, s: float, v: float, target: float,
             here: float, room: float, swerve: bool = False) -> None:
        """Lay the line over to ``target``, to hold until the car is past them all, then back."""
        g = self.gains
        ego = sc.ego
        clear_of = s
        for i in np.flatnonzero(round_whom):
            # Where the front of the car is when it is well past it (the further it has to go, the later).
            past = np.flatnonzero(ego >= sc.middle[i] + sc.half[i] + g.clear)
            clear_of = max(clear_of, s + float(ego[past[0]] if past.size else ego[-1] + g.clear))
        current = self.nudge
        if current is not None and abs(current.offset - target) < g.replan and not swerve:
            current.back_s = max(current.back_s, clear_of)       # the same place, for longer
            return
        if abs(target) < 1e-6 and current is None:
            return
        length = float(self._length(target - here, v, room, swerve))
        # Eased back at the speed the car will be doing by then: pulling away it is going faster.
        self.nudge = Nudge(start_s=s, start_offset=here, offset=target, length=length,
                           back_s=max(clear_of, s + length), back_length=nudge_length(target, max(v, float(self._speed_at(v, clear_of - s))), g.lat_accel))
        self._side = float(np.sign(target))
        kinds = sc.kind[round_whom]
        self._why = ("swerving round " + ("someone" if np.isin(kinds, _PEOPLE).any() else "something") if swerve else
                     "making room for oncoming traffic" if (kinds == VEHICLE).any() else
                     "going round someone" if np.isin(kinds, _PEOPLE).any() else
                     "going round something in the road")
        self.reason = self._why

    def _steady(self, stops: Dict[int, float], urgent: Set[int], s: float) -> Dict[int, float]:
        """Stops that do not flicker: each is kept ``hold`` after it was last wanted, where it was."""
        now, g = self._clock, self.gains
        out = dict(stops)
        for who, ahead in stops.items():
            self._held[who] = (s + ahead, now + g.hold)
        for who, (station, until) in list(self._held.items()):
            if who in out:
                continue
            if now > until or station - s < -0.5:
                del self._held[who]
            else:
                out[who] = max(station - s, 0.0)
        return out


class Turns:
    """Whose turn it is at a stop sign where every road stops, as a driver sees it.

    Whoever was already standing at their own line when the car came to rest at its line goes
    first; the car goes when they have set off and are through the junction (or gone from
    view), or have not set off after ``patience`` seconds.  Anyone setting off out of turn is
    waited for like anything else crossing the car's path.
    """

    patience = 5.0
    #: One that set off is given this long to get through before the car goes anyway [s].
    through = 8.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.at: Optional[int] = None
        self.waiting: Set[int] = set()
        self.waited = 0.0
        self.going: Dict[int, Tuple[bool, float]] = {}      # set off in turn: (been in the junction, for how long)

    @staticmethod
    def _at_line(lines: np.ndarray, x, z, fx, fz) -> np.ndarray:
        """Which junction's stop line each nose (``x``, ``z``, facing ``fx``, ``fz``) is at; -1 for none."""
        dx, dz = lines[None, :, 0] - x[:, None], lines[None, :, 1] - z[:, None]
        along = dx * lines[None, :, 2] + dz * lines[None, :, 3]
        across = np.abs(dz * lines[None, :, 2] - dx * lines[None, :, 3])
        facing = fx[:, None] * lines[None, :, 2] + fz[:, None] * lines[None, :, 3] > 0.7
        at = facing & (along > -1.5) & (along < 6.0) & (across < 2.5) & (lines[None, :, 5] > 0.5)
        return np.where(at.any(axis=1), lines[np.argmax(at, axis=1), 4], -1).astype(int)

    def step(self, lines: Optional[np.ndarray], nose: Tuple[float, float], facing: Tuple[float, float], v: float,
             uid: np.ndarray, x: np.ndarray, z: np.ndarray, yaw: np.ndarray, half_len: np.ndarray,
             speed: np.ndarray, dt: float) -> None:
        """``lines`` are the stop lines of the map (x, z, the way they face, junction, all-way);
        the rest the car's nose and the vehicles the driver knows of, on the ground."""
        if lines is None or not len(lines):
            return self.reset()
        here = int(self._at_line(lines, np.array([nose[0]]), np.array([nose[1]]),
                                 np.array([facing[0]]), np.array([facing[1]]))[0])
        if here < 0 or v > 2.0:
            return self.reset()
        fx, fz = np.sin(yaw), np.cos(yaw)
        theirs = self._at_line(lines, x + fx * half_len, z + fz * half_len, fx, fz) if len(uid) else np.zeros(0, int)
        standing = {int(w) for w in uid[(theirs == here) & (np.abs(speed) < 0.7)]} if len(uid) else set()
        if self.at != here:
            if v >= 0.7:
                return
            self.at, self.waiting, self.waited = here, standing, 0.0
            return
        self.waited += dt
        # Those whose turn it was and have set off are let through the junction first.
        mine = lines[lines[:, 4] == here, :2]
        middle = mine.mean(axis=0)
        span = float(np.hypot(*(mine - middle).T).max()) + 1.0
        seen = {int(w): j for j, w in enumerate(uid)}
        for who in self.waiting - standing:
            if who in seen:
                self.going[who] = (False, 0.0)
        for who, (entered, since) in list(self.going.items()):
            j = seen.get(who)
            inside = j is not None and math.hypot(x[j] - middle[0], z[j] - middle[1]) < span
            if j is None or since + dt > self.through or (entered and not inside):
                del self.going[who]
            else:
                self.going[who] = (entered or inside, since + dt)
        self.waiting &= standing

    @property
    def clear(self) -> bool:
        """Whether the car may go."""
        return not self.going and (not self.waiting or self.waited > self.patience)


__all__ = ["CYCLIST", "Decider", "Decision", "Gains", "PERSON", "Path", "THING", "Turns", "Users", "VEHICLE"]
