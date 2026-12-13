"""Giving way to road users who will be in the car's path: stop short of them.

Every person, cyclist or crossing vehicle the driver knows of (see
``src.sim.truth``) is carried on at the speed it has for a few seconds.  If
that takes it into the car's path while the car would be getting there, the
car plans to stop a few metres short of where it crosses; the plan shows
it on the road as a stop bar, and drops it once they are out of the way.

How hard the car brakes follows from how near they are: a comfortable stop
when there is room, harder when there is not, and, when even the plan's
hardest braking cannot be relied on to stop in time, the brakes straight away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

_VEHICLE = 4
_THING = 7
_WHAT = {_VEHICLE: "a crossing vehicle", _THING: "something in the road"}


@dataclass
class YieldGains:
    """When and how the car gives way.

      horizon: how far ahead in time each is carried on [s]
      band: half-width of the car's path, with air either side, for whoever
        may move into it [m]
      still: the same for what stands still, which the line goes round (see
        ``around.py``): stopped for only where the car does not fit past [m]
      gap: how far short of them the front of the car stops [m]
      before: the car carries on if it will be past this long before they get there [s]
      after: ...or they will be out of its path this long before it gets there [s]
      crossing: a vehicle counts only if it is crossing the path this fast [m/s],
        and heading across it (not along the road, drifting in its lane)
      following: a person or cyclist moving along the path faster than this is
        followed (see ``follow.py``), not stopped for [m/s]
      reach: how far ahead anything is considered [m]
      pull_away: acceleration taken for the car's own progress when slow [m/s^2]
      emergency: braking needed above which the car brakes at once rather than
        through the (smoothed) plan [m/s^2]
      max_brake: hardest braking asked for [m/s^2]
      sure_brake: the share of ``max_brake`` relied on when judging whether the
        car can still stop short of someone at all; if not, it may swerve
      settle: how long someone must seem to be coming into the path before the
        car gives way to them, unless it is urgent (``emergency``) [s]
      hold: how long it keeps giving way after they last seemed to be [s]
        (a person near the path's edge is in it one moment and out the next;
        the plan, and the line's colour, must not flicker with them)
    """

    horizon: float = 5.0
    band: float = 1.5
    still: float = 0.92 + 0.4
    gap: float = 3.0
    before: float = 1.5
    after: float = 1.0
    crossing: float = 1.0
    following: float = 2.0
    reach: float = 90.0
    pull_away: float = 1.5
    emergency: float = 3.5
    max_brake: float = 8.0
    sure_brake: float = 0.85
    settle: float = 0.3
    hold: float = 1.0


@dataclass
class Users:
    """Road users ahead, from the driving line (see ``LeadFinder.users``).

    ``ahead`` and ``beside`` place each one's middle, from the front of the car
    along its heading and left of the line; ``along`` and ``across`` are half
    its length along the car's heading and across it; ``speed`` and ``cross``
    its velocity along the heading and to the left.
    """

    uid: np.ndarray
    kind: np.ndarray
    ahead: np.ndarray
    beside: np.ndarray
    along: np.ndarray
    across: np.ndarray
    speed: np.ndarray
    cross: np.ndarray


class Yielder:
    """Decides whom to stop for, where, and whether to brake at once."""

    def __init__(self, gains: Optional[YieldGains] = None) -> None:
        self.gains = gains or YieldGains()
        self.reset()

    def reset(self) -> None:
        self.reason = ""
        self.cannot_stop = False
        self._clock = 0.0
        self._wanted: Dict[int, Tuple[float, float]] = {}   # who has seemed in the way: (since, last)
        self._held: Dict[int, Tuple[float, float]] = {}  # who is given way to: (station of the stop, until)

    def _arrival(self, dist: np.ndarray, v: float, want: float) -> np.ndarray:
        """When the car would reach ``dist`` ahead at its speed, pulling away if slow [s]."""
        a = self.gains.pull_away
        top = max(v, want, 1.0)
        v = max(v, 0.0)
        # Accelerate from v to top, then hold it.
        t_up = (top - v) / a
        d_up = v * t_up + 0.5 * a * t_up * t_up
        t_short = (-v + np.sqrt(v * v + 2.0 * a * np.maximum(dist, 0.0))) / a
        return np.where(dist <= d_up, t_short, t_up + (dist - d_up) / top)

    def step(self, users: Optional[Users], v: float, want: float, s: Optional[float] = None,
             dt: float = 0.1) -> Tuple[Dict[int, float], Optional[float]]:
        """Stops for this control period and any immediate braking.

        Returns ``{who: metres ahead the front of the car should stop}`` and an
        acceleration cap (negative) when the brakes are needed at once, else None.
        With the car's station ``s`` (and the period ``dt``), stops are steadied:
        taken up after ``settle`` unless urgent, and kept ``hold`` after.
        """
        stops, cap, urgent = self._step(users, v, want)
        if s is None:
            return stops, cap
        g = self.gains
        self._clock += dt
        now = self._clock
        # Since when each has seemed in the way: a gap shorter than ``settle`` does not start it over.
        for who in stops:
            since, _ = self._wanted.get(who, (now - dt, now))
            self._wanted[who] = (since, now)
        self._wanted = {who: w for who, w in self._wanted.items() if now - w[1] < g.settle}
        out: Dict[int, float] = {}
        for who, ahead in stops.items():
            if who in urgent or who in self._held or now - self._wanted[who][0] >= g.settle - 1e-9:
                out[who] = ahead
                self._held[who] = (s + ahead, now + g.hold)
        for who, (station, until) in list(self._held.items()):
            if who in out:
                continue
            if now > until or station - s < -0.5:
                del self._held[who]
            else:
                out[who] = max(station - s, 0.0)
        return out, cap

    def _step(self, users: Optional[Users], v: float, want: float):
        g = self.gains
        self.reason = ""
        self.cannot_stop = False      # braking alone will not stop it short of someone
        stops: Dict[int, float] = {}
        urgent = set()
        if users is None or not len(users.uid):
            return stops, None, urgent
        u = users
        moving_on = (u.kind != _VEHICLE) & (u.speed > g.following) & (np.abs(u.cross) < 0.5)
        crossing_car = (u.kind == _VEHICLE) & (np.abs(u.cross) > g.crossing) & (np.abs(u.cross) > 0.5 * np.abs(u.speed))
        consider = (u.ahead > -1.0) & (u.ahead - u.along < g.reach) & ~moving_on & ((u.kind != _VEHICLE) | crossing_car)
        cap: Optional[float] = None
        worst = 0.0
        for i in np.flatnonzero(consider):
            b, c = float(u.beside[i]), float(u.cross[i])
            still = abs(c) < 0.05 and abs(float(u.speed[i])) < 0.3
            half = (g.still if still else g.band) + float(u.across[i])
            # When it is across the car's path.
            if abs(c) < 0.05:
                if abs(b) > half:
                    continue
                t_in, t_out = 0.0, g.horizon
            else:
                t1, t2 = (-half - b) / c, (half - b) / c
                t_in, t_out = max(min(t1, t2), 0.0), min(max(t1, t2), g.horizon)
                if t_in > t_out:
                    continue
            # Where along the car's path it is then, its near end.
            a_in = float(u.ahead[i] + u.speed[i] * t_in)
            a_out = float(u.ahead[i] + u.speed[i] * t_out)
            near = min(a_in, a_out) - float(u.along[i])
            if near < -0.5:
                continue                                    # beside or behind the front of the car
            arrive = float(self._arrival(np.array([max(near, 0.0)]), v, want)[0])
            if arrive < t_in - g.before or arrive > t_out + g.after:
                continue                                    # past before they come, or they are gone first
            stop = max(near - g.gap, 0.0)
            stops[int(u.uid[i])] = stop
            needed = v * v / (2.0 * max(stop, 0.3))
            if needed > worst:
                worst = needed
                verb = "braking hard for " if needed > g.emergency else ("stopping for " if u.kind[i] == _THING else "giving way to ")
                self.reason = verb + _WHAT.get(int(u.kind[i]), "someone in the road")
            if needed > g.emergency:
                urgent.add(int(u.uid[i]))
                ask = -min(needed * 1.15, g.max_brake)
                cap = ask if cap is None else min(cap, ask)
            # Short of touching them, not of the gap kept: can the brakes alone do it?
            if v * v / (2.0 * max(near - 0.5, 0.1)) > g.sure_brake * g.max_brake:
                self.cannot_stop = True
        return stops, cap, urgent


__all__ = ["Users", "YieldGains", "Yielder"]
