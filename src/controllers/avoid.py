"""Keeping clear of what the radar sees: moving over for oncoming traffic and round things at the lane's edge.

The driving line is moved sideways, smoothly, and moved back when the way is
clear.  On a narrow road that means meeting an oncoming car with the outside
wheels off the pavement, as the traffic itself does; if a second car follows
the first the line simply stays over until both have gone by.  Where moving
over cannot make room, the car slows, to a stop if it must.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class AvoidGains:
    """How the car makes room.

      car_half: half the car's own width [m]
      margin: air wanted between the car and what it passes [m]
      max_shift: furthest the line moves towards the car's own side of the road [m]
        (enough to put the outside wheels off a narrow road)
      max_cross: furthest it moves the other way, towards oncoming traffic [m]
      horizon: how many seconds ahead a meeting is prepared for
      rate / back_rate: how fast the line moves over and returns [m/s]
      hold: how long it stays over after the last thing has gone by [s]
      pass_speed: speed for squeezing by with the line moved over [m/s]
    """

    car_half: float = 0.92
    margin: float = 0.55
    max_shift: float = 1.8
    max_cross: float = 1.1
    horizon: float = 5.0
    rate: float = 1.5
    back_rate: float = 0.7
    hold: float = 1.0
    pass_speed: float = 9.0


# Half-widths taken for what the radar reports: vehicles, people, cyclists.
_HALF = {4: 1.0, 5: 0.35, 6: 0.4}


class Evader:
    """Decides where the driving line should be, sideways, from what is ahead."""

    def __init__(self, gains: Optional[AvoidGains] = None) -> None:
        self.gains = gains or AvoidGains()
        self.shift = 0.0            # where the line is now, metres left of the road's own line
        self._quiet = 0.0
        self.reason = ""

    def reset(self) -> None:
        self.shift, self._quiet, self.reason = 0.0, 0.0, ""

    def step(self, seen, v: float, side: float, dt: float) -> Tuple[float, Optional[float]]:
        """Move the line for this control period.

        ``seen`` is ``(ahead, left, speed, kind)`` arrays of what the radar
        has: metres ahead, metres left of the driving line as it now is, speed
        along the car's heading, and kind (the line's present shift is added
        back here, so everything is reckoned from the road's own line).  ``side`` is -1 where traffic keeps
        right.  Returns the line's shift (left-positive) and a cap on the
        car's acceleration, or None where the speed plan can stand.
        """
        g = self.gains
        own = 0.0            # room wanted towards the car's own side of the road
        cross = 0.0          # and towards the other side
        cap: Optional[float] = None
        reason = ""
        oncoming_near = False
        if seen is not None and len(seen[0]):
            ahead, left, speed, kind = (np.asarray(a, dtype=float) for a in seen)
            left = left + self.shift            # from the road's line, not the moved one
            half = np.array([_HALF.get(int(k), 1.0) for k in kind])
            clear = g.car_half + half + g.margin
            # How far towards the middle of the road each thing is from the line (the far side positive).
            out = -side * left
            coming = speed < -1.0
            meet = ahead / np.maximum(v - speed, 0.1)
            oncoming_near = bool(np.any(coming & (ahead < 110.0)))
            for i in np.where(coming & (meet < g.horizon) & (out > -1.0) & (out < clear))[0]:
                need = float(clear[i] - out[i])
                if need > own:
                    own, reason = need, "making room for oncoming traffic"
            # Things standing or dawdling at the edge of the lane: go round them, a little.
            closing = v - speed
            near = ~coming & (closing > 2.0) & (ahead < max(22.0, 3.0 * v)) & (np.abs(left) < clear) & (np.abs(left) > 0.75)
            for i in np.where(near)[0]:
                need = float(clear[i] - abs(left[i]))
                towards_own = out[i] > 0.0              # it is on the far side, so the car's own side is away from it
                if towards_own:
                    if need > own:
                        own, reason = need, "going round something in the lane"
                elif need > cross:
                    cross = need
        want = 0.0
        if own > 0.0:
            want = side * min(own, g.max_shift)
            if own > g.max_shift + 0.3:
                # There is not the room: stop short and let it come by.
                cap, reason = -3.5, "stopping: no room to pass"
            elif own > 0.25 and v > g.pass_speed:
                cap = -1.5
            if cross > 0.0:
                cap = min(cap if cap is not None else 0.0, -2.5)        # boxed in on both sides
        elif cross > 0.0:
            if cross <= g.max_cross and not oncoming_near:
                want, reason = -side * cross, "going round something in the lane"
            elif v > 5.0:
                cap, reason = -2.0, "slowing to pass something in the lane"
        # Over promptly, back unhurriedly, and not back at all until it has been clear a moment.
        held = self.shift
        if abs(want) > 1e-3:
            self._quiet = 0.0
        else:
            self._quiet += dt
        if abs(want) >= abs(held) or want * held < 0.0:
            self.shift = held + float(np.clip(want - held, -g.rate * dt, g.rate * dt))
        elif self._quiet > g.hold or abs(want) > 1e-3:
            self.shift = held + float(np.clip(want - held, -g.back_rate * dt, g.back_rate * dt))
        self.reason = reason if (abs(self.shift) > 0.05 or cap is not None) else ""
        return self.shift, cap


__all__ = ["AvoidGains", "Evader"]
