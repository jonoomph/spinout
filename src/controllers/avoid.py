"""Keeping clear of road users: moving over for oncoming traffic, and room and care for people.

The driving line is moved sideways, smoothly, and moved back when the way is
clear.  On a narrow road that means meeting an oncoming car with the outside
wheels off the pavement, as the traffic itself does; if a second car follows
the first the line simply stays over until both have gone by.  Where moving
over cannot make room, the car slows, to a stop if it must.

People and cyclists near the road get more: wider room where the car can
give it, and a speed that drops the closer they are, as a driver eases off
for someone walking along the shoulder.

Going round things that stand in the road is ``around.py``'s.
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
      hold: how long it stays over after the last thing has gone by: long enough
        that a stream of oncoming cars is one move over and back, not one each [s]
      pass_speed: speed for squeezing by with the line moved over [m/s]
      people_band: how far either side of the line a person or cyclist is
        reason to take care [m]
      people_margin: air wanted between the car and a person or cyclist [m]
      people_gap / people_pass: passing speed, over the person's own, for
        each clear gap between the car's side and them [m] -> [m/s]
      people_decel: firmest braking asked for to be at that speed in time [m/s^2]
      oncoming_margin: air wanted between the car and the near side of one coming
        the other way [m]
      oncoming_least: smallest move made for oncoming traffic; less, and the car
        keeps its line, as a driver does for a car close by in its own lane [m]
      oncoming_settle: how long the need must last before the car moves (one
        moment's wobble is not a car over the line) [s]
      lat_accel: how sharply the line bends over from the car to make room [m/s^2]
      people_ease_speed: the line eases away from people only above this speed;
        slower, the car holds its lane and creeps, as a driver does in a crowd [m/s]
      kerb_margin: air kept between the car's side and a kerb [m]
    """

    car_half: float = 0.92
    margin: float = 0.55
    max_shift: float = 1.8
    max_cross: float = 1.1
    horizon: float = 5.0
    rate: float = 1.5
    back_rate: float = 0.7
    hold: float = 2.0
    lat_accel: float = 1.0
    people_ease_speed: float = 4.0
    pass_speed: float = 9.0
    people_band: float = 4.5
    people_margin: float = 1.2
    people_gap: Tuple[float, ...] = (0.3, 1.0, 2.0, 3.0)
    people_pass: Tuple[float, ...] = (3.0, 6.0, 10.0, 14.0)
    people_decel: float = 2.5
    oncoming_margin: float = 0.3
    oncoming_least: float = 0.4
    oncoming_settle: float = 0.4
    kerb_margin: float = 0.3


_PEOPLE = (5, 6)
_VEHICLE = 4


class Evader:
    """Decides where the driving line should be, sideways, from what is ahead."""

    def __init__(self, gains: Optional[AvoidGains] = None) -> None:
        self.gains = gains or AvoidGains()
        self.shift = 0.0            # where the line is now, metres left of the road's own line
        self._quiet = 0.0
        self._oncoming_for = 0.0       # how long oncoming traffic has wanted room
        self._people_for = 0.0         # and people beside the path
        self.target = 0.0
        self.reason = ""

    def reset(self) -> None:
        self.shift, self._quiet, self.reason = 0.0, 0.0, ""
        self.target = 0.0           # where the line is going, which it reaches as a bend from the car
        self._oncoming_for = self._people_for = 0.0

    def step(self, seen, v: float, side: float, dt: float, kerb_room: float = float("inf")
             ) -> Tuple[float, Optional[float]]:
        """Move the line for this control period.

        ``seen`` is ``(ahead, left, speed, kind)`` arrays of the road users
        ahead, each at its nearest part (see ``src.sim.truth``): metres ahead,
        metres left of the driving line as it now is, speed
        along the car's heading, and kind (the line's present shift is added
        back here, so everything is reckoned from the road's own line).  ``side`` is -1 where traffic keeps
        right.  ``kerb_room`` is the least room between the road's line and a
        kerb on the car's own side over the stretch ahead (inf for none): the
        line moves over no further than keeps the car clear of it.  Returns
        the line's shift (left-positive) and a cap on the car's acceleration,
        or None where the speed plan can stand.
        """
        g = self.gains
        own = 0.0            # room wanted towards the car's own side of the road
        cross = 0.0          # and towards the other side
        cap: Optional[float] = None
        reason = ""
        oncoming_near = False
        crowded = False      # someone where easing towards the middle would take the car
        people_room = float("inf")   # how far towards its own side the line may go, for people there
        if seen is None or not len(seen[0]):
            self._oncoming_for = 0.0
        else:
            ahead, left, speed, kind = (np.asarray(a, dtype=float) for a in seen)
            left = left + self.shift            # from the road's line, not the moved one
            # How far towards the middle of the road each thing is from the line (the far side positive).
            out = -side * left
            coming = speed < -1.0
            meet = ahead / np.maximum(v - speed, 0.1)
            oncoming_near = bool(np.any(coming & (ahead < 110.0)))
            side_clear = g.car_half + g.oncoming_margin
            # Only traffic really coming down the other lane: a car creeping round
            # a corner at a junction is waited for, not edged away from.
            onrushing = speed < -4.0
            room = 0.0
            for i in np.where(onrushing & (meet < g.horizon) & (out > -1.0) & (out < side_clear))[0]:
                room = max(room, float(side_clear - out[i]))
            # People and cyclists on the car's own side, about where it would meet
            # the oncoming traffic, are not edged towards: it holds its lane and
            # slows instead, keeping them ``people_band`` from its line.
            meeting = np.isin(kind, _PEOPLE) & (out < 0.0) & (ahead > -2.0) & (ahead < max(30.0, g.horizon * v))
            if meeting.any():
                people_room = max(float(np.min(-out[meeting])) - g.people_band, 0.0)
            # A little is not worth moving for, and a glimpse is not a car over the line.
            self._oncoming_for = self._oncoming_for + dt if room >= g.oncoming_least else 0.0
            # Once over to its own side it stays ready: a frame missed is not a car gone.
            if self._oncoming_for >= g.oncoming_settle or (room > 0.0 and self.target * side > 0.05):
                if room > own:
                    own, reason = room, "making room for oncoming traffic"
            # People and cyclists close to the road: more room, and less speed.
            person = np.isin(kind, _PEOPLE) & (ahead < max(30.0, 4.0 * v)) & (np.abs(left) < g.people_band)
            for i in np.where(person)[0]:
                need = float(g.car_half + g.people_margin - abs(left[i]))
                # Beside the car's path only: someone in it is stopped for or gone
                # round (yielding.py, around.py), not eased away from.
                if need > 0.0 and out[i] <= 0.0 and abs(left[i]) >= g.car_half:
                    # On the car's own side: ease towards the middle, as far as it may.
                    cross = max(cross, min(need, g.max_cross))
                # The gap there will be, with the line where it is now.
                gap = abs(left[i] - self.shift) - g.car_half
                limit = max(float(speed[i]), 0.0) + float(np.interp(gap, g.people_gap, g.people_pass))
                if v > limit:
                    room = max(float(ahead[i]) - 3.0, 1.0)
                    want_decel = -min((v * v - limit * limit) / (2.0 * room), g.people_decel)
                    if cap is None or want_decel < cap:
                        cap, reason = want_decel, "easing off for someone beside the road"
            if cross > 0.0:
                # Over towards the middle only where that side is clear: with
                # anyone on it too (a crowd across the road) the car keeps to
                # its lane and creeps, giving way to what is in front of it.
                there = (kind != _VEHICLE) & (ahead > -2.0) & (ahead < max(30.0, 4.0 * v))
                crowded = bool(np.any(there & (out > -g.car_half) & (np.abs(left) < g.people_band)))
        want = 0.0
        # As far over as the road allows: to the edge of a narrow road, but on a
        # kerbed street only as far as keeps the car off the kerb.
        reach = min(g.max_shift, max(kerb_room - g.car_half - g.kerb_margin, 0.0), people_room)
        if own > 0.0:
            want = side * min(own, reach)
            if own > reach + 0.3:
                # There is not the room: stop short and let it come by.
                cap, reason = -3.5, ("stopping: no room to pass" if people_room >= reach + 0.3
                                     else "holding the lane: people at the roadside")
            elif own > 0.25 and v > g.pass_speed:
                cap = -1.5 if cap is None else min(cap, -1.5)
            if cross > 0.0:
                cap = min(cap if cap is not None else 0.0, -2.5)        # boxed in on both sides
        elif cross > 0.0:
            ease = cross <= g.max_cross and not oncoming_near and not crowded and v > g.people_ease_speed
            self._people_for = self._people_for + dt if ease else 0.0
            if ease:
                # Once it has lasted a moment: one glimpse is not worth moving for.
                if self._people_for >= g.oncoming_settle or abs(self.shift) > 0.05:
                    want, reason = -side * cross, "giving someone room"
            elif v > 5.0:
                # Down towards walking-past pace, more firmly the faster the car is:
                # an even easing, not a brake that is on above 5 m/s and off below.
                slow = -min(2.0, 0.8 * (v - 5.0))
                if slow < -0.05:
                    cap, reason = min(cap if cap is not None else 0.0, slow), "slowing to pass someone"
        # Over promptly, back unhurriedly, and not back at all until it has been clear a moment.
        held = self.shift
        if abs(want) > 1e-3:
            self._quiet = 0.0
        else:
            self._quiet += dt
        # Where the line is going is decided as a driver does: once over, stay
        # over until it has been clear a moment; only further out for more room.
        # (What is wanted flickers from moment to moment; the line must not.)
        target = self.target
        if abs(want) > 1e-3 and (abs(want) > abs(target) or want * target < 0.0):
            target = float(np.sign(want) * np.ceil(abs(want) / 0.1 - 1e-6) * 0.1)
        elif abs(want) < 1e-3 and self._quiet > g.hold:
            target = 0.0
        self.target = target
        rate = g.rate if abs(target) >= abs(held) or target * held < 0.0 else g.back_rate
        self.shift = held + float(np.clip(target - held, -rate * dt, rate * dt))
        self.reason = reason if (abs(self.shift) > 0.05 or cap is not None) else ""
        return self.shift, cap


__all__ = ["AvoidGains", "Evader"]
