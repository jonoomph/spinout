"""Going round things: the driving line bent round whatever stands in the way.

Each control period a handful of sideways offsets are tried for the line as
it passes what is ahead: the road's own line, and steps either way as far as
the road allows.  An offset is fit if it passes everything with air to spare
(more for people), and the gentlest fit one is taken: the least far over, and
on the side already chosen, so the line does not flick from side to side.
The line eases over in good time, holds until it is past, and eases back
(see ``Nudge``).  When nothing fits, the line stays and the car stops short
(``follow.py``, ``yielding.py``).

In an emergency (braking alone will not stop the car in time) it also looks
where people are heading, and may swerve harder and further, to whichever
side is most open, while the brakes are on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.sim.lane_move import Nudge, nudge_length

from .yielding import Users

_PEOPLE = (5, 6)
_VEHICLE = 4


@dataclass
class AroundGains:
    """How the car goes round things.

      car_half: half the car's own width [m]
      margin / people_margin: air wanted past things and past people [m]
      max_own / max_cross: furthest the line goes towards the car's own side of
        the road and towards the middle [m]
      emergency_reach: furthest either way in an emergency [m]
      step: spacing of the offsets tried [m]
      lat_accel / emergency_lat_accel: sideways acceleration the move peaks at;
        in an emergency about what the tyres will grip [m/s^2]
      slow: anything slower than this along the road, and not crossing it, is
        gone round rather than followed [m/s]
      reach: how far ahead anything is considered [m]
      after: how far past it the line holds before easing back [m]
      switch: cost of going round on the other side from before [m of offset]
      cross_cost: extra cost of each metre towards the middle of the road
      replan: change of offset that is worth a new nudge [m]
      lane_spare: how far towards the middle the line may go and keep the car
        in its own lane; further needs the other lane clear of oncoming
        traffic until the car is past and back [m]
      creep_speed / creep_margin: below this speed, with no way round at the
        full margin, the car goes by slowly with this much room instead [m/s, m]
      kerb_margin: air kept between the car's side and a kerb [m]
    """

    car_half: float = 0.92
    margin: float = 0.6
    people_margin: float = 1.0
    max_own: float = 1.8
    max_cross: float = 1.6
    emergency_reach: float = 2.6
    step: float = 0.2
    lat_accel: float = 1.0
    emergency_lat_accel: float = 8.0
    slow: float = 2.0
    reach: float = 80.0
    after: float = 6.0
    switch: float = 1.0
    cross_cost: float = 0.3
    replan: float = 0.3
    lane_spare: float = 0.6
    creep_speed: float = 3.0
    creep_margin: float = 0.5
    kerb_margin: float = 0.3


class Around:
    """Chooses the nudge of the driving line."""

    def __init__(self, gains: Optional[AroundGains] = None) -> None:
        self.gains = gains or AroundGains()
        self.reset()

    def reset(self) -> None:
        self.nudge: Optional[Nudge] = None
        self.reason = ""
        self._side = 0.0

    def step(self, users: Optional[Users], s: float, v: float, side: float, now_offset: float,
             emergency: bool = False, kerb=None) -> Optional[Nudge]:
        """One control period.

        ``users`` are measured from the line as it is now, which is
        ``now_offset(s)`` (a function of station) from the road's own line.
        ``side`` is -1 where traffic keeps right.  ``kerb(s0, s1)`` is the least
        room between the road's line and a kerb on the car's own side over a
        stretch (``Route.kerb_room_over``); none means no kerb.  Returns the
        nudge to drive.
        """
        g = self.gains
        nudge = self.nudge
        if nudge is not None and nudge.done(s):
            nudge = self.nudge = None
        self.reason = ""
        if users is None or not len(users.uid):
            return self._settle(s, v, None)
        ahead, along = users.ahead, users.along
        stations = s + np.maximum(ahead, 0.0)
        base = users.beside + np.array([now_offset(x) for x in stations])   # from the road's own line
        lateral = base.copy()
        people = np.isin(users.kind, _PEOPLE)
        vehicles = users.kind == _VEHICLE
        standing = (np.abs(users.cross) < 0.5) & (users.speed < max(g.slow, 0.5 * v)) & (users.speed > -1.0)
        near = (ahead + along > 0.0) & (ahead - along < g.reach)
        # Vehicles are kept clear of but never gone round: one standing in the
        # road is queueing, turning or waiting its turn, and is followed.
        # People on the move are not gone round either, but a way round must
        # be clear of them too: through a crowd the car keeps to its lane.
        consider = near & (standing | people)
        trigger = near & standing & ~vehicles
        when = np.maximum(ahead, 0.0) / max(v, 1.0)
        if emergency:
            # Where each will be when the car gets there.
            lateral = base + users.cross * when
            consider = near & (standing | people)
            trigger = consider & ~vehicles
        margin = np.where(people, g.people_margin, g.margin)
        reach_own = g.emergency_reach if emergency else g.max_own
        reach_cross = g.emergency_reach if emergency else g.max_cross
        if emergency and consider.any():
            # Only as far over as the car can get before it is there.
            room = max(float(np.min(ahead[consider] - along[consider])), 0.0)
            seconds = room / max(v, 1.0)
            reachable = g.emergency_lat_accel * seconds * seconds / 5.77
            reach_own, reach_cross = min(reach_own, reachable), min(reach_cross, reachable)
        # Offsets tried, left-positive: the car's own side is side * (+), the middle -side * (+).
        lo, hi = sorted((side * reach_own, -side * reach_cross))
        offsets = np.round(np.arange(lo, hi + 1e-9, g.step) / g.step) * g.step
        idx = np.flatnonzero(consider)
        if not trigger.any():
            return self._settle(s, v, None)
        gap = np.abs(offsets[:, None] - lateral[None, idx]) - users.across[None, idx] - g.car_half
        if not emergency:
            # Where those on the move will be when the car gets there, too.
            then = base[idx] + users.cross[idx] * when[idx]
            gap = np.minimum(gap, np.abs(offsets[:, None] - then[None, :]) - users.across[None, idx] - g.car_half)
        if emergency:
            # Half a second either way: they may hurry or hang back.
            for dt in (-0.5, 0.5):
                then = base[idx] + users.cross[idx] * np.maximum(when[idx] + dt, 0.0)
                gap = np.minimum(gap, np.abs(offsets[:, None] - then[None, :]) - users.across[None, idx] - g.car_half)
        # In an emergency any way past without touching beats none.
        need = np.full_like(margin[idx], 0.2) if emergency else margin[idx]
        fits = (gap >= need[None, :]).all(axis=1)
        if not emergency and v < g.creep_speed and not fits.any():
            # Up close at walking pace, as a driver does: by slowly, with less room.
            fits = (gap >= np.minimum(need, g.creep_margin)[None, :]).all(axis=1)
        # In the way of the road's own line, or of the way round being taken.
        taken = np.array([nudge.sample(x)[0] for x in stations[idx]]) if nudge is not None else 0.0
        clear_by = np.minimum(np.abs(lateral[idx]), np.abs(lateral[idx] - taken)) - users.across[idx] - g.car_half
        in_way = idx[trigger[idx] & (clear_by < margin[idx])]
        if in_way.size == 0:
            return self._settle(s, v, None)
        # Into the other lane only with no one coming the other way before the car is past.
        past = float(np.max(stations[in_way] + along[in_way])) + g.after - s
        seconds = past / max(v, 1.0) + 1.5
        coming = vehicles & (users.speed < -1.0) & (-side * base > 0.0) & (ahead > 0.0)
        if coming.any() and np.any(ahead[coming] / np.maximum(v - users.speed[coming], 0.1) < seconds):
            fits &= -side * offsets <= g.lane_spare
        if kerb is not None and not emergency:
            # Towards its own side no further than a kerb allows, all the way
            # from here to back in line: not up onto the sidewalk, nor round a
            # kerbed corner.  (In an emergency the kerb is the lesser harm.)
            back = nudge_length(g.max_own, v, g.lat_accel)
            room = kerb(s, past + s + back) - g.car_half - g.kerb_margin
            fits &= side * offsets <= max(room, 0.0) + 1e-9
        if not fits.any():
            return self._settle(s, v, None)
        # The gentlest fit offset: least far over, the middle costs a little more,
        # and the other side from before more still.
        towards_middle = np.maximum(-side * offsets, 0.0)
        cost = np.abs(offsets) + g.cross_cost * towards_middle
        if self._side != 0.0:
            cost = cost + g.switch * (np.sign(offsets) * self._side < 0)
        if emergency:
            # The least move that leaves some air; failing that, the most air there is.
            air = np.min(gap - 0.5 * margin[None, idx], axis=1)
            cost = np.abs(offsets) - 10.0 * np.minimum(air, 0.0)
        cost = np.where(fits, cost, np.inf)
        target = float(offsets[int(np.argmin(cost))])
        if not emergency and self.nudge is not None:
            # Committed: the way round already taken is kept while it still fits,
            # not traded for whatever looks a little better this moment.
            kept = fits & (np.abs(offsets - self.nudge.offset) < 0.5 * g.step)
            if kept.any():
                target = float(self.nudge.offset)
        # Past them all, then back.
        clear_of = float(np.max(stations[in_way] + along[in_way])) + g.after
        first = float(np.min(stations[in_way] - along[in_way]))
        self.reason = "swerving round someone" if emergency else (
            "going round someone" if people[in_way].any() else "going round something in the road")
        return self._aim(s, v, target, first, clear_of, emergency, now_offset)

    # ------------------------------------------------------------------
    def _aim(self, s, v, target, first, clear_of, emergency, now_offset) -> Optional[Nudge]:
        g = self.gains
        current = self.nudge
        here = current.sample(s)[0] if current is not None else 0.0
        if (current is not None and abs(current.offset - target) < g.replan
                and current.back_s >= clear_of - 1.0):
            return current
        if current is not None and abs(current.offset - target) < g.replan:
            # Same offset, further to go: just hold it longer.
            current.back_s = max(current.back_s, clear_of)
            return current
        lat = g.emergency_lat_accel if emergency else g.lat_accel
        length = nudge_length(target - here, v, lat, least=2.0 if emergency else 6.0)
        room = first - s
        if room < length and not emergency:
            # Too close to ease over calmly: as firmly as it may, short of an emergency.
            length = max(room, nudge_length(target - here, v, 2.0 * g.lat_accel))
        back = nudge_length(target, v, g.lat_accel)
        self.nudge = Nudge(start_s=s, start_offset=here, offset=target, length=length,
                           back_s=max(clear_of, s + length), back_length=back)
        self._side = float(np.sign(target))
        return self.nudge

    def _settle(self, s, v, target) -> Optional[Nudge]:
        """Nothing (more) to go round: a nudge under way runs its course.

        It was laid to hold until well past what it went round, which by then
        is beside or behind the front of the car and no longer looked at, so
        it is not cut short.
        """
        if self.nudge is None:
            self._side = 0.0
        return self.nudge


__all__ = ["Around", "AroundGains"]
