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
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Set, Tuple

import numpy as np

from src.sim.fast import clip, isin
from src.controllers.weave import Block, Shape, fit
from src.sim.lane_move import Nudge, Weave, nudge_length
from src.sim.truth import Known

VEHICLE, PERSON, CYCLIST, THING, ANIMAL = 4, 5, 6, 7, 9
_PEOPLE = (PERSON, CYCLIST)
_WHAT = {VEHICLE: "a vehicle", THING: "something in the road", ANIMAL: "an animal"}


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
      parked_speed / parked_margin: the same for a vehicle left at the side: more of it at
        speed (a door may open, someone may step out from behind it), and the car slowed to
        what the air it can find allows
      people_speed / people_margin: the same from people and cyclists, over their own speed
      animal_speed / animal_margin: the same from animals and birds, which may bolt any way at
        any moment: more air, or less speed, than for people
      bird_approach / bird_creep / bird_near / bird_gap / bird_wait / bird_pass: a bird standing in
        the way is not gone round at once: the car comes up to it at no more than bird_approach
        [m/s], within bird_near [m] at no more than bird_creep, and stops bird_gap [m] short.  Most
        birds fly off as it does.  One still there after bird_wait [s] that near is gone round,
        at no more than bird_pass [m/s]
      fore: how near in front of or behind something still counts as being where it is [m]
    Moving the line:
      max_own / max_cross: furthest it goes towards the car's own side of the road, and towards
        the middle [m]; round junk, towards its own side as far as the paving goes (a wide
        shoulder), up to round_across
      round_cross: furthest towards the middle it goes round something standing still that leaves
        no way by in the lane (a mattress, a fallen ladder): a lane over, with that lane clear [m];
        or, where the far edge of the road is known, as far as that allows, up to round_across
      step: spacing of the places tried for it [m]
      lat_accel: sideways acceleration the move peaks at [m/s^2]
      clear: how far past something the line holds before easing back [m]
      switch / cross_cost: what going round on the other side from before costs, and each metre
        towards the middle [m of move]
      replan: a change of place worth laying the line again for [m]
      kerb_margin / kerb_squeeze: air kept between the car's side and a kerb; and when creeping
        by junk with no more room than that [m]
      hold_side: how much less than the least room still keeps the car going by on the side it chose [m]
    Low things (flat junk, potholes): what the wheels must miss, not the car.
      clearance: lower than this off the road (a hole, below it) passes under the car [m]
      track_inner: from the car's middle to the inside of a tyre: what fits between the wheels [m]
      low_margin: air kept between a tyre and a low thing [m]
      low_over: the speed eased down to for one that cannot be missed; never stopped for [m/s]
      pull_out_bend: how sharply the car is taken to turn pulling out from behind something
          it has stopped for [1/m]: what sets how far short of it it stops.
      back_spare: how long before something coming the other way arrives the car must be back
          in its lane, for it to set out over the middle round what stands in the road [s].
      pull_out: how long the way must have stayed clear before the car pulls out over the
        middle round something; a gap that comes and goes is not one to go for [s]
      low_wide: the most the line is moved for one a small move cannot miss, on a road with no one
          coming and no one about [m]: out over the middle a little, at speed, and back.
      low_worth: a hole shallower than this is not worth that wider move [m].
      huge_depth / huge_width: a hole this deep, or a hole or anything flat this wide (too wide
          to pass between the wheels), is no pothole to be rolled over: it is gone round like anything else standing
          in the road, slowed for and waited behind while something comes the other way [m].
      low_shift: the most the line is moved for a pothole: a small correction inside the lane,
        or it is rolled over [m]
      weave_step: spacing of the offsets of the curve fitted through junk (``weave.py``) [m]
      weave_lat_most: sideways acceleration that curve may peak at (``weave.Shape.lat_most``) [m/s^2]
      weave_spare: air the curve keeps over what is asked, so that looked at a step at a time it still has it [m]
    Going round something lying in the road (junk: it does not move, so the car need not move
    early): slowing a little as it comes, a short firm jog out that is done just before it, and
    straight back once the car's tail is past it.
      thing_lat_accel: sideways acceleration that jog peaks at [m/s^2]
      thing_lead: how far short of it the car is fully over [m]
      thing_after: how far past it the tail of the car is before it eases back [m]
      thing_pass / thing_pass_cross: the share of its speed it passes at; out over the middle
        of the road, the share then
      thing_pass_least: never slowed below this to go round [m/s]
    Speed:
      gap / thing_gap: how far short of something the front of the car stops; and of junk it
        will have to steer round [m]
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
    slow: Tuple[float, ...] = (1.5, 3.0, 6.0)
    slow_margin: Tuple[float, ...] = (0.15, 0.3, 0.5)
    parked_speed: Tuple[float, ...] = (1.5, 6.0, 13.0, 27.0)
    parked_margin: Tuple[float, ...] = (0.15, 0.5, 0.9, 1.5)
    people_speed: Tuple[float, ...] = (2.5, 6.0, 10.0, 20.0)
    people_margin: Tuple[float, ...] = (0.4, 0.7, 1.0, 1.6)
    animal_speed: Tuple[float, ...] = (2.5, 6.0, 11.0, 20.0)
    animal_margin: Tuple[float, ...] = (0.45, 0.8, 1.15, 1.9)
    bird_approach: float = 5.0
    bird_creep: float = 2.5
    bird_near: float = 12.0
    bird_gap: float = 4.0
    bird_wait: float = 2.5
    bird_pass: float = 3.0
    fore: float = 1.0
    max_own: float = 1.8
    max_cross: float = 1.6
    round_cross: float = 3.8
    round_across: float = 6.0
    step: float = 0.2
    lat_accel: float = 1.0
    clear: float = 6.0
    switch: float = 1.0
    cross_cost: float = 0.3
    replan: float = 0.3
    kerb_margin: float = 0.3
    kerb_squeeze: float = 0.1
    hold_side: float = 0.05
    clearance: float = 0.12
    track_inner: float = 0.66
    low_margin: float = 0.1
    low_over: float = 4.0
    low_shift: float = 0.85
    low_wide: float = 1.4
    low_worth: float = 0.04
    huge_depth: float = 0.12
    huge_width: float = 1.2
    pull_out: float = 0.7
    patience: float = 5.0
    tight_air: float = 0.06
    roll_over: float = 0.16
    roll_speed: float = 1.5
    back_spare: float = 4.0
    pull_out_bend: float = 0.15
    weave_step: float = 1.0
    weave_lat_most: float = 2.5
    weave_spare: float = 0.1
    thing_lat_accel: float = 2.0
    thing_lead: float = 2.0
    thing_after: float = 1.0
    thing_pass: float = 0.8
    thing_pass_cross: float = 0.6
    thing_pass_least: float = 4.0
    gap: float = 3.0
    thing_gap: float = 7.0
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
    low: np.ndarray            # lower than the car's underside (or a hole): what the wheels must miss
    worth: np.ndarray          # ...and enough of one to be worth a wider move on an empty road
    parked: np.ndarray         # a vehicle left at the side of the road: gone round, never waited behind
    fixed: np.ndarray          # junk, a pothole or a parked vehicle: what one curve is fitted round
    bird: np.ndarray           # a bird standing about (not crossing): given a chance to fly off first
    flat: Optional[np.ndarray] = None   # junk low enough to be rolled over at a crawl, failing any way round


#: The most of what the tyres can hold sideways [m/s^2] each move round something takes: a
#: nudge in the lane, a jog round junk, the curve through it, and a swerve that cannot stop.
#: On dry asphalt (the tyres hold about 11.8) none is less than its gain; on snow or ice,
#: and a little in the wet, the moves are gentler, so that the car does not slide off them.
GRIP_SHARE = {"lat_accel": 0.1, "thing_lat_accel": 0.17, "weave_lat_most": 0.22, "swerve_lat_accel": 0.7}


def for_grip(gains: Gains, tyres: Optional[float]) -> Gains:
    """``gains`` with each move round something no sharper than the tyres allow (``GRIP_SHARE``):
    ``tyres`` the sideways acceleration they can hold on this road [m/s^2]; None, as they are."""
    if tyres is None:
        return gains
    return replace(gains, **{name: min(getattr(gains, name), share * tyres) for name, share in GRIP_SHARE.items()})


class Decider:
    """Decides, once a control period, what the car does about everything else on the road."""

    def __init__(self, gains: Optional[Gains] = None) -> None:
        self.gains = gains or Gains()
        self.base = self.gains                               # as given: ``grip`` keeps to the road's grip
        self._tyres: Optional[float] = None
        self._t = np.arange(0.0, self.gains.horizon + 1e-9, self.gains.tick)
        # ...and on a little, for where whatever is crossing will be a moment after.
        self._long = np.arange(0.0, self.gains.horizon + self.gains.before + 1e-9, self.gains.tick)
        self.reset()

    def grip(self, tyres: Optional[float]) -> None:
        """Keep each move round something within what the tyres can hold, ``tyres`` [m/s^2]."""
        if tyres != self._tyres:
            self._tyres = tyres
            self.gains = for_grip(self.base, tyres)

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
        self._granted: Dict[int, float] = {}                 # the air each thing all but reached keeps (``_weave``)
        self._way_clear = 0.0                                # how long the way out round something has stayed clear [s]
        self._trim_only = False                              # the curve laid is only a trim for potholes, behind something waited for
        self._blocked = 0.0                                  # how long the car has stood behind junk with no way round [s]
        self._tight = False                                  # going round it with the least air, having waited (``patience``)
        self._tight_now = False
        self._rolling: Set[int] = set()                      # low junk being rolled over, having waited
        self._dt = 0.1
        self._pace: Optional[Tuple[np.ndarray, np.ndarray]] = None   # the speed planned, by distance ahead
        self._passing: Optional[Tuple[float, float, float]] = None    # going round junk: (speed, from, to station)
        self._bird_wait: Dict[int, float] = {}
        self._bird_passing = False                            # going round a bird that had its chance                # how long the car has stood near each bird in its way [s]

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
        # (A vehicle on the move is kept from as far as it is seen: whether to pull out round
        # something is a question of who will have arrived by the time the car is back, and
        # one not yet counted had the car set out and think again a second later.)
        near = np.minimum(g.reach, (max(v, want) + going) * g.horizon + 15.0)
        idx = np.flatnonzero((np.hypot(k.centre_ahead, k.centre_left) - k.half_len
                              < np.where((k.kind == VEHICLE) & (going > 2.0), g.reach, near))
                             & ~((k.kind == ANIMAL) & (k.flies > 1.5)))     # (a bird taking off: leaving)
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
        accel = clip(k.accel[idx], -g.max_brake, np.where(vehicle, 3.0, 0.0))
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
        # A parked vehicle is not traffic: not followed, not waited behind as one of a queue.
        parked = vehicle & (k.parked[idx] > 0) & (going < 0.5)
        # Nor is one standing still beside the path turned across the road (waiting to pull out
        # of a side road, its nose or tail out past its line): it is kept clear of as a parked
        # one is, with more air the faster.  (Taken for traffic on the car's road, it was left
        # to be followed, and passed at 40 mph with its corner 60 cm off.)  One standing in
        # the path is still followed.
        poking = vehicle & ~parked & (going < 0.5) & (np.abs(np.sin(turned[:, 0])) >= g.same_road) \
            & (np.abs(b[:, 0] - laid) - across[:, 0] >= g.car_half + 0.33)
        with_us = with_us & ~parked & ~poking
        mine = with_us & (np.abs(b[:, 0] - laid) - across[:, 0] < g.car_half + 0.33)
        # Not just in front of something moving across, nor just behind it: where it will
        # be a moment later, and where it was a moment before, are its as well.
        # (Only where it is then at the same place along the path: something going by on a road
        # the path turns off is far along the path one moment and level with the car the next,
        # and where it is across the path then is not where it is now.)
        fore, aft = int(round(g.before / tick)), int(round(g.after / tick))
        cols = np.arange(n)
        # (Its sides as they are then: how much of the path it takes up changes as it turns.)
        reach_lo, reach_hi = a - along - g.fore, a + along + g.fore
        side_lo, side_hi = b - across, b + across
        b_lo, b_hi = side_lo[:, :n].copy(), side_hi[:, :n].copy()
        for o in range(-aft, fore + 1):
            j = np.maximum(cols + o, 0)
            there = crossing[:, None] & (reach_lo[:, j] <= reach_hi[:, cols]) & (reach_hi[:, j] >= reach_lo[:, cols])
            b_lo = np.where(there, np.minimum(b_lo, side_lo[:, j]), b_lo)
            b_hi = np.where(there, np.maximum(b_hi, side_hi[:, j]), b_hi)
        a, b, along, across = a[:, :n], b[:, :n], along[:, :n], across[:, :n]
        bare_lo, bare_hi = b - across, b + across
        people = isin(kind, _PEOPLE)
        # Air is wanted by the speed the car will be doing when it comes level with each,
        # not the speed it is doing now, a corner or a stop sign short of them.
        level = (a - along)[:, :-1] - g.fore < ego[None, 1:]
        when = np.where(level.any(axis=1), np.argmax(level, axis=1), n - 2)
        pace_there = self._speed_at(v, ego[when])
        passing = np.maximum(pace_there - np.maximum(speed_along, 0.0), 0.0)
        # (A parked vehicle is passed as anything standing in the road is: with more air the faster.)
        moving = vehicle & ~parked
        animal = kind == ANIMAL
        margin = np.where(moving, g.margin, np.where(people, np.interp(passing, g.people_speed, g.people_margin),
                                                     np.interp(passing, g.slow, g.slow_margin)))
        margin = np.where(parked, np.interp(passing, g.parked_speed, g.parked_margin), margin)
        margin = np.where(poking, np.maximum(margin, np.interp(passing, g.parked_speed, g.parked_margin)), margin)
        margin = np.where(animal, np.interp(passing, g.animal_speed, g.animal_margin), margin)
        least = np.where(moving, g.margin, np.where(people, g.people_margin[0], g.slow_margin[0]))
        least = np.where(animal, g.animal_margin[0], least)
        # Something low (a strip of tread, a pothole) is for a tyre to miss, by a little.
        low = (kind == THING) & (k.height[idx] < g.clearance)
        # (Not a hole big enough to swallow a wheel, nor anything too wide to pass between
        # the wheels, a plank across the lane: that is gone round, like a drum.)
        huge = low & ((k.height[idx] <= -g.huge_depth) | (2.0 * across[:, 0] >= g.huge_width))
        low = low & ~huge
        worth = low & ((k.height[idx] >= 0.0) | (k.height[idx] <= -g.low_worth))
        margin = np.where(low, g.low_margin, margin)
        least = np.where(low, 0.6 * g.low_margin, least)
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
                      least=least, ego=ego, pace=pace_there, athwart=athwart, low=low, worth=worth, parked=parked,
                      fixed=((kind == THING) | parked) & (np.abs(speed_along) < 0.5) & ~crossing,
                      bird=(kind == ANIMAL) & (k.flies[idx] > 0) & ~crossing & (going < 1.5),
                      flat=(kind == THING) & (k.height[idx] >= 0.0) & (k.height[idx] <= g.roll_over))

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
        half, inner = self.gains.car_half, self.gains.track_inner
        c_lo, c_hi = np.minimum(d[..., :-1], d[..., 1:]), np.maximum(d[..., :-1], d[..., 1:])
        d_lo, d_hi = c_lo - half, c_hi + half
        gap = np.maximum(sc.b_lo - d_hi[..., None, :], d_lo[..., None, :] - sc.b_hi)
        if sc.low.any():
            # Something low may pass between the wheels: the air then is from it to the tyres.
            between = np.minimum(sc.b_lo - (c_hi[..., None, :] - inner), (c_lo[..., None, :] + inner) - sc.b_hi)
            gap = np.where(sc.low[:, None], np.maximum(gap, between), gap)
        gap = np.where(meets, gap, np.inf)
        return gap.min(axis=-1), np.argmax(gap < sc.margin[:, None], axis=-1)

    # ------------------------------------------------------------------ deciding
    def step(self, known: Optional[Known], path: Optional[Path], s: float, v: float, want: float, side: float,
             dt: float, kerb: Optional[Callable[[float, float], float]] = None,
             far: Optional[Callable[[float, float], float]] = None,
             stop_ahead: float = math.inf, line_ahead: float = math.inf,
             lines: Optional[np.ndarray] = None,
             pace: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Decision:
        """One control period.

        ``known`` are the road users the driver knows of, about the car (``src.sim.truth``),
        and ``path`` the road's own line ahead of it (not as this has eased it over).  The
        car is at station ``s`` doing ``v``, and would do ``want``.  ``side`` is -1 where
        traffic keeps right.  ``kerb(s0, s1)`` is the least room
        from the road's line to a kerb on the car's own side over a stretch, and ``far(s0, s1)`` to the
        paved edge across the road (None: not known, and the car keeps to the road's middle lanes).  ``stop_ahead`` is
        how far on the plan stops the car anyway (a stop sign, a red light): nothing beyond it
        is the car's to meet yet.  ``line_ahead`` is how far on the next stop line is, whatever
        it shows (nothing, while the car still stands at one): the place to wait for whatever is
        crossing beyond it.  ``lines`` are the stop lines others must stop at now (stop signs,
        lights not green), about the car as ``(ahead, left, the way each faces)``.  ``pace`` is
        the speed the road itself allows ahead, as ``(metres ahead, speed)``: its limit and bends.
        """
        self._dt = float(dt)
        g = self.gains
        self._clock += dt
        self.cannot_stop, self.weighed = False, 0
        if self.nudge is not None and self.nudge.done(s):
            self.nudge, self._side, self._why = None, 0.0, ""
        if self.nudge is None or (self._passing is not None and s > self._passing[2]):
            self._passing = None
        self.reason = self._why if self.nudge is not None else ""
        sc = None if known is None or path is None or not len(known.uid) else self._understand(
            known, path, s, v, want, stop_ahead, lines, pace, kerb, side)
        if sc is None:
            self._trouble = self._blocked = 0.0
            self._release(None, None, s, v, dt)
            return Decision(self.nudge, self._steady({}, set(), s), self._pass_cap(s, v))
        if self.nudge is None:
            self._tight = False
        self._rolling &= set(int(u) for u in sc.uid)
        self._tight_now = self._tight or self._blocked >= g.patience
        if self._tight_now:
            # Stood behind it a while with no way round: by it at a crawl, with the least air
            # that misses it (and the kerb, the paved edge), rather than waiting there for good.
            tight = sc.fixed & ~sc.low
            sc.least = np.where(tight, np.minimum(sc.least, g.tight_air), sc.least)
            sc.margin = np.where(tight, np.minimum(sc.margin, g.tight_air), sc.margin)
        on_line = self._meets(sc, sc.ego, line=True)
        self._release(sc, on_line, s, v, dt)
        laid = self._laid(s, sc.ego)
        air, first = self._air(sc, on_line, laid)
        joining = self._joining(sc, laid)
        clash = air < sc.margin
        # A bird in the way: slowed for and given a chance to fly off before it is gone round.
        bird_cap, bird_stops, waiting = self._birds(sc, on_line, clash, s, v, dt)
        clash = clash & ~waiting
        if not clash.any():
            self._trouble = self._blocked = 0.0
            cap = self._pass_cap(s, v)
            if bird_cap is not None:
                cap = bird_cap if cap is None else min(cap, bird_cap)
            return Decision(self.nudge, self._steady(bird_stops, set(), s), cap, joining=joining)
        self._trouble += dt
        settled = self._trouble >= g.settle - 1e-9 or self.nudge is not None or bool(self._held)
        # 1. Move the line over, for what is not itself moving across the road.  How far goes
        # by what it is for: for something merely close, a little, within the car's own lane;
        # out of the lane only for what the car would otherwise run into.
        # Only junk and potholes in the way: one smooth curve through them all, as small a
        # detour as it can be and as little over the middle of the road (``weave.py``); none
        # that fits, and the car slows and waits behind them.
        junk = sc.fixed
        # (Something coming the other way as well is no reason for a cruder answer: the curve
        # is fitted to keep clear of it too.  Sliding over "to make room" for it instead took
        # the car up to the junk with no way past, and hard on the brakes.)
        coming = (sc.kind == VEHICLE) & (sc.speed < -1.0) & ~sc.crossing
        moved = (clash & ~sc.crossing).any() and settled
        # (Nor is someone on the sidewalk the car is only slowing a little to pass: with them
        # about, the potholes on the way went unseen until they were under the wheels.  The
        # curve goes no nearer anyone than the line as it is.)
        mild = isin(sc.kind, _PEOPLE) & (air >= sc.least)
        # (Nor, part way along such a curve, is something coming the other way a reason to drop
        # it for a plain move over: the curve is fitted again, to them both.  Turn about, a
        # step each, the two had the line jumping from one side of the lane to the other.)
        fitted = moved and ((clash & junk).any() or isinstance(self.nudge, Weave)) \
            and not (clash & ~sc.crossing & ~junk & ~coming & ~mild).any()
        if fitted:
            if self._weave(sc, s, v, side, kerb, far, laid):
                laid = self._laid(s, sc.ego)
                air, first = self._air(sc, on_line, laid)
                clash = air < sc.margin
                moved = False
            else:
                moved = bool((clash & ~sc.crossing & ~junk).any())
        if moved:
            room = self._room(sc, clash & ~sc.crossing, first)
            bare, _ = self._air(sc, on_line, np.zeros(len(sc.ego)))
            in_the_way = (~sc.crossing & (bare < sc.least)).any()
            target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room,
                                     within=None if in_the_way else g.in_lane)
            # (Standing still: junk, and an animal stood in the road, which is gone round in the
            # next lane like junk rather than waited behind until it pleases to move.)
            still = clash & (sc.fixed | ((sc.kind == ANIMAL) & ~sc.crossing & (np.abs(sc.speed) < 1.0)))
            if (self._passing is not None and target is not None and self._side != 0.0
                    and np.sign(target) != self._side):
                # Already going round junk on one side: kept to it, slower if it must be, rather
                # than swapped for the other at the last moment.
                kept = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room, squeeze=True)
                if kept is not None and np.sign(kept) == self._side:
                    target = kept
            if target is None and still.any():
                # Junk with not quite all the room wanted beside it: by it slowly, in the car's own
                # half of the road where it can be, before going out over the middle.
                target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room, squeeze=True)
            if target is None and in_the_way and still.any():
                # Standing in the road and filling the lane: round it in the next lane, if that is clear.
                target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room,
                                         cross_most=self._across(far, s, v, sc.ego))
            if target is None and (clash & ~sc.crossing & (sc.speed < -1.0)).any():
                # Coming at the car, and no clearing it: as far over as the road allows, while it stops.
                target = self._way_round(sc, sc.ego, float(laid[0]), side, s, v, kerb, room, most=True)
            if target is not None:
                self._aim(sc, clash & ~sc.crossing, s, v, target, float(laid[0]), room, side=side)
                laid = self._laid(s, sc.ego)
                air, first = self._air(sc, on_line, laid)
                clash = air < sc.margin
        if self.nudge is not None and clash.any():
            # Moved over, and now in the way of something the road's own line is clear of (an
            # oncoming car that was out of sight when the line was laid): the move is given up.
            # Back in its lane the car slows for what it was going round instead.
            bare = np.zeros(len(sc.ego))
            air0, first0 = self._air(sc, on_line, bare)
            # (Not for junk or a pothole: the curve through those was fitted to them all.)
            if (clash & (air0 >= sc.margin) & ~junk).any():
                here = float(self.nudge.sample(s)[0])
                length = float(self._length(-here, v, self._room(sc, clash & (air0 >= sc.margin) & ~junk, first), False))
                self.nudge = Nudge(start_s=s, start_offset=here, offset=0.0, length=length, back_s=s + length,
                                   back_length=6.0)
                self._why = self.reason = "back into lane for oncoming traffic"
                part = clip(sc.ego / max(length, 1e-6), 0.0, 1.0)
                laid = here * (1.0 - part * part * (3.0 - 2.0 * part))
                air, first = self._air(sc, on_line, laid)
                # What is still in the way once back: only what the road's own line meets.
                clash = (air < sc.margin) & (air0 < sc.margin)
                air, first = np.where(clash, air0, air), np.where(clash, first0, first)
        # 2, 3. Slow to pass, or stop short; at once if it is urgent.
        stops: Dict[int, float] = {}
        urgent: Set[int] = set()
        cap: Optional[float] = self._pass_cap(s, v)
        worst = 0.0
        for i in np.flatnonzero(clash):
            k = int(first[i])
            near = float(sc.a_lo[i, k]) + g.fore
            if near < -0.5:
                continue                                    # beside or behind the front of the car
            who, kind = int(sc.uid[i]), int(sc.kind[i])
            if air[i] >= sc.least[i]:
                # Room to go by, but not at this speed.
                table = ((g.people_margin, g.people_speed) if kind in _PEOPLE else
                         (g.animal_margin, g.animal_speed) if kind == ANIMAL else
                         (g.parked_margin, g.parked_speed) if sc.parked[i] else (g.slow_margin, g.slow))
                by = float(np.interp(air[i], *table)) + max(float(sc.speed[i]), 0.0)
                if max(v, float(sc.pace[i])) > by:
                    ask = -min((v * v - by * by) / (2.0 * max(near - g.gap, 1.0)), g.ease_decel)
                    if cap is None or ask < cap:
                        cap = ask
                    if not self.reason:
                        self.reason = "slowing to pass " + ("someone" if kind in _PEOPLE else "an animal" if kind == ANIMAL else
                                                            "a parked vehicle" if sc.parked[i] else "something in the road")
                continue
            if who in self._rolling or (self._tight_now and sc.fixed[i] and sc.flat is not None and sc.flat[i]
                                        and self._blocked >= g.patience and not self._tight):
                self._rolling.add(who)
                # Waited, and no way round it even with the least air: something this low (a
                # plank across the lane, a tarp, a branch) is rolled over at a crawl, as anyone
                # would, rather than waited behind for good.  (Striking it still costs.)
                if v > g.roll_speed:
                    ask = -min((v * v - g.roll_speed ** 2) / (2.0 * max(near, 1.0)), g.ease_decel)
                    cap = ask if cap is None else min(cap, ask)
                elif cap is None or cap > 0.3:
                    cap = 0.3
                self.reason = "rolling slowly over something in the road"
                continue
            if sc.low[i]:
                # A pothole or something flat that cannot be missed: never stopped for.  Eased
                # down for and rolled over; that costs a little, standing in the road more.
                # (Only a little slower than the road: nearly stopped for a pothole is a worse
                # thing to be than shaken.)
                over = max(g.low_over, 0.8 * want)
                if v > over:
                    ask = -min((v * v - over * over) / (2.0 * max(near, 1.0)), g.ease_decel)
                    cap = ask if cap is None else min(cap, ask)
                    if not self.reason:
                        self.reason = "slowing for something in the road"
                continue
            # (Short of junk by enough to steer round it from a standstill, once the way is clear.)
            gap = g.gap
            if sc.fixed[i]:
                # (The wider the thing, the further over the car must get to pass it, and the
                # more road that takes from a standstill: stopped the usual way short of a
                # hole as wide as the lane, it pulled out and could not make the turn.)
                over = min(float(sc.bare_hi[i, 0]) + g.car_half + 0.3 - float(laid[0]),
                           float(laid[0]) - (float(sc.bare_lo[i, 0]) - g.car_half - 0.3))
                gap = max(g.thing_gap, math.sqrt(4.0 * max(over, 0.0) / g.pull_out_bend) + 1.5)
            stop = max(near - gap, 0.0)
            if sc.crossing[i]:
                # Waited for at the stop line, not out in the junction.
                if 0.0 <= line_ahead < near:
                    stop = min(stop, line_ahead)
            needed = v * v / (2.0 * max(stop, 0.3))
            if sc.crossing[i] and needed > g.pass_decel and not self._touches(sc, i, on_line[i], laid):
                # Only too close in time for manners, and too near to give way to gently: the
                # car goes on ahead of it.  Hard braking is for what it would otherwise hit.
                if kind in _PEOPLE or kind == ANIMAL:
                    # ...but not at full speed across the front of someone walking into the
                    # road (or an animal: it may turn back): eased off, as for anyone it passes
                    # with less air than it likes.
                    table = (g.people_margin, g.people_speed) if kind in _PEOPLE else (g.animal_margin, g.animal_speed)
                    by = float(np.interp(max(float(air[i]), 0.0), *table))
                    if max(v, float(sc.pace[i])) > by:
                        ask = -min((v * v - by * by) / (2.0 * max(near - g.gap, 1.0)), g.ease_decel)
                        cap = ask if cap is None else min(cap, ask)
                        if not self.reason or self.reason.startswith("going round"):
                            self.reason = "slowing for " + ("someone crossing" if kind in _PEOPLE else "an animal")
                continue
            stops[who] = stop
            if needed > worst or not self.reason:
                worst = max(worst, needed)
                verb = "braking hard for " if needed > g.emergency else (
                    "giving way to " if sc.crossing[i] else "stopping for ")
                self.reason = verb + ("a parked vehicle" if sc.parked[i] else _WHAT.get(kind, "someone in the road"))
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
            # (Only junk in the way: swerved round if that misses it and keeps the car on the
            # road; otherwise braked for in a straight line and struck.  It is the least of
            # what can be hit, and a swerve that fails is worse than the junk.)
            whom = np.flatnonzero(clash)
            junk_only = bool(whom.size) and bool(np.all(sc.fixed[whom]))
            target = self._way_round(sc, braking, here, side, s, v, kerb, room, swerve=True, must_fit=junk_only)
            if target is not None:
                self._aim(sc, clash, s, v, target, here, room, swerve=True, side=side)
        if not settled and not urgent:
            stops, cap = {}, None
        behind_junk = any(sc.fixed[i] and not sc.low[i] and int(sc.uid[i]) in stops for i in range(len(sc.uid)))
        self._blocked = self._blocked + dt if behind_junk and v < 0.5 else 0.0
        stops.update(bird_stops)
        if bird_cap is not None:
            cap = bird_cap if cap is None else min(cap, bird_cap)
        if self._bird_passing and self.reason == "going round an animal":
            self.reason = "going slowly round a bird"
            if self._why == "going round an animal":
                self._why = self.reason
        return Decision(self.nudge, self._steady(stops, urgent, s), cap, joining)

    def _birds(self, sc: _Scene, on_line: np.ndarray, clash: np.ndarray, s: float, v: float,
               dt: float) -> Tuple[Optional[float], Dict[int, float], np.ndarray]:
        """Birds standing in the way.  Most fly off as a car comes up slowly; one that will not is
        gone round, slowly, once it has had its chance.

        Returns a cap on acceleration, where to stop for each still being waited on, and which
        of the scene those are (to be left out of going round, for now)."""
        g = self.gains
        waiting = np.zeros(len(sc.uid), dtype=bool)
        self._bird_passing = False
        if not sc.bird.any():
            self._bird_wait.clear()
            return None, {}, waiting
        # In the way on the road's own line: whatever the line has been moved to since.
        bare, first = self._air(sc, on_line, np.zeros(len(sc.ego)))
        cap: Optional[float] = None
        stops: Dict[int, float] = {}
        seen = set()
        for i in np.flatnonzero(sc.bird & (bare < sc.margin)):
            near = float(sc.a_lo[i, int(first[i])]) + g.fore
            if near < -0.5:
                continue
            who = int(sc.uid[i])
            seen.add(who)
            close = near < g.bird_near
            if close and v < g.bird_creep + 1.0:
                self._bird_wait[who] = self._bird_wait.get(who, 0.0) + dt
            had = self._bird_wait.get(who, 0.0) >= g.bird_wait
            by = g.bird_pass if had else (g.bird_creep if close else g.bird_approach)
            if v > by:
                # Down to it by the time the car is near (or level, once it is going round).
                to = max(near - (0.0 if had else g.bird_near), 1.0) if not close else max(near - g.bird_gap, 1.0)
                ask = -min((v * v - by * by) / (2.0 * to), g.pass_decel)
                cap = ask if cap is None else min(cap, ask)
            if had:
                self._bird_passing = True
                if not self.reason:
                    self.reason = "going slowly round a bird"
                continue
            waiting[i] = True
            stops[who] = max(near - g.bird_gap, 0.0)
            if not self.reason:
                self.reason = "waiting for a bird to fly off" if close else "slowing for a bird"
        for who in list(self._bird_wait):
            if who not in seen:
                del self._bird_wait[who]
        return cap, stops, waiting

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
            # (A line already on its way back, and most of the way by when a fresh one would be, is left
            # alone.  Laid again from where the car is, it begins level where the old one was
            # sloping: a kink, and the wheel snatched; and again a second later, all the way in.)
            ahead = [abs(float(self.nudge.sample(s + f * length)[0])) for f in (0.25, 0.5, 0.75, 1.0)]
            # (On its way back for good, that is: nowhere further out from here to its end.)
            rest = max(abs(float(self.nudge.sample(x)[0])) for x in np.linspace(s, self.nudge.back_s, 12))
            if max(max(ahead), rest) <= abs(here) + 0.05 and ahead[3] <= 0.1 + 0.3 * abs(here):
                self._idle = 0.0
                return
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
                   within: Optional[float] = None, cross_most: Optional[float] = None,
                   squeeze: bool = False, must_fit: bool = False) -> Optional[float]:
        """Where to put the line to clear everything, or None if nowhere does.

        ``cross_most`` lets it go that far towards the middle (round something filling the lane).
        ``within`` keeps it that near the road's own line (the car in its lane), and then the
        place that gives the most room is taken even if it is not all the room wanted: the
        rest is made up by slowing.  ``squeeze`` does that too, without keeping to the lane.

        The least far over that fits; towards the middle costs a little more, and the other
        side from before more still.  A swerve takes open road if there is any, and failing
        that what does least harm: people before property before junk.  ``must_fit``: a swerve
        only to a place on the road that clears everything (for junk: it is not worth leaving
        the road for, nor a swerve that strikes it all the same).
        """
        g = self.gains
        own, cross = (g.swerve_reach, g.swerve_reach) if swerve else (g.max_own, cross_most or g.max_cross)
        on_road = math.inf                 # how far towards its own side keeps the car off the kerb
        if kerb is not None:
            ahead = max(float(ego[-1]), 30.0) + nudge_length(g.max_own, v, g.lat_accel)
            if squeeze and math.isfinite(room):
                # Round junk the car is over only until its tail is by and it has eased back.
                ahead = min(ahead, room + 2.0 * g.car_len + nudge_length(g.max_own, v, g.thing_lat_accel))
            on_road = max(kerb(s, s + ahead) - g.car_half - (g.kerb_squeeze if squeeze else g.kerb_margin), 0.0)
        if swerve:
            # Only as far over as the car can get before it is there.
            reachable = g.swerve_lat_accel * (room / max(v, 1.0)) ** 2 / 5.77
            if must_fit:
                own = min(own, on_road)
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
        if swerve:
            # (From where the line is now, not from the road's own: part way through a swerve
            # there is less road left to move in, and reckoned from the middle the place to
            # swerve to came back towards what was being swerved round.)
            near, far_over = here - reachable, here + reachable
            if self.nudge is not None:
                # (...and as far as the line already laid goes: that move is under way.)
                near, far_over = min(near, float(self.nudge.offset)), max(far_over, float(self.nudge.offset))
            lo, hi = max(lo, near), min(hi, far_over)
        places = np.arange(math.ceil(lo / g.step - 1e-9), math.floor(hi / g.step + 1e-9) + 1) * g.step
        if places.size == 0:
            return None
        # The line is laid along the road: how far over the car is follows from how far it has gone.
        part = clip(ego[None, :] / self._length(places - here, v, room, swerve)[:, None], 0.0, 1.0)
        d = here + (places[:, None] - here) * part * part * (3.0 - 2.0 * part)
        if self.nudge is not None and not swerve:
            # The place already taken is judged by the line as it is laid, not as a fresh move
            # from here: begun in good time, that move is not made any steeper by getting nearer.
            kept = np.abs(places - self.nudge.offset) < 0.5 * g.step
            d[kept] = self._laid(s, ego)
        air, _ = self._air(sc, self._meets(sc, ego, line=False), d)
        need = np.full(len(sc.margin), g.swerve_margin) if swerve else sc.margin
        fits = (air >= need[None, :]).all(axis=1)
        if must_fit and not fits.any():
            return None
        if (swerve and not must_fit) or (most and not fits.any()):
            # What matters, in order: people; then property (vehicles, and what is beyond the
            # kerb: the sidewalk, signs, buildings); then, when there are any, animals; then junk
            # (cones, barrels, bins).  A place that spares the higher is taken over any that does
            # not, whatever it costs the lower; open road, and the least move, when there is any.
            short = air - need[None, :]

            def spared(which: np.ndarray) -> np.ndarray:
                return np.minimum(np.where(which[None, :], short, np.inf).min(axis=1), 0.0)

            people, vehicles, animals = isin(sc.kind, _PEOPLE), sc.kind == VEHICLE, sc.kind == ANIMAL
            off_road = np.maximum(side * places - on_road, 0.0)
            worth = (1e6 * spared(people) + 1e3 * np.minimum(spared(vehicles), -off_road) + 30.0 * spared(animals)
                     + spared(~people & ~vehicles & ~animals) - 1e-3 * np.abs(places))
            return float(places[int(np.argmax(worth))])
        if not fits.any() and (within is not None or squeeze):
            # No place in the lane gives all the room wanted: the one that gives most, as long
            # as it takes none from a vehicle and leaves everyone the least they may be passed with.
            vehicle = sc.kind == VEHICLE
            # (Once round on one side, a little less than that still keeps it there: seen a
            # shade differently from one moment to the next, it does not swap sides.)
            least = sc.least[None, :] - np.where(self._side * np.sign(places) > 0.0, g.hold_side, 0.0)[:, None]
            ok = ((air >= need[None, :]) | ~vehicle[None, :]).all(axis=1) & (air >= least).all(axis=1)
            if not ok.any():
                return None
            short = np.where(vehicle[None, :], np.inf, air - need[None, :]).min(axis=1)
            worth = np.where(ok, short - 0.05 * np.abs(places), -np.inf)
            if self._side != 0.0 and (ok & (np.sign(places) == self._side)).any():
                # Going round on one side already: kept to it.
                worth = np.where(np.sign(places) == self._side, worth, -np.inf)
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
             here: float, room: float, swerve: bool = False, side: float = -1.0) -> None:
        """Lay the line over to ``target``, to hold until the car is past them all, then back."""
        g = self.gains
        ego = sc.ego
        clear_of = s
        for i in np.flatnonzero(round_whom):
            # Where the front of the car is when it is well past it (the further it has to go, the later).
            past = np.flatnonzero(ego >= sc.middle[i] + sc.half[i] + g.clear)
            clear_of = max(clear_of, s + float(ego[past[0]] if past.size else ego[-1] + g.clear))
        rows = np.flatnonzero(round_whom)
        junk = not swerve and rows.size > 0 and bool(np.all(sc.fixed[rows]))
        current = self.nudge
        if current is not None and abs(current.offset - target) < g.replan and not swerve:
            if junk:
                far = max(float(np.max(sc.middle[rows, 0] + sc.half[rows, 0])), 0.0)
                current.back_s = max(current.back_s, s + far + g.car_len + g.thing_after)
                if self._passing is not None:
                    self._passing = (self._passing[0], self._passing[1], max(self._passing[2], s + far))
            else:
                current.back_s = max(current.back_s, clear_of)       # the same place, for longer
            return
        if abs(target) < 1e-6 and current is None:
            return
        if junk:
            # It is not going anywhere: no need to move early, nor to stay out long.  Slowed a
            # little for it (more if that means going out over the middle), a short jog that is
            # done just short of it, and back as soon as the tail of the car is by.
            near = max(float(np.min(sc.middle[rows, 0] - sc.half[rows, 0])), 0.0)
            far = max(float(np.max(sc.middle[rows, 0] + sc.half[rows, 0])), 0.0)
            pace = float(np.min(sc.pace[rows]))
            over = -side * target > g.in_lane + 0.5
            speed = min(pace, max(g.thing_pass_least, (g.thing_pass_cross if over else g.thing_pass) * pace))
            # ...as far as the car can be slowed before it gets there.
            speed = max(speed, math.sqrt(max(v * v - 2.0 * g.ease_decel * max(near - g.thing_lead, 0.0), 0.0)))
            length = nudge_length(target - here, speed, g.thing_lat_accel)
            fits = near - g.thing_lead
            if fits < length:
                length = max(fits, nudge_length(target - here, max(v, speed), 2.0 * g.thing_lat_accel, least=2.0))
            start = s + max(fits - length, 0.0)
            back = s + far + g.car_len + g.thing_after
            self.nudge = Nudge(start_s=start, start_offset=here, offset=target, length=length,
                               back_s=max(back, start + length), back_length=nudge_length(target, speed, g.thing_lat_accel))
            self._passing = (speed, s + near, s + far)
        else:
            length = float(self._length(target - here, v, room, swerve))
            # Eased back at the speed the car will be doing by then: pulling away it is going faster.
            self.nudge = Nudge(start_s=s, start_offset=here, offset=target, length=length,
                               back_s=max(clear_of, s + length), back_length=nudge_length(target, max(v, float(self._speed_at(v, clear_of - s))), g.lat_accel))
            self._passing = None
        self._side = float(np.sign(target))
        kinds = sc.kind[round_whom]
        self._why = ("swerving round " + ("someone" if isin(kinds, _PEOPLE).any() else
                                          "an animal" if (kinds == ANIMAL).any() else "something") if swerve else
                     "making room for oncoming traffic" if ((kinds == VEHICLE) & (sc.speed[round_whom] < -1.0)).any() else
                     "keeping clear of a vehicle" if (kinds == VEHICLE).any() else
                     "going round someone" if isin(kinds, _PEOPLE).any() else
                     "going round an animal" if (kinds == ANIMAL).any() else
                     "going round something in the road")
        self.reason = self._why

    def _weave(self, sc: _Scene, s: float, v: float, side: float, kerb, far, laid: np.ndarray) -> bool:
        """Lay one curve through everything standing in the road ahead; False if none fits."""
        g = self.gains
        still = sc.fixed
        # (Along the path as the rest of the decider takes them: with a little to spare either end.)
        # (...and a time step's travel more, as the decider looks a step at a time.)
        # (At the speed it will be doing when it gets to each: pulling out from a standstill it
        # is quicker by then than now, and a curve that came over only just in time by today's
        # speed was found, a step at a time, to be too near; the car stood where it was.)
        pad = np.maximum(np.maximum(v, 1.0), np.minimum(sc.pace, 5.0)) * g.tick
        # (...and quicker again by the time it is past: the line is not brought back in until
        # the back of the car is well clear, at the speed it will be leaving at.)
        leaving = np.sqrt(np.maximum(v, np.minimum(sc.pace, 5.0)) ** 2
                          + 2.0 * 2.0 * (np.maximum(sc.a_hi[:, 0], 0.0) - np.maximum(sc.a_lo[:, 0], 0.0) + g.car_len + 3.0))
        near_end, far_end = sc.a_lo[:, 0] - pad, sc.a_hi[:, 0] + np.maximum(pad, np.minimum(leaving, np.maximum(float(np.max(sc.pace)), 9.0)) * g.tick)
        # (Those near enough to steer for now: what is a street further on is fitted to when it
        # is nearer, and the road between here and there, a junction say, takes no room from this.)
        rows = np.flatnonzero(still & (far_end + g.car_len > 0.0) & (near_end < 6.0 * max(v, 3.0) + 20.0))
        # What the line as it is clears already keeps the air it has (seen a shade differently
        # it is not suddenly in the way); and something low the car is all but on, that the
        # line does not miss, is past helping: rolled over, and left out.
        now, _ = self._air(sc, self._meets(sc, sc.ego, line=True), laid)
        soon = near_end < max(v, 2.0) * 1.0 + 2.0
        every = rows[sc.low[rows]]
        rows = rows[~(sc.low[rows] & soon[rows] & (now[rows] < 0.03))]
        if not rows.size:
            return False
        # (The air it had when the car first came that near, and no less after: taken afresh
        # from each new curve, it shrank a little every time until the car stopped beside it.)
        room = np.full(len(now), np.inf)
        granted = {}
        # (Only for what the line misses: something the car is headed straight at has no air to
        # keep, and a curve fitted with none round it was one the car then stood behind for good.)
        for i in rows[soon[rows] & np.isfinite(now[rows])]:
            who = int(sc.uid[i])
            if who in self._granted or now[i] > 0.02:
                granted[who] = room[i] = self._granted.get(who, max(float(now[i]) - 0.01, 0.0))
        self._granted = granted
        # Slowed a little for what stands up in the road (not for what the wheels need only
        # miss), as far as the car can be slowed before it gets there.
        pace = float(np.min(sc.pace[rows]))
        tall = rows[~sc.low[rows] & ~sc.parked[rows]]       # (nor for a parked car the lane has room beside)
        near = max(float(np.min(near_end[tall] if tall.size else near_end[rows])), 0.0)
        slowest = math.sqrt(max(v * v - 2.0 * g.ease_decel * max(near - g.thing_lead, 0.0), 0.0))
        speed = max(min(pace, max(g.thing_pass_least, g.thing_pass * pace)), slowest) if tall.size else pace
        shape = Shape(step=g.weave_step, car_half=g.car_half, car_len=g.car_len, track_inner=g.track_inner,
                      lat_most=g.weave_lat_most)
        stretch = float(np.max(far_end[rows])) + g.car_len + 8.0
        # (The road as far as the curve runs: a junction well beyond it takes no room from it.)
        cross = self._across(far, s, v, sc.ego, reach=stretch)
        cross_tight = self._across(far, s, v, sc.ego, reach=stretch, margin=0.0)
        if (sc.athwart & (sc.middle[:, 0] + sc.half[:, 0] > 0.0)).any():
            # Not out towards a vehicle turning ahead (the other lane is one of the places it may
            # end up): within its own lane only, and well short of the middle.
            cross = min(cross, max(shape.lane_half - g.car_half - 0.3, -side * float(laid[0]), 0.0))
            cross_tight = min(cross_tight, cross)
        here = float(laid[0])
        slope = float(self.nudge.sample(s)[1]) if self.nudge is not None else 0.0
        before = self._laid(s, np.arange(0.0, 300.0, shape.step)) if self.nudge is not None else None
        others = ~still
        meets = self._meets(sc, sc.ego, line=False)
        within = max(shape.lane_half - g.car_half, 0.0)
        # Nor is anything lying in the road worth going nearer to people for: no curve that
        # leaves them less air than the line as it is does, short of plenty.
        people = others & isin(sc.kind, _PEOPLE)
        was, _ = self._air(sc, meets, laid)
        plenty = float(np.interp(v, [3.0, 15.0], [1.0, 2.0]))

        coming = np.flatnonzero(others & (sc.kind == VEHICLE) & (sc.speed < -1.0) & (sc.a_hi[:, 0] > 0.0))

        def back_in_time(found, pass_at: float) -> bool:
            """Whether a curve out over the middle has the car back in its lane, with time to
            spare, before anything coming the other way gets there.  (Reckoned at the speed it
            will pass at, not the speed it is doing now: slowed for the junk it took longer,
            and the gap it set out for had shut by the time it was alongside.)"""
            out = np.flatnonzero(-side * found[0] > within + 0.05)
            if not coming.size or not out.size or -side * here > within + 0.05:
                return True                                 # (already out there: seen through)
            e0, e1 = out[0] * shape.step, out[-1] * shape.step + g.car_len
            takes = e1 / max(0.5 * (v + min(pass_at, found[2])), 2.0) + g.back_spare
            reach = -side * float(np.max(-side * found[0])) # how far over it goes
            for i in coming:
                beside = (sc.bare_lo[i, 0] - g.car_half < reach) if side < 0.0 else (sc.bare_hi[i, 0] + g.car_half > reach)
                if beside and sc.a_lo[i, 0] + sc.speed[i] * takes < e1 and sc.a_hi[i, 0] > e0 - g.car_len:
                    return False
            return True

        # Where the line may go to before it is nearer than it should be to something coming the
        # other way that will be alongside while the car is among these.
        oncoming_edge = math.inf if side < 0.0 else -math.inf
        for i in coming:
            if sc.a_lo[i, 0] + sc.speed[i] * (stretch / max(v, 2.0)) > stretch:
                continue                                    # not here until the car is past them all
            if side < 0.0:
                oncoming_edge = min(oncoming_edge, float(sc.bare_lo[i, 0]) - g.car_half - float(sc.margin[i]) - g.weave_spare)
            else:
                oncoming_edge = max(oncoming_edge, float(sc.bare_hi[i, 0]) + g.car_half + float(sc.margin[i]) + g.weave_spare)

        outmost = [0.0]                                      # how far towards the middle the firm curve goes
        fitted = {}                                          # (the same curve asked for twice is fitted once)

        def fit_once(blocks, lo, hi, pass_at):
            key = (tuple((b.a_lo, b.a_hi, b.b_lo, b.b_hi, b.margin, b.low) for b in blocks), lo, hi, pass_at)
            if key not in fitted:
                fitted[key] = fit(blocks, here, slope, lo, hi, pass_at, side, shape, before)
            return fitted[key]

        def solve(use: np.ndarray, band: Optional[Tuple[float, float]], wide: bool = False):
            """A curve past ``use``, kept inside ``band`` if given (and inside the car's own lane,
            unless ``wide``); None if there is none."""
            # (A trim keeps to the car's own lane, or to as far out of it as the curve round
            # what stands in the road already goes: with a parked car to pass further on, no
            # trim "inside the lane" fitted at all, and every pothole before it was taken.)
            limits = (cross, min(cross, within)) if band is None else \
                (cross if wide else min(cross, max(within, outmost[0])),)
            # Part way round it already: the same side of it, while that still fits.  (A gap
            # opening on the other side had the car give up a squeeze past half made, for a
            # turn it was by then too close to make.)
            first = use[~sc.low[use]]
            first = int(first[np.argmin(near_end[first])]) if first.size else None

            def which(curve: np.ndarray) -> float:
                k0 = int(max(near_end[first], 0.0) / shape.step)
                k1 = max(int(max(far_end[first] + g.car_len, 0.0) / shape.step), k0) + 1
                at = curve[k0:k1] if k0 < len(curve) else curve[-1:]
                return float(np.sign(float(np.mean(at)) - 0.5 * float(sc.bare_lo[first, 0] + sc.bare_hi[first, 0])))

            keep = which(before) if first is not None and isinstance(self.nudge, Weave) and before is not None \
                and near_end[first] < 15.0 else None
            other = None
            # With the air wanted at the speed it passes at; failing that, at a crawl with no more than
            # the least (and the kerb closer); and out over the middle only if that is clear.
            # (...and between the two, slower by steps: a parked car is passed nearer at a lower
            # speed, and that is the room to give up first when something is coming the other way.)
            levels = [(False, speed, False)]
            if band is None:
                # (Set speeds, not shares of the speed it is doing: a share of that, taken afresh
                # each time, came to less and less until the car stood beside what it was passing.)
                levels += [(False, slower, False) for slower in (9.0, 6.0, 4.0, 2.5)
                           if slower < speed - 0.5 and slower >= slowest - 0.5]
                levels += [(True, g.slow[0], False)]
                if self._tight_now:
                    # Having waited: the least air, the edge of the room (it keeps its own from a wall).
                    levels += [(True, g.slow[0], True)]
            for crawl, pass_at, tight in levels:
                if crawl and slowest > max(g.slow[0], 3.0) + 0.5:
                    # (A curve for a crawl is no use to a car that cannot be down to one by
                    # then: it was driven at three times the speed, wide of its line, into
                    # what it was meant to squeeze past.  The car slows; it will fit later.)
                    continue
                air = float(np.interp(pass_at, g.slow, g.slow_margin))
                wide = float(np.interp(pass_at if crawl or pass_at < speed else min(pace, max(v, pass_at)),
                                       g.parked_speed, g.parked_margin))
                spare = g.weave_spare
                if tight:
                    air = wide = g.tight_air
                    spare = 0.0
                blocks = [Block(float(near_end[i]), float(far_end[i]), float(sc.bare_lo[i, 0]), float(sc.bare_hi[i, 0]),
                                min(((0.6 if crawl else 1.0) * g.low_margin if sc.low[i] else
                                     wide if sc.parked[i] else air) + spare,
                                    float(room[i])),
                                bool(sc.low[i])) for i in use]
                own = g.max_own
                if kerb is not None:
                    # As far towards its own side as the paving goes, shoulder and all: round junk
                    # the car may use a wide paved shoulder.  (Held to max_own, a branch across the
                    # lane with a shoulder beside it to spare was waited behind for good.)
                    paved = kerb(s, s + stretch)
                    own = min(g.round_across if math.isfinite(paved) else g.max_own,
                              max(paved - g.car_half - (0.0 if tight else g.kerb_squeeze if crawl else g.kerb_margin), 0.0))
                bounds = limits
                if tight:
                    bounds = tuple(cross_tight if limit == cross else min(cross_tight, limit) for limit in limits)
                # (Failing all else, no nearer the kerb than it is now: round the other way.)
                for limit, kerbward in [(limit, own) for limit in bounds] + [(bounds[0], min(own, max(side * here, 0.0)))]:
                    lo, hi = sorted((side * kerbward, -side * limit))
                    # (No nearer anything coming the other way than the air it is owed: with a
                    # parked car on the one hand and that on the other, the place between.)
                    if side < 0.0:
                        hi = min(hi, max(oncoming_edge, min(here, 0.0)))
                    else:
                        lo = max(lo, min(oncoming_edge, max(here, 0.0)))
                    if lo > hi:
                        continue
                    if band is not None:
                        lo, hi = max(lo, band[0]), min(hi, band[1])
                        if lo > hi:
                            continue
                    found = fit_once(blocks, lo, hi, pass_at)
                    if found is None:
                        continue
                    if band is None and found[2] < slowest - 0.5:
                        # (A curve that can only be driven slower than the car can be down to by
                        # then is no way round: seen 20 m off at 60 mph at night, a bag had the
                        # line 2 m over in half a second, the wheel thrown one way and the other,
                        # the bag struck all the same and the car off into a wall.  Nor is it
                        # looked for again at this speed with other room: that is as sharp.  A trim
                        # for potholes is held to its speed below, as it was.)
                        break
                    if keep is not None and which(found[0]) != keep:
                        other = other or found      # (the other way round it: only failing this one)
                        continue
                    ahead = np.interp(sc.ego, np.arange(len(found[0])) * shape.step, found[0], right=0.0)
                    clear, _ = self._air(sc, meets, ahead)
                    if (clear[others] >= np.minimum(sc.margin[others], was[others]) - 0.02).all() and \
                            (clear[people] >= np.minimum(was[people], plenty) - 0.02).all() and \
                            back_in_time(found, pass_at):
                        if tight:
                            self._tight = True
                        return found
            if other is not None:
                ahead = np.interp(sc.ego, np.arange(len(other[0])) * shape.step, other[0], right=0.0)
                clear, _ = self._air(sc, meets, ahead)
                if (clear[others] >= np.minimum(sc.margin[others], was[others]) - 0.02).all() and \
                        (clear[people] >= np.minimum(was[people], plenty) - 0.02).all() and \
                        back_in_time(other, other[2]):
                    return other
            return None

        # What stands up in the road (junk, a parked vehicle) shapes the line.  A pothole only
        # trims it: a small correction inside the lane where that costs nothing (no leaving the
        # lane for the barrels of a closed one or for traffic, no slowing to make the turn);
        # where it would take more than that, it is rolled over, a little slower.
        firm, holes = rows[~sc.low[rows]], rows[sc.low[rows]]
        got = solve(firm, None) if firm.size else None
        # (No way round what stands in the road: waited behind, as the caller will have it.
        # The potholes on the way there are still the wheels' to miss.)
        blocked = bool(firm.size) and got is None
        if blocked and isinstance(self.nudge, Weave) and not self._trim_only:
            # Part way along a curve round it that still clears everything: seen through.
            # (The car trails its line a little in a tight pull-out; fitted afresh from where
            # the car was, no curve would do, and it stopped half way round.)
            cur, _ = self._air(sc, meets, laid)
            if (cur[others] >= sc.margin[others] - 0.02).all() and (cur[firm] >= sc.least[firm]).all():
                self._why = self.reason = self._why or "going round something in the road"
                return True
        if blocked:
            self._way_clear = 0.0
            if not holes.size:
                return False
        elif got is not None and (not isinstance(self.nudge, Weave) or self._trim_only) and v < 2.0 \
                and (-side * got[0]).max() > within + 0.05:
            # Waiting behind it, and out over the middle is the way round: only once the way
            # has stayed clear for a moment.  A gap that opens and shuts had the line jumping
            # out and back.
            self._way_clear += self._dt
            if self._way_clear < g.pull_out:
                return False
        if holes.size:
            def dropped(curve: np.ndarray) -> int:
                """How many potholes a wheel drops into along ``curve`` (those left out above too)."""
                count = 0
                for i in every:
                    k0, k1 = int(max(near_end[i], 0.0) / shape.step), int(max(far_end[i], 0.0) / shape.step) + 2
                    at = np.array([curve[k] if k < len(curve) else 0.0 for k in range(k0, k1)])
                    lo, hi = float(sc.bare_lo[i, 0]), float(sc.bare_hi[i, 0])
                    count += bool(((at + g.car_half > lo) & (at + g.track_inner < hi)).any()
                                  or ((at - g.track_inner > lo) & (at - g.car_half < hi)).any())
                return count

            def kept(curve: np.ndarray) -> bool:
                """Whether ``curve`` is no nearer what the car is waiting behind than the line as it is."""
                if not blocked:
                    return True
                ahead = np.interp(sc.ego, np.arange(len(curve)) * shape.step, curve, right=0.0)
                new, _ = self._air(sc, meets, ahead)
                return bool((new[firm] >= np.minimum(was[firm], sc.margin[firm]) - 0.02).all())

            keepers = firm[:0] if blocked else firm
            # (No slowing to make the turn: a move that needs it is not a small one.)
            floor = (min(speed, got[2]) if got is not None else min(speed, max(v, 0.8 * pace))) - 0.3
            base = got[0] if got is not None else before if before is not None else np.full(2, here)

            def attempt(band, wide: bool, among: np.ndarray):
                """The curve inside ``band`` that misses all of ``among``; failing that, the one
                that drops a wheel into the fewest, if that is fewer than the line as it is does."""
                use = np.concatenate([keepers, among])
                found = solve(use, band, wide)
                if found is not None and not kept(found[0]):
                    found = None
                if found is None and among.size > 1:
                    # Leaving out one; and failing that, the nearest first, each kept if the
                    # curve still fits with it.  (One that cannot be missed at all, a strip of
                    # tread across the lane, is no reason to drop into the others.)
                    fewest = dropped(base)
                    nearest = among[np.argsort(near_end[among])][:6]
                    for leave in nearest[:4]:
                        some = use[use != leave]
                        other = solve(some, band, wide)
                        if other is not None and other[2] >= floor and kept(other[0]) and dropped(other[0]) < fewest:
                            found, use, fewest = other, some, dropped(other[0])
                    if found is None:
                        some, best = keepers, None
                        for one in nearest:
                            other = solve(np.concatenate([some, [one]]), band, wide)
                            if other is not None and other[2] >= floor and kept(other[0]):
                                some, best = np.concatenate([some, [one]]), other
                        if best is not None and dropped(best[0]) < fewest:
                            found, use = best, some
                return found, use

            reach = np.concatenate(([0.0, here], got[0])) if got is not None else np.array([0.0, here])
            outmost[0] = float((-side * reach).max())
            # 1. A small correction, inside the car's own lane.
            trimmed, used = attempt((float(reach.min()) - g.low_shift, float(reach.max()) + g.low_shift), False, holes)
            # (Never into one it was all but past, to miss another.)
            ok = trimmed is not None and dropped(trimmed[0]) <= dropped(base) and trimmed[2] >= floor
            left_in = dropped(trimmed[0]) if ok else dropped(base)
            # 2. A wider one, out over the middle a little, for a hole worth it: only with the
            # road to itself (nothing coming the other way, nobody about), and still at speed.
            dear = holes[sc.worth[holes]]
            alone = not coming.size and not (people & (sc.a_hi[:, 0] > -g.car_len)).any()
            if left_in > 0 and dear.size and alone:
                wider, wused = attempt((float(reach.min()) - g.low_wide, float(reach.max()) + g.low_wide), True, dear)
                if wider is not None and dropped(wider[0]) < left_in and wider[2] >= floor:
                    trimmed, used, ok = wider, wused, True
            # 3. Otherwise it is rolled over, a little slower (the caller's doing).
            if ok:
                got, rows = trimmed, used
                if blocked:
                    speed = pace
            else:
                rows = firm
        self._trim_only = blocked
        if got is None or not rows.size:
            return False
        tall = rows[~sc.low[rows] & ~sc.parked[rows]]
        d, speed = got[0], min(speed, got[2])
        if (-side * d).max() > shape.lane_half - g.car_half + 0.05:
            # Out over the middle: slower still, to be there for as short a time as it can be.
            speed = max(min(speed, max(g.thing_pass_least, g.thing_pass_cross * pace)), slowest)
        last = float(np.max(far_end[rows]))
        self.nudge = Weave(start_s=s, step=shape.step, d=d, back_s=s + last + g.car_len + g.thing_after)
        # Held to that speed until by them; nothing to hold to where the road's own pace will do.
        self._passing = (speed, s + near, s + float(np.max(far_end[tall])) if tall.size else s + last) \
            if speed < pace - 0.3 else None
        self._side = float(np.sign(self.nudge.offset))
        self._way_clear = 0.0
        self._why = self.reason = ("going round something in the road" if not sc.parked[rows].all() else
                                   "going round a parked vehicle" if rows.size == 1 else "going round parked vehicles")
        return True

    def _across(self, far: Optional[Callable[[float, float], float]], s: float, v: float, ego: np.ndarray,
                reach: Optional[float] = None, margin: Optional[float] = None) -> float:
        """How far towards the middle the car may go round something filling its lane: onto the
        rest of the road, short of its far edge."""
        g = self.gains
        if far is None:
            return g.round_cross
        ahead = max(float(ego[-1]), 30.0) + nudge_length(g.round_cross, v, g.thing_lat_accel) if reach is None else reach
        return min(g.round_across, max(far(s, s + ahead) - g.car_half - (g.kerb_margin if margin is None else margin), 0.0))

    def _pass_cap(self, s: float, v: float) -> Optional[float]:
        """Going round junk: eased down to the speed it is passed at, and held there till past it."""
        if self._passing is None or self.nudge is None:
            return None
        speed, near, _ = self._passing
        if v > speed + 0.2:
            ahead = near - s - self.gains.thing_lead
            return -min((v * v - speed * speed) / (2.0 * max(ahead, 1.0)), self.gains.ease_decel)
        return 0.0 if v > speed - 0.3 else None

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


__all__ = ["ANIMAL", "CYCLIST", "Decider", "Decision", "Gains", "PERSON", "Path", "THING", "Turns", "Users", "VEHICLE"]
