"""Comfortable speed planning along a route.

The route gives, for every station ``s`` (metres along the driving line), the
fastest speed that is allowed there: the posted limit, the speed a bend can be
taken at without throwing the passengers sideways, and zero at every place the
car has to stop.  :func:`solve_profile` turns that into the speed a relaxed
driver would actually hold: it brakes early and gently, eases on and off the
pedals (limited jerk), and rolls to a halt without the final lurch.

:class:`SpeedPlanner` keeps that profile current while the car drives: it
holds the car at stop signs for a moment, obeys traffic signals, and re-plans
when the car is not doing what the plan expected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, List, Optional, Sequence

import numpy as np


@dataclass
class ComfortLimits:
    """How hard the planned drive may push the passengers.

      accel: strongest planned acceleration [m/s^2]
      decel: strongest planned braking [m/s^2]
      jerk: how fast acceleration may change [m/s^3]
      lat_accel: strongest sideways acceleration in a bend [m/s^2]
      hard_decel: hardest braking the plan will ask for when the car is
        already too fast to slow down comfortably (someone else was driving)
        [m/s^2]
      jerk_blend: length of the second smoothing stage, which rounds the
        corners of the jerk itself [s]
      limit_factor: share of the posted limit the car cruises at
      yellow_decel: a yellow light is stopped for when that needs no more
        braking than this [m/s^2]
      yellow_firm: ...nor, where the car would reach the line too late to carry on
        (see ``yellow_seconds``), than this many times as much
      yellow_seconds: a yellow is carried on through only if the line is reached within
        this long of seeing it: the shortest (3.2 s), less a reaction time and a little [s]
      signal_reaction: pause between a light turning green and pulling away [s]
    """

    # Firm enough to stop and pull away as a person does (about 0.2 g, and
    # 2 m/s^3 to get there): gentler, the car crept the last metres to a stop
    # sign and took over a second to get rolling again.
    accel: float = 1.8
    decel: float = 2.0
    jerk: float = 2.0
    lat_accel: float = 2.0
    hard_decel: float = 6.0
    jerk_blend: float = 0.4
    limit_factor: float = 1.0
    yellow_decel: float = 2.6
    yellow_firm: float = 1.5
    yellow_seconds: float = 2.4
    signal_reaction: float = 0.6

    @property
    def smooth_seconds(self) -> float:
        """Total length of the smoothing window [s]."""
        return max(self.accel, self.decel) / max(self.jerk, 1e-3) + self.jerk_blend


@dataclass
class StopPoint:
    """A place on the route where the car may have to stop.

      s: station the centre of the car stops at [m]
      kind: ``"stop_sign"``, ``"signal"``, ``"end"`` (end of the route) or
        ``"yield"`` (short of someone in the car's way; see ``set_hazards``)
      dwell: how long to stand still before moving on [s], counted from
        when the car is all but stopped; it is rolling half a second after
      state_fn: for a signal, ``state_fn(time)`` returns ``"red"``,
        ``"yellow"`` or ``"green"``
      ref: whatever the world uses to identify the sign or signal
      watched: whether the driver has to have seen it for it to count (see
        ``sightline.py``): if so, ``looks`` is what it showed when last seen
        (None: not seen yet), and ``state_fn`` is not what the plan goes by
      late: how long after it showed that is [s]
    """

    s: float
    kind: str = "stop_sign"
    dwell: float = 1.0
    state_fn: Optional[Callable[[float], str]] = None
    ref: object = None
    watched: bool = False
    looks: Optional[str] = None
    late: float = 0.0
    # Live state, managed by :class:`SpeedPlanner`.
    cleared: bool = False
    committed: bool = False   # decided to drive through (green, or late yellow)
    stopping: bool = False    # decided to stop for this yellow: kept to, not thought again every metre
    arrived_at: Optional[float] = None
    ran: bool = False         # passed without stopping

    @property
    def known(self) -> bool:
        """Whether the driver knows of it at all."""
        return not self.watched or self.looks is not None

    def shows(self, time: float) -> str:
        """The colour the driver takes a signal to show."""
        if self.watched:
            return self.looks or "green"
        return self.state_fn(time) if self.state_fn else "green"


class SpeedProfile:
    """Planned motion along the route, sampled at a fixed time step.

    ``t`` starts at zero (now); ``s``, ``v`` and ``a`` are the station, speed
    and acceleration at each time.
    """

    def __init__(self, t: np.ndarray, s: np.ndarray, v: np.ndarray, a: np.ndarray):
        self.t = np.asarray(t, dtype=float)
        self.s = np.asarray(s, dtype=float)
        self.v = np.asarray(v, dtype=float)
        self.a = np.asarray(a, dtype=float)
        # Station is flat while the car stands still, so keep only the first
        # sample of each standstill for lookups by station.
        if self.s.size:
            keep = np.concatenate(([True], np.diff(self.s) > 1e-7))
            # ``diff`` compares neighbours; compare against the last kept one.
            running = np.maximum.accumulate(self.s)
            keep &= np.concatenate(([True], running[1:] > running[:-1] + 1e-7))
        else:
            keep = np.zeros(0, dtype=bool)
        self._ks = self.s[keep]
        self._kv = self.v[keep]
        self._ka = self.a[keep]
        self._kt = self.t[keep]

    @property
    def empty(self) -> bool:
        return self.s.size < 2

    @property
    def end_s(self) -> float:
        return float(self.s[-1]) if self.s.size else 0.0

    def speed_at(self, s):
        if self.empty:
            return np.zeros_like(np.asarray(s, dtype=float)) if np.ndim(s) else 0.0
        out = np.interp(s, self._ks, self._kv)
        return out if np.ndim(s) else float(out)

    def accel_at(self, s):
        if self.empty:
            return np.zeros_like(np.asarray(s, dtype=float)) if np.ndim(s) else 0.0
        out = np.interp(s, self._ks, self._ka)
        return out if np.ndim(s) else float(out)

    def time_at(self, s: float) -> float:
        """Time the plan first reaches station ``s``."""
        if self.empty:
            return 0.0
        return float(np.interp(s, self._ks, self._kt))

    def sample_time(self, t):
        """``(s, v, a)`` at plan time ``t`` (scalar or array)."""
        if self.empty:
            zero = np.zeros_like(np.asarray(t, dtype=float))
            return zero, zero, zero
        return (
            np.interp(t, self.t, self.s),
            np.interp(t, self.t, self.v),
            np.interp(t, self.t, self.a),
        )


def curve_speed_cap(curvature: np.ndarray, lat_accel: float, v_max: float = 80.0) -> np.ndarray:
    """Fastest speed that keeps sideways acceleration under ``lat_accel``."""
    kappa = np.maximum(np.abs(np.asarray(curvature, dtype=float)), 1e-9)
    return np.minimum(np.sqrt(lat_accel / kappa), v_max)


# Where the road is too slippery to speed up on (``coast``): the car holds its speed, and from
# a standstill creeps up to this much, gently.
CREEP_SPEED = 4.0      # m/s
CREEP_ACCEL = 0.4      # m/s^2


def _trapezoid(s: np.ndarray, cap: np.ndarray, v_start: float, limits: ComfortLimits,
               coast: Optional[np.ndarray] = None) -> np.ndarray:
    """Fastest speeds under ``cap`` reachable with the acceleration limits.

    Braking is comfortable whenever that is enough.  If the car starts too
    fast for what is ahead, the whole approach brakes harder instead: the
    gentlest braking that still makes it, up to ``hard_decel``.  Over ``coast``
    (a flag per station) it does not speed up, but for a creep from a stop.
    """
    n = len(s)
    ds = np.diff(s).tolist()
    capl = cap.tolist()
    v_start = max(v_start, 0.0)
    vb = capl
    decel = limits.decel
    for scale in (1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0):
        decel = min(limits.decel * scale, limits.hard_decel)
        two_dec = 2.0 * decel
        # Backward: never be faster than braking for what is ahead allows.
        vb = capl[:]
        for i in range(n - 2, -1, -1):
            reach = math.sqrt(vb[i + 1] * vb[i + 1] + two_dec * ds[i])
            if reach < vb[i]:
                vb[i] = reach
        # Harder braking only helps with what lies ahead.  A car that is
        # merely over the cap where it stands gains nothing from it.
        if vb[0] >= min(v_start, capl[0]) - 0.05 or decel >= limits.hard_decel:
            break
    two_acc = 2.0 * limits.accel
    two_creep = 2.0 * CREEP_ACCEL
    two_hard = 2.0 * limits.hard_decel
    held = coast.tolist() if coast is not None else None
    # Forward: accelerate no harder than allowed.  If even the hardest braking
    # was not enough, shed the excess as fast as it will go.
    v = vb[:]
    v[0] = v_start
    for i in range(1, n):
        prev = v[i - 1]
        if prev > vb[i - 1] + 1e-9:
            slowed = math.sqrt(max(prev * prev - two_hard * ds[i - 1], 0.0))
            v[i] = max(vb[i], slowed)
        elif held is not None and held[i - 1]:
            reach = prev if prev >= CREEP_SPEED else min(math.sqrt(prev * prev + two_creep * ds[i - 1]), CREEP_SPEED)
            v[i] = reach if reach < vb[i] else vb[i]
        else:
            reach = math.sqrt(prev * prev + two_acc * ds[i - 1])
            v[i] = reach if reach < vb[i] else vb[i]
    return np.array(v, dtype=float)


def _erode(s: np.ndarray, cap: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Lowest ``cap`` within ``reach`` metres either side of each station."""
    lo = np.searchsorted(s, s - reach, side="left")
    hi = np.searchsorted(s, s + reach, side="right")
    out = cap.copy()
    width = int(np.max(hi - lo)) if len(s) else 0
    if width <= 1:
        return out
    # Sliding minimum with a per-sample window: pad and take a windowed min.
    idx = lo[:, None] + np.arange(width)[None, :]
    valid = idx < hi[:, None]
    idx = np.minimum(idx, len(s) - 1)
    vals = np.where(valid, cap[idx], np.inf)
    return vals.min(axis=1)


def _box(values: np.ndarray, width: int) -> np.ndarray:
    """Trailing moving average over ``width`` samples (the first is the oldest)."""
    if width <= 1:
        return values
    csum = np.concatenate(([0.0], np.cumsum(values)))
    out = np.empty_like(values)
    out[width - 1:] = (csum[width:] - csum[:-width]) / width
    # Before a full window is available, average what there is.
    head = np.arange(1, width)
    out[: width - 1] = csum[1:width] / head
    return out


def solve_profile(
    s: Sequence[float],
    cap: Sequence[float],
    *,
    v0: float = 0.0,
    a0: float = 0.0,
    stops: Sequence[StopPoint] = (),
    limits: Optional[ComfortLimits] = None,
    dt: float = 0.05,
    tail_seconds: float = 6.0,
    coast: Optional[Sequence[bool]] = None,
) -> SpeedProfile:
    """Plan a comfortable drive from ``s[0]`` under the speed cap.

    ``s`` are increasing stations and ``cap`` the fastest allowed speed at
    each.  The car is at ``s[0]`` doing ``v0`` and accelerating at ``a0``.
    Each stop holds the car at its station for its ``dwell``.

    The plan is first solved with plain acceleration limits (which leaves
    sharp corners in the acceleration) and then smoothed in time with two
    moving averages.  The smoothing is what limits the jerk; it also delays
    everything by half its window, so the unsmoothed plan is started that far
    ahead of the car and the result begins exactly at the car's own station,
    speed and acceleration.
    """

    limits = limits or ComfortLimits()
    s = np.asarray(s, dtype=float)
    cap = np.maximum(np.asarray(cap, dtype=float), 0.0)
    if len(s) < 2:
        return SpeedProfile(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))

    t1 = max(limits.accel, limits.decel) / max(limits.jerk, 1e-3)
    t2 = max(limits.jerk_blend, 0.0)
    m1 = max(1, int(round(t1 / dt)))
    m2 = max(1, int(round(t2 / dt)))
    t1, t2 = m1 * dt, m2 * dt
    window = t1 + t2 - 2.0 * dt  # delay spans m1 - 1 + m2 - 1 steps

    v0 = max(float(v0), 0.0)
    # The history behind the car is a straight line in speed; it must not go
    # below zero inside the window.
    a_lim = 2.0 * v0 / max(window, 1e-6)
    a0 = min(max(float(a0), -a_lim), a_lim)
    v_start = v0 + 0.5 * a0 * window
    # Mean and mean-square age of the samples inside the smoothing window.
    mean_age = 0.5 * window
    var_age = ((m1 * m1 - 1) + (m2 * m2 - 1)) * dt * dt / 12.0
    lead = v_start * mean_age - 0.5 * a0 * (var_age + mean_age * mean_age)
    s_raw0 = float(s[0]) + max(lead, 0.0)

    # Stations for the unsmoothed plan: from ``s_raw0`` on, with every stop on
    # the grid exactly.
    live = sorted((p for p in stops if p.s > s[0] - 1e-6), key=lambda p: p.s)
    grid = s[s > s_raw0 + 1e-6]
    extra = [s_raw0] + [p.s for p in live if p.s > s_raw0 + 1e-6]
    grid = np.unique(np.concatenate((grid, extra)))
    grid = grid[grid <= s[-1] + 1e-6]
    if len(grid) < 2:
        grid = np.array([s_raw0, s_raw0 + 1.0])
    gcap = np.interp(grid, s, cap)
    stop_idx: dict[int, StopPoint] = {}
    for p in live:
        if p.s <= s_raw0 + 1e-6:
            # Already inside the smoothing lead: stop as soon as possible.
            stop_idx.setdefault(0, p)
            continue
        i = int(np.searchsorted(grid, p.s - 1e-6))
        if i < len(grid):
            stop_idx.setdefault(i, p)
    if 0 in stop_idx:
        v_start = min(v_start, 0.0)
    stop_at = np.array(sorted(stop_idx), dtype=int)

    def with_stops(values: np.ndarray) -> np.ndarray:
        out = values.copy()
        out[stop_at] = 0.0
        return out

    if coast is not None:
        # On the plan's own grid, which starts a little behind the car.
        gcoast = np.interp(grid, s, np.asarray(coast, dtype=float), left=float(coast[0])) > 0.5
    else:
        gcoast = None
    v = _trapezoid(grid, with_stops(gcap), v_start, limits, gcoast)
    # Smoothing averages over a stretch of road, so lower the cap near every
    # dip by the distance the window covers; the smoothed plan then stays
    # under the real cap.  Stops need no such margin: the car is held there.
    reach = 0.55 * v * window + 0.5
    v = _trapezoid(grid, with_stops(_erode(grid, gcap, reach)), v_start, limits, gcoast)

    # To the time domain: when is the unsmoothed plan at each station?
    ds = np.diff(grid)
    pair = np.maximum(v[:-1] + v[1:], 0.05)
    seg_t = 2.0 * ds / pair
    node_t = [0.0]
    node_s = [float(grid[0])]
    node_v = [float(v[0])]
    hold = window + 2.0 * dt
    if 0 in stop_idx:
        node_t.append(stop_idx[0].dwell + hold)
        node_s.append(float(grid[0]))
        node_v.append(0.0)
    for i in range(1, len(grid)):
        node_t.append(node_t[-1] + float(seg_t[i - 1]))
        node_s.append(float(grid[i]))
        node_v.append(float(v[i]))
        if i in stop_idx:
            node_t.append(node_t[-1] + stop_idx[i].dwell + hold)
            node_s.append(float(grid[i]))
            node_v.append(0.0)
    # Run on at the final speed so the smoothing has something to average.
    tail = tail_seconds + window
    node_t.append(node_t[-1] + tail)
    node_s.append(node_s[-1] + node_v[-1] * tail)
    node_v.append(node_v[-1])

    pad = m1 + m2 - 2
    count = int(math.ceil(node_t[-1] / dt)) + 1
    tt = (np.arange(count + pad) - pad) * dt
    # Constant acceleration between nodes, so position is a parabola in time.
    nt = np.array(node_t)
    ns = np.array(node_s)
    nv = np.array(node_v)
    span = np.maximum(np.diff(nt), 1e-9)
    na = np.diff(nv) / span
    seg = np.clip(np.searchsorted(nt, tt, side="right") - 1, 0, len(nt) - 2)
    tau = np.clip(tt - nt[seg], 0.0, span[seg])
    x = ns[seg] + nv[seg] * tau + 0.5 * na[seg] * tau * tau
    x = np.minimum(x, ns[seg + 1])
    past = tt < 0.0
    x[past] = s_raw0 + v_start * tt[past] + 0.5 * a0 * tt[past] * tt[past]

    # The last window's worth of samples only fed the smoothing; drop them.
    keep = slice(pad, len(tt) - pad - 2)
    x = _box(_box(x, m1), m2)[keep]
    tt = tt[keep]
    x = np.maximum.accumulate(x)
    x[0] = float(s[0])
    vel = np.gradient(x, dt)
    vel[0] = v0
    vel = np.maximum(vel, 0.0)
    acc = np.gradient(vel, dt)
    acc[0] = a0
    # Standing still means exactly zero, not a rounding residue.
    still = vel < 1e-4
    vel[still] = 0.0
    acc[still & (np.abs(acc) < 1e-3)] = 0.0
    return SpeedProfile(tt, x, vel, acc)


@dataclass
class PlanStatus:
    """What the speed plan is doing right now (for the HUD and for tests)."""

    phase: str = "cruise"            # cruise | braking | stopped | accelerating
    stop_kind: Optional[str] = None  # kind of the next stop the car is planning for
    stop_distance: float = math.inf  # metres to it
    wait_remaining: float = 0.0      # seconds left standing at a stop sign
    signal_state: Optional[str] = None


class SpeedPlanner:
    #: ``may_go(stop)``: whether it is the car's turn at a stop sign it has waited at (left out: always).
    #: The driver decides, from what it sees (``src.controllers.hazards.Turns``).
    may_go: Optional[Callable[["StopPoint"], bool]] = None

    """Keeps a :class:`SpeedProfile` current as the car drives the route."""

    # A stop counts as made when the car is this close to it and this slow.
    STOP_TOLERANCE_M = 2.0
    STOP_SPEED = 0.1
    # How far ahead the plan reaches, and when it is extended.
    HORIZON_M = 450.0
    EXTEND_M = 220.0
    # While nobody follows the plan it is re-drawn from the car this often.
    FREE_REPLAN_SECONDS = 0.25
    # While a controller follows it, re-plan if the car is this far off [m/s].
    REPLAN_SPEED_ERROR = 2.0

    def __init__(self, limits: Optional[ComfortLimits] = None) -> None:
        self.limits = limits or ComfortLimits()
        self.s = np.zeros(0, dtype=float)
        self.cap = np.zeros(0, dtype=float)
        self.coast: Optional[np.ndarray] = None
        self.stops: List[StopPoint] = []
        self.profile = SpeedProfile(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
        self.status = PlanStatus()
        self._plan_time = 0.0
        self._active_key: tuple = ()
        self._hold_s: Optional[float] = None
        self.replans = 0
        #: Stops short of road users in the way, by who they are (see :meth:`set_hazards`).
        self.hazards: dict = {}
        self._hazards_moved = False
        #: Speeds to keep under for a while, beyond the route's own: ``(stations, speeds)`` or None.
        self.extra_cap: Optional[tuple] = None

    # ------------------------------------------------------------------

    def set_extra_cap(self, caps: Optional[tuple]) -> None:
        """Keep under ``caps`` too, ``(stations, speeds)`` (a firmer way back to the road), or None.

        The plan is redrawn when one appears or goes, or when its slowest point moves by more
        than half a metre a second or three metres.
        """
        old = self.extra_cap
        if caps is not None:
            caps = (np.asarray(caps[0], dtype=float), np.asarray(caps[1], dtype=float))
            if len(caps[0]) < 2:
                caps = None
        self.extra_cap = caps
        if (old is None) != (caps is None):
            self._hazards_moved = True
        elif caps is not None:
            i, j = int(np.argmin(old[1])), int(np.argmin(caps[1]))
            if abs(old[1][i] - caps[1][j]) > 0.5 or abs(old[0][i] - caps[0][j]) > 3.0:
                self._hazards_moved = True

    def set_hazards(self, stations: dict) -> None:
        """Where to stop short of road users in the car's way: ``{who: station}``.

        Given afresh each control period: a stop is kept while it is given, moved
        with it, and gone (the car may go) once it is not.  The plan is redrawn
        when one appears, goes, or moves by more than half a metre.
        """
        for who in list(self.hazards):
            if who not in stations:
                del self.hazards[who]
                self._hazards_moved = True
        for who, s in stations.items():
            p = self.hazards.get(who)
            if p is None:
                self.hazards[who] = StopPoint(s=float(s), kind="yield", dwell=0.0, ref=who)
                self._hazards_moved = True
            elif abs(p.s - float(s)) > 0.5:
                p.s = float(s)
                self._hazards_moved = True

    def set_route(
        self,
        s: Sequence[float],
        cap: Sequence[float],
        stops: Sequence[StopPoint] = (),
        coast: Optional[Sequence[bool]] = None,
    ) -> None:
        """The route: stations ``s``, the speed cap at each, its stops, and where not to speed up."""
        self.s = np.asarray(s, dtype=float)
        self.cap = np.asarray(cap, dtype=float)
        self.coast = None if coast is None or not np.any(coast) else np.asarray(coast, dtype=bool)
        self.stops = sorted(stops, key=lambda p: p.s)
        for p in self.stops:
            p.cleared = p.committed = p.ran = False
            p.arrived_at = None
        self.profile = SpeedProfile(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
        self.status = PlanStatus()
        self._plan_time = 0.0
        self._active_key = ()
        self._hold_s = None
        self.replans = 0
        self.hazards = {}
        self._hazards_moved = False
        self.extra_cap = None

    @property
    def ready(self) -> bool:
        return self.s.size >= 2

    # ------------------------------------------------------------------

    def _signal_wants_stop(self, p: StopPoint, s_now: float, v_now: float, time: float) -> bool:
        state = p.shows(time)
        if state == "green":
            p.committed = p.stopping = False
            return False
        if p.committed:
            return False
        dist = p.s - s_now
        if state == "yellow" and not p.stopping:
            # Too close to stop comfortably: carry on through.  Decided once, when the light is
            # first seen yellow: a car that began to brake for it and then, the line nearer and the
            # sum a shade the other way, let go again would reach the line late, at red.
            # A car too close for a gentle stop but slowing anyway (for a turn, say) would reach the
            # line at red as well: it stops more firmly instead, if it can.
            needs, gentle = v_now * v_now / (2.0 * max(dist, 0.1)), self.limits.yellow_decel
            in_time = self._seconds_to(p.s, s_now, v_now) <= self.limits.yellow_seconds
            if dist <= 0.0 or needs > gentle * (1.0 if in_time else self.limits.yellow_firm):
                p.committed = True
                return False
        p.stopping = True
        return True

    def _seconds_to(self, s: float, s_now: float, v_now: float) -> float:
        """How long the car takes to get to station ``s`` as it is planned to drive now [s]."""
        steady = (s - s_now) / max(v_now, 0.1)
        if self.profile.empty or s > self.profile.end_s:
            return steady
        return max(self.profile.time_at(s) - self.profile.time_at(s_now), 0.0)

    def _active_stops(self, s_now: float, v_now: float, time: float) -> List[StopPoint]:
        active = []
        for p in self.stops:
            if p.cleared:
                continue
            if s_now > p.s + self.STOP_TOLERANCE_M:
                # Driven past without the plan releasing it.
                p.cleared = True
                p.ran = p.kind != "signal" or (p.state_fn is not None and p.state_fn(time) == "red")
                continue
            if p.s > s_now + self.HORIZON_M:
                break
            if not p.known:
                continue
            if p.kind == "signal" and not self._signal_wants_stop(p, s_now, v_now, time):
                continue
            active.append(p)
        # Road users in the way: every one ahead, however far it is.
        active.extend(p for p in self.hazards.values() if p.s >= s_now - self.STOP_TOLERANCE_M)
        return active

    def _release_stops(self, active: List[StopPoint], s_now: float, v_now: float, time: float) -> bool:
        """Start and finish the wait at a stop the car has reached."""
        released = False
        for p in active:
            at_stop = abs(p.s - s_now) <= self.STOP_TOLERANCE_M and v_now <= self.STOP_SPEED
            if not at_stop:
                continue
            if p.arrived_at is None:
                p.arrived_at = time
            waited = time - p.arrived_at
            if p.kind in ("end", "yield"):
                continue
            if p.kind == "signal":
                # ``_active_stops`` drops a green signal; this one is not green.
                continue
            # At a stop where every road stops, whoever got there first goes first.
            if waited >= p.dwell and (self.may_go is None or self.may_go(p)):
                p.cleared = True
                released = True
        return released

    def update(
        self,
        s_now: float,
        v_now: float,
        a_now: float,
        time: float,
        *,
        following: bool,
    ) -> None:
        """Bring the plan up to date for a car at ``s_now`` doing ``v_now``."""

        if not self.ready:
            return
        v_now = max(float(v_now), 0.0)
        active = self._active_stops(s_now, v_now, time)
        if self._release_stops(active, s_now, v_now, time):
            active = [p for p in active if not p.cleared]
        # A signal that turned green while the car waited: pause, then go.
        for p in self.stops:
            if (
                p.kind == "signal"
                and not p.cleared
                and p.arrived_at is not None
                and p not in active
            ):
                if getattr(p, "_green_at", None) is None:
                    p._green_at = time  # type: ignore[attr-defined]
                # (Its turning green was itself seen ``late``: that is part of the pause.)
                if time - p._green_at < self.limits.signal_reaction - p.late:  # type: ignore[attr-defined]
                    active.append(p)
                else:
                    p.cleared = True
        active.sort(key=lambda p: p.s)

        key = tuple(id(p) for p in active)
        profile = self.profile
        need = profile.empty or key != self._active_key or self._hazards_moved
        self._hazards_moved = False
        v0, a0 = v_now, 0.0
        if not need:
            remaining = profile.end_s - s_now
            route_left = float(self.s[-1]) - s_now
            if remaining < min(self.EXTEND_M, route_left - 1.0):
                need = True
            elif following:
                if abs(profile.speed_at(s_now) - v_now) > self.REPLAN_SPEED_ERROR:
                    need = True
            elif time - self._plan_time >= self.FREE_REPLAN_SECONDS:
                need = True
        if need:
            if v_now < 0.5:
                # Pulling away from rest: start from standstill, not from
                # whatever the old plan said about the last few centimetres.
                v0, a0 = v_now, 0.0
            elif following and not profile.empty and (
                abs(profile.speed_at(s_now) - v_now) <= self.REPLAN_SPEED_ERROR
            ):
                # Carry on smoothly from the plan the controller is tracking.
                v0 = float(profile.speed_at(s_now))
                a0 = float(profile.accel_at(s_now))
            elif following:
                a0 = min(max(float(a_now), -2.0), 2.0)
            self._solve(s_now, v0, a0, active)
            self._plan_time = time
            self._active_key = key
        nxt = next((p for p in active if p.s >= s_now - self.STOP_TOLERANCE_M), None)
        self._hold_s = nxt.s if nxt is not None else None
        self._update_status(s_now, v_now, time, active)

    def _solve(self, s_now: float, v0: float, a0: float, active: List[StopPoint]) -> None:
        s_now = float(min(max(s_now, self.s[0]), self.s[-1]))
        end = min(s_now + self.HORIZON_M, float(self.s[-1]))
        lo = int(np.searchsorted(self.s, s_now, side="right"))
        hi = int(np.searchsorted(self.s, end, side="right"))
        grid = np.concatenate(([s_now], self.s[lo:hi]))
        if len(grid) < 2:
            grid = np.array([s_now, s_now + 1.0])
        cap = np.interp(grid, self.s, self.cap)
        if self.extra_cap is not None:
            at, most = self.extra_cap
            cap = np.minimum(cap, np.interp(grid, at, most, left=np.inf, right=np.inf))
        coast = None
        if getattr(self, "coast", None) is not None:
            coast = np.interp(grid, self.s, self.coast.astype(float)) > 0.5
            coast = coast if coast.any() else None
        self.profile = solve_profile(grid, cap, v0=v0, a0=a0, stops=active, limits=self.limits, coast=coast)
        self.replans += 1

    def _update_status(self, s_now: float, v_now: float, time: float, active: List[StopPoint]) -> None:
        status = PlanStatus()
        # Judge by the plan a moment ahead, so a fresh plan that is about to
        # brake already reads as braking.
        accel = 0.0
        if not self.profile.empty:
            soon = self.profile.time_at(self.plan_station(s_now)) + 0.8
            accel = float(self.profile.sample_time(soon)[2])
        if v_now <= self.STOP_SPEED and (self.profile.empty or self.profile.speed_at(s_now) < 0.3):
            status.phase = "stopped"
        elif accel < -0.25:
            status.phase = "braking"
        elif accel > 0.25:
            status.phase = "accelerating"
        nxt = next((p for p in active if p.s >= s_now - self.STOP_TOLERANCE_M), None)
        if nxt is not None:
            status.stop_kind = nxt.kind
            status.stop_distance = max(nxt.s - s_now, 0.0)
            if nxt.arrived_at is not None and nxt.kind == "stop_sign":
                status.wait_remaining = max(nxt.dwell - (time - nxt.arrived_at), 0.0)
        upcoming = next(
            (p for p in self.stops if p.kind == "signal" and p.known and not p.cleared and p.s >= s_now - 2.0),
            None,
        )
        if upcoming is not None and upcoming.state_fn is not None:
            status.signal_state = upcoming.shows(time)
        self.status = status

    # ------------------------------------------------------------------

    def plan_station(self, s_now: float) -> float:
        """Station to read the plan at for a car at ``s_now``.

        A car that rolls a little past the place it should be standing is
        still stopping there: without this the plan would be read on the far
        side of the stop, where it is already pulling away.
        """
        hold = self._hold_s
        if hold is not None and s_now > hold:
            return hold
        return s_now

    def target(self, s_now: float) -> tuple[float, float]:
        """Planned ``(speed, acceleration)`` at station ``s_now``."""
        if self.profile.empty:
            return 0.0, 0.0
        hold = self._hold_s
        if hold is not None and s_now >= hold:
            return 0.0, 0.0
        return float(self.profile.speed_at(s_now)), float(self.profile.accel_at(s_now))


__all__ = [
    "ComfortLimits",
    "PlanStatus",
    "SpeedPlanner",
    "SpeedProfile",
    "StopPoint",
    "curve_speed_cap",
    "solve_profile",
]
