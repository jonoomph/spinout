"""How well a stretch of driving went, to compare one choice with another.

From one moment of a drive several choices are tried, each driven on for the same few
seconds, and this says what each cost.  ``env.episode_cost`` cannot: it counts time and
penalties, so over the same seconds standing still costs no more than driving on, and
nothing is said of a person missed by a hand's breadth.

    score = DriveScore(env)
    while env.time < until:
        _, _, over, _, _ = env.step(...)
        score.step()
        if over:
            break
    score.finish(until)
    score.total, score.parts

Costs are in seconds of driving, like the simulator's own.  ``parts``:

  penalties  what the simulator charges: crashes, signs and lights run, things struck
  lost       seconds behind a car going the planner's top speed for that spot (the limit,
             less in bends, fog and on ice, and on a firm way back to the road).  Going
             faster than that gains nothing.  A stretch that ends slower than that has
             the getting back up to it still to come, and is charged for it
  speeding   going faster than that
  harsh      braking or cornering harder than passengers would like
  near       near misses, each road user once, at its worst: passed with little air for the
             speed, about to be hit if both carry on as they are, or followed too closely

The order holds whatever happens: a crash costs more than a near miss of the same thing,
and a near miss more than the braking that avoids it.  Judged by the truth, seen or not:
what could be seen is for the driver, not for the score.  Driving off the road is not
counted yet, unless something is hit.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .traffic.sim import CYCLIST, PERSON, VEHICLE
from .truth import ANIMAL, boxes_of

LOOK_EVERY = 0.1            # s between looks for near misses

REGAIN = 1.8                # m/s^2: how a car slower than the top speed gets back up to it (the planner's own)
CRAWL = 1.0                 # m/s: where the top speed is below this (the end of the route), no time is lost
SPEED_SPARE = (0.05, 0.5)   # over the top speed by this share and this much [m/s] is not speeding
SPEEDING = 3.0              # a second, for going twice the top speed; in proportion below
HARSH_FROM = 3.0            # m/s^2
HARSH = 0.3                 # a second, for each m/s^2 over that

NEAR_SHARE = 0.05           # the worst near miss, as a share of what hitting them costs
KINDS = {PERSON: "person", CYCLIST: "cyclist", VEHICLE: "vehicle", ANIMAL: "animal"}
#: The air that is enough, by the car's own speed: a little less than the built-in driver keeps (``hazards.Gains``).
AIR_SPEED = (0.5, 2.5, 6.0, 10.0, 20.0)
AIR = (0.0, 0.3, 0.6, 0.9, 1.4)
VEHICLE_AIR = (0.0, 0.1, 0.2, 0.2, 0.2)
SOON = 1.2                  # s: to hit something within this, both carrying on as they are, is a near miss
BEHIND = 0.5                # s: to be where it is now within this is following too closely
TICK = 0.1
LEVEL = 3.0                 # m up or down: on another road, over or under this one


def arc(x, z, vx, vz, yaw, turn, t):
    """Where something going ``vx, vz`` and turning at ``turn`` is ``t`` from now, and its heading."""
    half = 0.5 * turn * t
    reach = t * np.sinc(half / math.pi)                   # the chord is shorter than the arc
    s, c = np.sin(half), np.cos(half)
    return x + reach * (vx * c + vz * s), z + reach * (vz * c - vx * s), yaw + turn * t


def air_between(x, z, yaw, half_len, half_wid, bx, bz, byaw, b_len, b_wid):
    """Air between two boxes on the ground, negative where they overlap (a little less than the
    truth corner to corner)."""
    dx, dz = bx - x, bz - z
    fa, fb = (np.sin(yaw), np.cos(yaw)), (np.sin(byaw), np.cos(byaw))
    air = -np.inf
    for ax, az in (fa, (fa[1], -fa[0]), fb, (fb[1], -fb[0])):
        reach = half_len * np.abs(ax * fa[0] + az * fa[1]) + half_wid * np.abs(ax * fa[1] - az * fa[0]) \
            + b_len * np.abs(ax * fb[0] + az * fb[1]) + b_wid * np.abs(ax * fb[1] - az * fb[0])
        air = np.maximum(air, np.abs(dx * ax + dz * az) - reach)
    return air


class DriveScore:
    """Adds up what the drive of ``env`` costs from now on.  Call :meth:`step` after every step of it."""

    def __init__(self, env) -> None:
        self.env = env
        self.began = self._last = float(env.time)
        self._cost = float(env.episode_cost)
        self._looked = -math.inf
        self.lost = self.speeding = self.harsh = 0.0
        self.near: Dict[int, float] = {}        # who: the worst of it
        self._behind: Optional[tuple] = None    # the top speed and the car's own, at the last step
        self._finished = False

    def step(self) -> None:
        env = self.env
        dt, self._last = float(env.time) - self._last, float(env.time)
        vel = env.car.body.vel
        speed = math.hypot(float(vel[0]), float(vel[2]))
        planner = env._planner
        top, along = self._top(), 0.0
        if top is not None:
            where = planner._last_projection
            along = float(vel[0]) * math.sin(where[2]) + float(vel[2]) * math.cos(where[2])
            self._behind = (top, along)
            if top > CRAWL:
                self.lost += dt * (1.0 - min(max(along / top, -1.0), 1.0))
                self.speeding += dt * SPEEDING * max(speed - top * (1.0 + SPEED_SPARE[0]) - SPEED_SPARE[1], 0.0) / top
        state = env._telemetry.state
        pull = math.hypot(float(state.long_accel), speed * float(state.yaw_rate))
        self.harsh += dt * HARSH * max(pull - HARSH_FROM, 0.0)
        if env.time >= self._looked + LOOK_EVERY - 1e-6:
            self._looked = float(env.time)
            self._look(speed)

    def _top(self) -> Optional[float]:
        """The planner's top speed where the car is [m/s], None off any route."""
        planner = self.env._planner
        where, plan = planner._last_projection, planner.speed
        if where is None or not len(plan.cap):
            return None
        top = float(np.interp(float(where[0]), plan.s, plan.cap))
        if plan.extra_cap is not None:
            # (Put off its line, the way back is taken slower: time nobody could have kept.)
            at, most = plan.extra_cap
            top = min(top, float(np.interp(float(where[0]), at, most, left=np.inf, right=np.inf)))
        return top

    def _look(self, speed: float) -> None:
        """Who is being missed by little, or is about to be hit."""
        if speed <= AIR_SPEED[0]:
            return                              # a car standing still is in nobody's way
        env = self.env
        b = boxes_of(env)
        if b is None or not len(b["x"]):
            return
        pos, vel, yaw, length, width, _ = env._ego_box()
        x, z, vx, vz = float(pos[0]), float(pos[2]), float(vel[0]), float(vel[2])
        half_len, half_wid = 0.5 * length, 0.5 * width
        dx, dz = b["x"] - x, b["z"] - z
        closing = speed + np.hypot(b["vx"], b["vz"])
        near = np.isin(b["klass"], list(KINDS)) & (b["flies"] == 0)
        near &= np.hypot(dx, dz) < closing * SOON + half_len + b["half_len"] + 3.0
        # Whoever is behind the car is for them to keep clear of.
        near &= dx * math.sin(yaw) + dz * math.cos(yaw) > -half_len
        if "y" in b:
            near &= np.abs(b["y"] - (float(pos[1]) - env.car.cg_height_m)) < LEVEL
        i = np.flatnonzero(near)
        if not i.size:
            return
        bx, bz, bvx, bvz, byaw, turn, b_len, b_wid = (
            b[k][i] for k in ("x", "z", "vx", "vz", "yaw", "turn", "half_len", "half_wid"))
        t = np.arange(0.0, SOON + 1e-9, TICK)[:, None]
        # The car, and each of them, over the next moment: round the bend each is on.
        ego = arc(x, z, vx, vz, yaw, float(env._telemetry.state.yaw_rate), t)
        both = air_between(*ego, half_len, half_wid, *arc(bx, bz, bvx, bvz, byaw, turn, t), b_len, b_wid) <= 0.0
        still = air_between(*ego, half_len, half_wid, bx, bz, byaw, b_len, b_wid)
        hit_in = np.where(both.any(axis=0), t[np.argmax(both, axis=0), 0], np.inf)
        there_in = np.where((still <= 0.0).any(axis=0), t[np.argmax(still <= 0.0, axis=0), 0], np.inf)
        vehicle = b["klass"][i] == VEHICLE
        want = np.where(vehicle, np.interp(speed, AIR_SPEED, VEHICLE_AIR), np.interp(speed, AIR_SPEED, AIR))
        bad = np.maximum.reduce([1.0 - still[0] / np.maximum(want, 1e-6), 1.0 - hit_in / SOON, 1.0 - there_in / BEHIND])
        for j in np.flatnonzero(bad > 0.0):
            k = i[j]
            most = NEAR_SHARE * float(env.crash_penalties.get(KINDS[int(b["klass"][k])], 0.0))
            cost = most * min(float(bad[j]), 1.0) ** 2
            who = int(b["uid"][k])
            self.near[who] = max(self.near.get(who, 0.0), cost)

    def finish(self, until: float) -> float:
        """The drive was to have gone on to ``until``: one that ended in a crash before then has lost the rest."""
        if _over(self.env):
            self.lost += max(float(until) - self._last, 0.0)
        elif self._behind is not None and not self._finished:
            # Slower than the top speed at the end: what getting back up to it will lose.  (Or
            # braking to a stand costs no more than the seconds stood, and the choice that ends
            # slowest looks better than it is.)
            top, along = self._behind
            if top > CRAWL:
                short = top - min(max(along, 0.0), top)
                self.lost += short * short / (2.0 * REGAIN * top)
        self._finished = True
        return self.total

    @property
    def parts(self) -> Dict[str, float]:
        penalties = float(self.env.episode_cost) - self._cost - (float(self.env.time) - self.began)
        return {"penalties": max(penalties, 0.0), "lost": self.lost, "speeding": self.speeding, "harsh": self.harsh,
                "near": float(sum(self.near.values()))}

    @property
    def total(self) -> float:
        return float(sum(self.parts.values()))


def _over(env) -> bool:
    return getattr(env, "termination_reason", None) in ("crash", "off_terrain")


__all__ = ["DriveScore"]
