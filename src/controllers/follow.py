"""Adaptive cruise: find the vehicle ahead and keep a gap to it."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from src.sim.fast import isin
from src.sim.carmodel import mount_pose
from src.sim.control_api import TelemetrySnapshot
from src.sim.truth import ROAD_USERS, THING, FairPlay, TruthView

from .hazards import Users


@dataclass(frozen=True)
class Lead:
    """What is ahead in the car's own path.

    ``distance`` is from the front of the car (the radar's mount) to it, along
    the car's path [m]; ``speed`` is its own speed along that path and ``closing`` how
    fast the gap is shrinking [m/s].  ``kind`` is the radar's kind of it.
    """

    distance: float
    speed: float
    closing: float
    kind: int = 4


@dataclass
class FollowGains:
    """How the car follows.

      time_gap: gap kept, in seconds of the car's own speed
      standstill: gap kept at rest, front of the car to the back of the lead [m]
      corridor: half-width of the path searched for a lead, at the car [m]
      widen: how much wider that gets per metre ahead (none: the line is known as far as anything is)
      k_gap / k_speed: m/s^2 per metre of gap error and per m/s of closing speed
      comfort_decel: braking the car plans around [m/s^2]
      ease: slowing for the lead starts once it takes this much braking; any
        less and the car may still close up on it, from a standstill too [m/s^2]
      oncoming: something coming the other way faster than this is not a lead [m/s]
    """

    time_gap: float = 1.6
    standstill: float = 3.5
    corridor: float = 1.25
    widen: float = 0.0
    k_gap: float = 0.22
    k_speed: float = 0.75
    comfort_decel: float = 2.5
    ease: float = 0.3
    oncoming: float = 2.0


def path_offset(telemetry: TelemetrySnapshot, ahead: np.ndarray) -> np.ndarray:
    """How far left of the car's nose the driving line is, ``ahead`` metres on [m].

    The previewed curvature is integrated twice along the line, starting from
    the car's own offset and heading; past the end of the preview the line is
    taken to carry on straight.
    """
    target, fut = telemetry.target, telemetry.future
    heading = -math.sin(target.heading_error)
    start = -target.lateral_error
    ahead = np.asarray(ahead, dtype=float)
    dist = np.asarray(fut.distance or (), dtype=float)
    curve = np.asarray(fut.curvature or (), dtype=float)
    if len(dist) < 2 or len(dist) != len(curve) or dist[-1] <= 0.5:
        return start + heading * ahead + 0.5 * target.curvature * np.minimum(ahead, 15.0) ** 2
    steps = np.diff(dist, prepend=0.0)
    slope = heading + np.cumsum(curve * steps)
    offset = start + np.cumsum(slope * steps)
    inside = np.interp(ahead, dist, offset)
    return np.where(ahead > dist[-1], offset[-1] + slope[-1] * (ahead - dist[-1]), inside)


class LeadFinder:
    """Picks the lead out of the road users the driver knows of (see ``src.sim.truth``).

    A road user is the lead if it is within a corridor around the driving
    line and is not coming the other way; the nearest such wins.  Each is
    known at its nearest part, as a radar would report it, but where it
    truly is, a driver's reaction time ago.
    """

    def __init__(self, gains: Optional[FollowGains] = None, fair: Optional[FairPlay] = None) -> None:
        self.gains = gains or FollowGains()
        self.truth = TruthView(fair)
        #: Every road user ahead, as ``(ahead, left of the driving line, speed, kind)`` arrays.
        self.seen = None
        #: The same, by their middles and sizes, for giving way (see ``yielding.py``).
        self.users: Optional[Users] = None

    def reset(self) -> None:
        self.truth.reset()
        self.seen = self.users = None

    @staticmethod
    def _beside_line(env, pose, ahead: np.ndarray, left: np.ndarray,
                     normals: Optional[np.ndarray] = None,
                     angles: Optional[np.ndarray] = None,
                     along: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """How far left of the driving line each point is, from the line itself [m].

        ``pose`` is the ``(position, forward, right, up)`` the points are
        given from; ``normals``, if given, gets the line's left-pointing
        normal by each, in the car's frame as ``(ahead, left)`` parts; ``angles``,
        if given, gets the line's own heading there less the car's [rad], as
        ``Known.heading`` is reckoned; ``along``, if given, how far along the line each is
        from the point the others are given from [m].  The line is the planner's, as far ahead as anything is,
        so a car on a bend 150 m away is placed in its own lane and not where
        a line carried on straight from the end of the short preview would be.
        None where the planner cannot say.
        """
        planner = getattr(env, "_planner", None)
        projection = getattr(planner, "_last_projection", None)
        if planner is None or projection is None or planner.s.size < 2 or not len(ahead):
            return None
        position, forward, right, _ = pose
        s0 = float(projection[0])
        lo = max(float(planner.s[0]), s0 - 15.0)
        points = planner.driving_line_points(lo, s0 + float(np.max(ahead)) + 40.0, step=1.0)
        if len(points) < 2:
            return None
        points = np.asarray(points, dtype=float)
        stations = lo + np.arange(len(points), dtype=float)
        pos = np.array([position[0], position[2]])
        fwd = np.array([forward[0], forward[2]])
        rgt = np.array([right[0], right[2]])
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        rgt /= max(np.linalg.norm(rgt), 1e-9)
        where = pos[None, :] + fwd[None, :] * ahead[:, None] - rgt[None, :] * left[:, None]
        # Where along the line each should be: about as far on as it is ahead,
        # less on a bend, never more.
        expect = s0 + ahead
        window = 20.0 + 0.5 * np.abs(ahead)
        world_normals = None if normals is None and angles is None else np.full((len(ahead), 2), np.nan)
        at = None if along is None else np.full(len(ahead) + 1, np.nan)
        if along is not None:
            # The point they are given from too, to measure along the line from.
            where = np.vstack([where, pos[None, :]])
            expect, window = np.append(expect, s0), np.append(window, 20.0)
            world_normals = np.full((len(where), 2), np.nan)
        beside = _beside_line_points(points[:, [0, 1, 2, 3]], stations, where, expect, window, world_normals, at)
        if along is not None:
            along[:] = at[:-1] - at[-1]
            beside, world_normals = beside[:-1], world_normals[:-1]
        if normals is not None:
            normals[:, 0] = world_normals @ fwd
            normals[:, 1] = -(world_normals @ rgt)
        if angles is not None:
            # The line runs along (n_z, -n_x) for its left normal (n_x, n_z); headings are atan2(x, z).
            line_heading = np.arctan2(world_normals[:, 1], -world_normals[:, 0])
            angles[:] = (line_heading - np.arctan2(fwd[0], fwd[1]) + np.pi) % (2.0 * np.pi) - np.pi
        return None if np.isnan(beside).all() else beside

    def find(self, env, telemetry: TelemetrySnapshot, dt: float) -> Optional[Lead]:
        self.seen = self.users = None
        if env is None or getattr(env, "car", None) is None:
            return None
        known = self.truth.look(env)
        users = known.take(isin(known.kind, ROAD_USERS) & (known.centre_ahead > 0.0))
        if not len(users):
            return None
        g = self.gains
        ahead = np.maximum(users.ahead, 0.1)
        # Sideways from the line: its middle, then its near side.
        normals = np.full((len(users), 2), np.nan)
        angles = np.full(len(users), np.nan)
        on = np.full(len(users), np.nan)
        middle = self._beside_line(env, mount_pose(env.car, "radar"), users.centre_ahead, users.centre_left, normals,
                                   angles, on)
        fallback = users.centre_left - path_offset(telemetry, users.centre_ahead)
        middle = fallback if middle is None else np.where(np.isnan(middle), fallback, middle)
        # Their motion across the line where they are, and along it (on a bend
        # the line there is not the way the car points).
        lost = np.isnan(normals[:, 0])
        normals[lost] = (0.0, 1.0)
        across_line = users.speed * normals[:, 0] + users.cross * normals[:, 1]
        along_line = users.speed * normals[:, 1] - users.cross * normals[:, 0]
        # How far each reaches across the line, by its heading to the line where
        # it is: on a bend a long truck in its own lane is square to the road,
        # however it is turned to the car.
        to_line = users.heading - np.where(np.isnan(angles), 0.0, angles)
        reach = users.half_len * np.abs(np.sin(to_line)) + users.half_wid * np.abs(np.cos(to_line))
        beside = np.where(np.abs(middle) <= reach, 0.0, middle - np.sign(middle) * reach)
        speed = users.speed
        self.seen = (ahead, beside, speed, users.kind.astype(float))
        # Along the path, not along the way the car points: round a corner they are not the same.
        self.users = Users(uid=users.uid, kind=users.kind, ahead=np.where(np.isnan(on), users.centre_ahead, on),
                           beside=middle,
                           along=users.half_len * np.abs(np.cos(to_line)) + users.half_wid * np.abs(np.sin(to_line)),
                           across=reach, speed=along_line, cross=across_line, accel=users.accel)
        # Things standing in the road are gone round or stopped short of, not followed.
        # How far on it is and how fast it goes are along the path too: one that has gone round
        # the corner the car is coming to is a street away, not a few metres off the nose.
        gap = np.where(np.isnan(on), ahead, np.maximum(on - self.users.along, 0.1))
        pace = np.where(np.isnan(on), speed, along_line)
        # (Nor a vehicle left parked at the side of the road: it is not the back of a queue.)
        mine = ((np.abs(beside) < g.corridor + g.widen * gap) & (pace > -g.oncoming) & (users.kind != THING)
                & ~(users.parked > 0))
        if not mine.any():
            return None
        i = int(np.flatnonzero(mine)[np.argmin(gap[mine])])
        v = telemetry.state.v_ego
        return Lead(float(gap[i]), float(pace[i]), float(v - pace[i]), int(users.kind[i]))


def _beside_line_points(points: np.ndarray, stations: np.ndarray, where: np.ndarray,
                        expect: np.ndarray, window: np.ndarray, normals: Optional[np.ndarray] = None,
                        at: Optional[np.ndarray] = None) -> np.ndarray:
    """Signed distance (left-positive) of each of ``where`` from a line.

    ``points`` is ``(n, 4)``: x, z and the left-pointing normal of the line at
    each of ``stations``.  Each point is measured from the nearest part of the
    line within ``window`` of the station it is expected at (a road can pass
    near itself further on).  NaN where there is no line near enough.  With
    ``normals`` (``(len(where), 2)``), the line's normal there is written into it; with ``at``,
    the station each is level with.
    """
    out = np.full(len(where), np.nan)
    for i, (p, s_exp, w) in enumerate(zip(where, expect, window)):
        near = np.abs(stations - s_exp) <= w
        if not near.any():
            continue
        cand = points[near]
        d = cand[:, :2] - p[None, :]
        j = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        out[i] = float(np.dot(p - cand[j, :2], cand[j, 2:4]))
        if normals is not None:
            normals[i] = cand[j, 2:4]
        if at is not None:
            # The line runs along (n_z, -n_x) for its left normal (n_x, n_z).
            at[i] = stations[near][j] + float(np.dot(p - cand[j, :2], (cand[j, 3], -cand[j, 2])))
    return out


def follow_accel(lead: Lead, v: float, gains: FollowGains) -> float:
    """Acceleration that keeps the gap to ``lead`` at speed ``v`` [m/s^2].

    A constant-time-gap law, and under it the braking physics asks for.
    """
    g = gains
    wanted = g.standstill + g.time_gap * max(v, 0.0)
    accel = g.k_gap * (lead.distance - wanted) - g.k_speed * lead.closing
    lead_v = max(lead.speed, 0.0)
    if v > lead_v:
        # Come down to its speed by the time the gap is the one wanted behind it...
        room = lead.distance - (g.standstill + g.time_gap * lead_v)
        if room > 0.5:
            brake = (v - lead_v) ** 2 / (2.0 * room)
            if brake >= g.ease:
                accel = min(accel, -brake)
        # ...and never be unable to stop behind it, should it stop.
        needed = -(v * v - lead_v * lead_v) / (2.0 * max(lead.distance - g.standstill, 0.3))
        if needed < -g.comfort_decel:
            accel = min(accel, needed)
    if lead.distance < g.standstill and lead_v < 0.5:
        accel = min(accel, -1.0)
    if lead.distance < g.standstill:
        # Nearer than it would stand behind it: never closer still, however fast it is pulling
        # away (a van turning out in front, followed at its bumper, was caught on its corner).
        accel = min(accel, 0.0)
    return accel


__all__ = ["FollowGains", "Lead", "LeadFinder", "follow_accel", "path_offset"]
