"""Adaptive cruise: find the vehicle ahead with the radar and keep a gap to it."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from src.sim.control_api import TelemetrySnapshot

# Radar kinds worth slowing for: vehicles, people and cyclists (see src/sim/ranging.py).
_ROAD_USERS = (4, 5, 6)


@dataclass(frozen=True)
class Lead:
    """What is ahead in the car's own path.

    ``distance`` is from the radar on the front of the car to it [m];
    ``speed`` is its own speed along the car's heading and ``closing`` how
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
      standstill: gap kept at rest, radar to the back of the lead [m]
      corridor: half-width of the path searched for a lead, at the car [m]
      widen: how much wider that gets per metre ahead (radar and path error)
      k_gap / k_speed: m/s^2 per metre of gap error and per m/s of closing speed
      comfort_decel: braking the car plans around [m/s^2]
      oncoming: something coming the other way faster than this is not a lead [m/s]
      hold_scans: a lead lost from the radar is kept for this many control periods
    """

    time_gap: float = 1.6
    standstill: float = 3.5
    corridor: float = 1.25
    widen: float = 0.012
    k_gap: float = 0.22
    k_speed: float = 0.75
    comfort_decel: float = 2.5
    oncoming: float = 2.0
    hold_scans: int = 4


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
    """Picks the lead out of the radar's tracks.

    A track is the lead if it is a road user within a corridor around the
    driving line and is not coming the other way; the nearest such wins.  The
    radar is made the first time it is needed, and only where there is traffic
    to see and a renderer to see it with.
    """

    def __init__(self, gains: Optional[FollowGains] = None) -> None:
        self.gains = gains or FollowGains()
        self._radar = None
        self._env = None
        self._kept: Optional[Lead] = None
        self._missed = 0
        #: Every road user the radar has, as ``(ahead, left of the driving line, speed, kind)`` arrays.
        self.seen = None

    def reset(self) -> None:
        self._kept, self._missed = None, 0
        self.seen = None

    def _radar_of(self, env):
        if env is None or getattr(env, "traffic", None) is None or getattr(env, "render_ctx", None) is None:
            return None
        if self._radar is None or self._env is not env:
            from src.sim.ranging import Radar

            self._radar, self._env = Radar(env), env
        return self._radar

    @staticmethod
    def _beside_line(env, radar, ahead: np.ndarray, left: np.ndarray) -> Optional[np.ndarray]:
        """How far left of the driving line each track is, from the line itself [m].

        The line is the planner's, as far ahead as anything is seen, so a car
        on a bend 150 m away is placed in its own lane and not where a line
        carried on straight from the end of the short preview would be.
        None where the planner cannot say.
        """
        planner = getattr(env, "_planner", None)
        projection = getattr(planner, "_last_projection", None)
        if planner is None or projection is None or planner.s.size < 2:
            return None
        try:
            position, forward, right, _ = radar.pose()
        except Exception:
            return None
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
        window = 20.0 + 0.5 * ahead
        beside = _beside_line_points(points[:, [0, 1, 2, 3]], stations, where, expect, window)
        return None if np.isnan(beside).all() else beside

    def find(self, env, telemetry: TelemetrySnapshot, dt: float) -> Optional[Lead]:
        radar = self._radar_of(env)
        if radar is None:
            return None
        g = self.gains
        v = telemetry.state.v_ego
        # Asked for one control period and read the next, so the frame never waits on it.
        scan = radar.poll()
        age = max(float(env.time) - scan.time, 0.0) if scan is not None else 0.0
        tracks = [] if scan is None else [
            t for t in scan.tracks if t.valid and t.kind in _ROAD_USERS and t.long_dist > 0.0]
        best = None
        self.seen = None
        if tracks:
            # Where each is by now.
            ahead = np.maximum(np.array([t.long_dist + t.rel_speed * age for t in tracks]), 0.1)
            left = -np.array([t.lat_dist for t in tracks])
            beside = self._beside_line(env, radar, ahead, left)
            fallback = left - path_offset(telemetry, ahead)
            beside = fallback if beside is None else np.where(np.isnan(beside), fallback, beside)
            off = np.abs(beside)
            speed = v + np.array([t.rel_speed for t in tracks])
            self.seen = (ahead, beside, speed, np.array([t.kind for t in tracks]))
            mine = (off < g.corridor + g.widen * ahead) & (speed > -g.oncoming)
            if mine.any():
                i = int(np.flatnonzero(mine)[np.argmin(ahead[mine])])
                best = Lead(float(ahead[i]), float(speed[i]), float(-tracks[i].rel_speed), int(tracks[i].kind))
        if best is not None:
            self._kept, self._missed = best, 0
        elif self._kept is not None:
            # Lost for a scan or two (a dip, a bend): carry it on at the speed it had.
            self._missed += 1
            k = self._kept
            if self._missed > g.hold_scans:
                self._kept = None
            else:
                self._kept = Lead(max(k.distance - k.closing * dt, 0.0), k.speed, k.closing, k.kind)
        return self._kept


def _beside_line_points(points: np.ndarray, stations: np.ndarray, where: np.ndarray,
                        expect: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Signed distance (left-positive) of each of ``where`` from a line.

    ``points`` is ``(n, 4)``: x, z and the left-pointing normal of the line at
    each of ``stations``.  Each point is measured from the nearest part of the
    line within ``window`` of the station it is expected at (a road can pass
    near itself further on).  NaN where there is no line near enough.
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
            accel = min(accel, -(v - lead_v) ** 2 / (2.0 * room))
        # ...and never be unable to stop behind it, should it stop.
        needed = -(v * v - lead_v * lead_v) / (2.0 * max(lead.distance - g.standstill, 0.3))
        if needed < -g.comfort_decel:
            accel = min(accel, needed)
    if lead.distance < g.standstill and lead_v < 0.5:
        accel = min(accel, -1.0)
    return accel


__all__ = ["FollowGains", "Lead", "LeadFinder", "follow_accel", "path_offset"]
