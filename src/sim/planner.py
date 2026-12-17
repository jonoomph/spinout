"""Lightweight helpers for generating planner previews for controllers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Iterable, List, Sequence, Tuple

import numpy as np

from .control_api import FuturePreview, PlannerTarget
from .lane_move import LaneMove, Nudge
from .merge_path import MergeLimits, MergePath
from .speed_plan import ComfortLimits, SpeedPlanner, StopPoint, curve_speed_cap

# What the tyres hold sideways on dry asphalt [m/s^2] (``physics.py`` grips at 1.2 times the road's).
DRY_TYRES = 9.81 * 1.2

_MPH_TO_MPS = 0.44704


@dataclass
class PlannerConfig:
    """Configuration for planner previews.

    Examples
    --------
    >>> cfg = PlannerConfig(preview_hz=10.0, horizon_seconds=5.0)
    >>> cfg.preview_hz
    10.0
    """

    preview_hz: float = 10.0
    horizon_seconds: float = 5.0
    sample_spacing_m: float = 0.25
    spline_tension: float = 0.0
    # Spacing of the speed plan's stations, and how far before a stop line
    # the centre of the car comes to rest (half a car plus a small gap).
    speed_grid_m: float = 1.0
    stop_setback_m: float = 2.9
    # Curvature for the speed cap is measured over this much road, so a
    # single kinked sample does not slow the car down.
    curve_window_m: float = 6.0


class PlannerPreviewer:
    """Project vehicle state onto the driveline and emit fixed-rate previews."""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()
        self.control_positions = np.zeros((0, 2), dtype=float)
        self.positions = np.zeros((0, 2), dtype=float)
        self.s = np.zeros(0, dtype=float)
        self.tangents = np.zeros((0, 2), dtype=float)
        self.curvature = np.zeros(0, dtype=float)
        self.speed_limits: List[dict] = []
        self.plan_meta: dict[str, Any] = {}
        self._last_projection: Tuple[float, float, float] | None = None
        self._last_index: int | None = None
        self.merge_limits = MergeLimits()
        self._merge: MergePath | None = None
        self._merge_start_s: float = 0.0
        # The driving line moved bodily sideways, metres left of the road line.
        # Nothing sets it now: room made for oncoming traffic and people is a
        # bend from the car (``room``), as everything else is.
        self.line_shift: float = 0.0
        #: Not set by the built-in driver now (it eases the line with ``nudge``); kept for others.
        self.room: Nudge | None = None
        # A move into the next lane and back (to pass a slow car), laid along
        # the road: set by a controller (see controllers/overtake.py).
        self.lane_move: LaneMove | None = None
        #: The line eased over to keep clear of something (``src.controllers.hazards``).
        self.nudge: Nudge | None = None
        self.comfort = ComfortLimits()
        self.speed = SpeedPlanner(self.comfort)
        #: Grip at a point of the ground ``(x, z)``, a share of dry asphalt's, where it changes
        #: along the road (snow, ice, trails); None where it is the road's everywhere.
        self.grip_at: Callable[[float, float], float] | None = None
        #: What the tyres hold sideways on this road [m/s^2], for the moves round things in it; None, not known.
        self.tyres: float | None = None
        #: The fastest the car can go and stop in what can be seen of the road [m/s] (night, heavy rain); None, far enough.
        self.see_speed: float | None = None
        self.speed_coast: np.ndarray | None = None
        self.stops: List[StopPoint] = []
        self._time: float = 0.0
        self._following_speed: bool = False

    def set_plan(
        self,
        drive_line: Sequence[Sequence[float]] | None,
        speed_limits: Iterable[dict] | None,
        plan_meta: dict[str, Any] | None = None,
    ) -> None:
        if not drive_line:
            self.control_positions = np.zeros((0, 2), dtype=float)
            self.positions = np.zeros((0, 2), dtype=float)
            self.s = np.zeros(0, dtype=float)
            self.tangents = np.zeros((0, 2), dtype=float)
            self.curvature = np.zeros(0, dtype=float)
            self.speed_limits = []
            self.plan_meta = {}
            self._last_projection = None
            self._last_index = None
            self.stops = []
            self.speed = SpeedPlanner(self.comfort)
            return
        pts = np.array([[p[0], p[1]] for p in drive_line], dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2:
            raise ValueError("drive_line must contain at least two points")
        self.control_positions = pts
        sampled, sampled_tangents, _sampled_curvature = self._sample_smooth_path(pts)
        self.positions = sampled
        diffs = np.diff(sampled, axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        self.s = np.concatenate(([0.0], np.cumsum(ds)))
        self.tangents = sampled_tangents
        self.curvature = self._compute_curvature(sampled)
        self.speed_limits = list(speed_limits or [])
        self.plan_meta = dict(plan_meta or {})
        self._last_projection = None
        self._last_index = None
        # A new route starts clean: nothing of the last one's line or clock.
        self._merge = None
        self._merge_start_s = 0.0
        self.line_shift = 0.0
        self.lane_move = None
        self.nudge = None
        self.room = None
        self._time = 0.0
        self._following_speed = False
        self._build_speed_route()

    # ------------------------------------------------------------------
    # Speed plan

    SLICK_GRIP = 0.3        # grip (of dry asphalt's) under which the car does not speed up
    SLICK_AHEAD = 12.0      # m before a slick stretch from which it no longer does
    SLICK_SLOWER = 0.8      # and its share of the cap there

    HIGHWAY_LIMIT = 25.0       # m/s: only highways are posted more than this (55 mph; some are posted that)

    def _cap_for_grip(self, grid: np.ndarray, cap: np.ndarray, kappa: np.ndarray):
        """The cap, kept to the grip where it changes along the road; and where not to speed up.

        Bends are taken within under half of the grip where they are.  On ice, or anything as
        slippery (a frozen bridge, a sheet of it across the road), the car comes in slower and
        holds its speed through: no speeding up on it, nor in the last metres before it.
        """
        grip_at = self.grip_at
        if grip_at is None or len(grid) < 2 or len(self.positions) < 2:
            return cap, None
        xs = np.interp(grid, self.s, self.positions[:, 0])
        zs = np.interp(grid, self.s, self.positions[:, 1])
        mu = np.array([grip_at(float(x), float(z)) for x, z in zip(xs, zs)], dtype=float)
        tyres = 9.81 * 0.85 * mu
        lat = np.minimum(float(self.comfort.lat_accel), 0.45 * tyres)
        cap = np.minimum(cap, curve_speed_cap(kappa, np.maximum(lat, 0.2)))
        slick = mu < self.SLICK_GRIP
        if not slick.any():
            return cap, None
        cap = np.where(slick, cap * self.SLICK_SLOWER, cap)
        # Ease off before it, not on it.
        idx = np.where(slick)[0]
        starts = idx[np.concatenate(([True], np.diff(idx) > 1))]
        coast = slick.copy()
        for i in starts:
            coast[(grid >= grid[i] - self.SLICK_AHEAD) & (grid < grid[i])] = True
        return cap, coast

    def _build_speed_route(self) -> None:
        """Speed cap and stop points along the driving line."""
        total = float(self.s[-1])
        step = max(float(self.config.speed_grid_m), 0.1)
        grid = np.arange(0.0, total + step, step)
        grid[-1] = min(grid[-1], total)
        grid = np.unique(np.clip(grid, 0.0, total))
        limit = np.array([self._speed_limit_at(float(s)) for s in grid], dtype=float)
        # Leaving a fast road for a slow ramp, the car keeps the road's pace until it is out of
        # the through lane, and slows on the ramp: not in the lane, with traffic behind it.  The
        # ramp's limit comes in over the distance it takes to brake down to it from there.
        route = self.plan_meta.get("route")
        for move in getattr(route, "maneuvers", None) or ():
            if move.get("kind") != "exit":
                continue
            start = float(move["s"])
            before = float(np.interp(start - 5.0, grid, limit))
            eased = np.sqrt(np.maximum(before * before - 2.0 * 0.9 * float(self.comfort.decel) * (grid - start), 0.0))
            on_ramp = grid >= start
            limit[on_ramp] = np.maximum(limit[on_ramp], np.minimum(eased[on_ramp], before))
        cap = limit * float(self.comfort.limit_factor)
        if self.see_speed is not None:
            # (Not on a highway: nobody walks there, the vehicles have lights, and a car far
            # slower than the rest is the greater danger.)
            cap = np.where(limit > self.HIGHWAY_LIMIT, cap, np.minimum(cap, self.see_speed))
        # Curvature from the change of heading over a few metres of road.
        if len(grid) >= 3:
            half = 0.5 * float(self.config.curve_window_m)
            ahead = np.clip(grid + half, 0.0, total)
            behind = np.clip(grid - half, 0.0, total)
            # Heading of the line at both ends of the window, from its tangent.
            ts = self.s[: len(self.tangents)]
            h_out = np.arctan2(
                np.interp(ahead, ts, self.tangents[:, 0]), np.interp(ahead, ts, self.tangents[:, 1])
            )
            h_in = np.arctan2(
                np.interp(behind, ts, self.tangents[:, 0]), np.interp(behind, ts, self.tangents[:, 1])
            )
            turn = (h_out - h_in + np.pi) % (2.0 * np.pi) - np.pi
            kappa = turn / np.maximum(ahead - behind, 1e-6)
            cap = np.minimum(cap, curve_speed_cap(kappa, self.comfort.lat_accel))
        else:
            kappa = np.zeros_like(grid)
        cap, self.speed_coast = self._cap_for_grip(grid, cap, kappa)
        self.speed_grid = grid
        self.speed_cap = cap
        self.stops = []
        setback = float(self.config.stop_setback_m)
        for raw in self.plan_meta.get("stops") or ():
            if isinstance(raw, StopPoint):
                self.stops.append(raw)
                continue
            self.stops.append(
                StopPoint(
                    s=max(float(raw["s"]) - float(raw.get("setback", setback)), 0.0),
                    kind=str(raw.get("kind", "stop_sign")),
                    dwell=float(raw.get("dwell", 1.5)),
                    state_fn=raw.get("state_fn"),
                    ref=raw.get("ref"),
                )
            )
        self.speed = SpeedPlanner(self.comfort)
        self.speed.set_route(grid, cap, self.stops, coast=self.speed_coast)

    def update_speed_plan(
        self,
        position: Sequence[float],
        speed: float,
        accel: float,
        time: float,
        *,
        following: bool,
    ) -> None:
        """Keep the speed plan current.

        ``following`` says whether a controller is tracking the plan's speed.
        If so the plan is held steady; otherwise it is re-drawn from the car's
        own speed a few times a second, so it always shows the comfortable way
        on from wherever the driver has taken the car.
        """
        self._time = float(time)
        self._following_speed = bool(following)
        if self.positions.shape[0] < 2 or not self.speed.ready:
            return
        s_now, lateral_error, path_heading = self._project(position)
        self._last_projection = (s_now, lateral_error, path_heading)
        self.speed.update(s_now, speed, accel, self._time, following=following)

    def plan_speed_at(self, s_value: float) -> Tuple[float, float]:
        """Planned ``(speed, acceleration)`` at a station of the driving line."""
        return self.speed.target(s_value)

    # ------------------------------------------------------------------

    def locate(
        self,
        position: Sequence[float],
        speed: float,
        preview_hz: float | None = None,
    ) -> float | None:
        """Find the car's station on the driving line, as :meth:`preview` does first.

        Each look starts from the last one, so a step that has no use for the
        preview itself still has to do this much for the next to come out the same.
        """
        hz = max(preview_hz or self.config.preview_hz, 1e-3)
        if self.positions.shape[0] < 2 or int(round(self.config.horizon_seconds * hz)) <= 0:
            self._last_projection = None
            return None
        s_now, lateral_error, path_heading = self._project(position)
        self._last_projection = (s_now, lateral_error, path_heading)
        if self.speed.profile.empty:
            self.speed.update(s_now, speed, 0.0, self._time, following=self._following_speed)
        return s_now

    def preview(
        self,
        position: Sequence[float],
        speed: float,
        preview_hz: float | None = None,
    ) -> FuturePreview:
        hz = max(preview_hz or self.config.preview_hz, 1e-3)
        dt = 1.0 / hz
        s_now = self.locate(position, speed, preview_hz)
        if s_now is None:
            return FuturePreview.empty(dt)
        steps = int(round(self.config.horizon_seconds * hz))
        profile = self.speed.profile
        times = profile.time_at(self.speed.plan_station(s_now)) + np.arange(steps) * dt
        s_plan, v_plan, a_plan = profile.sample_time(times)
        s_plan = np.maximum(s_plan, s_now)
        if steps:
            # The first sample is the car's own station.
            s_plan[0] = s_now
        # Curvature of the driving line: the road plus the merge back to it.
        stations = s_plan.tolist()
        speeds = v_plan.tolist()
        curvature = self._curvatures_at(s_plan).tolist()
        if any(part is not None for part in (self._merge, self.lane_move, self.nudge, self.room)):
            curvature = [kappa + self.merge_at(cur_s)[2] for kappa, cur_s in zip(curvature, stations)]

        return FuturePreview(
            lat_accel=tuple([v * v * kappa for v, kappa in zip(speeds, curvature)]),
            roll_lataccel=tuple(self._road_roll_lataccels(s_plan)),
            speed=tuple(speeds),
            long_accel=tuple(a_plan.tolist()),
            dt=dt,
            curvature=tuple(curvature),
            distance=tuple((s_plan - s_now).tolist()),
        )

    def immediate_target(
        self,
        position: Sequence[float],
        speed: float,
        heading: float,
        preview: FuturePreview | None = None,
    ) -> PlannerTarget:
        if preview is None:
            preview = self.preview(position, speed, preview_hz=None)
        if preview.speed:
            proj = self._last_projection
            if proj is None:
                proj = self._project(position)
            s_now, road_error, path_heading = proj
            road_heading_error = _wrap_angle(path_heading - heading)
            # The driving line sits ``offset`` to the left of the road line and
            # veers left of it by ``atan(slope)``.
            offset, slope, _ = self.merge_at(s_now)
            status = self.speed.status
            return PlannerTarget(
                curvature=preview.curvature[0] if preview.curvature else 0.0,
                stop_distance=float(status.stop_distance),
                stop_kind=status.stop_kind or "",
                signal_state=status.signal_state or "",
                speed=preview.speed[0],
                lat_accel=preview.lat_accel[0] if preview.lat_accel else 0.0,
                long_accel=preview.long_accel[0] if preview.long_accel else 0.0,
                roll_lataccel=preview.roll_lataccel[0] if preview.roll_lataccel else 0.0,
                lateral_error=road_error - offset - self.line_shift,
                heading_error=_wrap_angle(road_heading_error - math.atan(slope)),
                road_lateral_error=road_error,
                road_heading_error=road_heading_error,
            )
        return PlannerTarget()

    # ------------------------------------------------------------------
    # Driving line: road line + merge from the car back onto it

    def merge_at(self, s_value: float) -> Tuple[float, float, float]:
        """``(offset, slope, curvature)`` of the driving line relative to the road at ``s``.

        The merge back to the road line plus any lane move, nudge or room under way.
        """
        if self._merge is None:
            base = (0.0, 0.0, 0.0)
        else:
            base = self._merge.sample(s_value - self._merge_start_s)
        for move in (self.lane_move, self.nudge, self.room):
            if move is not None:
                o, sl, k = move.sample(s_value)
                base = (base[0] + o, base[1] + sl, base[2] + k)
        return base

    def lane_move_at(self, s_value: float) -> float:
        """Offset of the lane move, nudge and room alone at ``s`` [m, left-positive]."""
        out = 0.0
        for move in (self.lane_move, self.nudge, self.room):
            if move is not None:
                out += move.sample(s_value)[0]
        return out

    def nudge_at(self, s_value: float) -> float:
        """Offset of the nudge alone at ``s`` [m, left-positive]."""
        return 0.0 if self.nudge is None else self.nudge.sample(s_value)[0]

    def room_at(self, s_value: float) -> float:
        """Offset of the room made alone at ``s`` [m, left-positive]."""
        return 0.0 if self.room is None else self.room.sample(s_value)[0]

    def driving_line_points(
        self, s_from: float, s_to: float, step: float = 1.0
    ) -> List[Tuple[float, float, float, float, float]]:
        """Sample the driving line as ``(x, z, normal_x, normal_z, offset)`` between two stations.

        ``normal`` points to the left of the road line; the merge offset has
        already been applied to ``x``/``z``.  ``offset`` is how far that point
        of the driving line is from the road line.
        """
        if self.s.size < 2:
            return []
        lo = max(float(self.s[0]), s_from)
        hi = min(float(self.s[-1]), s_to)
        stations = []
        s_value = lo
        while s_value <= hi:
            stations.append(s_value)
            s_value += step
        if not stations:
            return []
        if self.positions.shape[0] < 2 or self.tangents.shape[0] == 0:
            return [self._line_point(s) for s in stations]
        # All the samples at once: this runs every frame for the drawn line.
        sv = np.asarray(stations, dtype=float)
        hi_i = np.clip(np.searchsorted(self.s, sv, side="right"), 1, self.s.size - 1)
        lo_i = hi_i - 1
        span = self.s[hi_i] - self.s[lo_i]
        flat = span <= 0.0
        frac = np.where(flat, 0.0, (sv - self.s[lo_i]) / np.where(flat, 1.0, span))[:, None]
        pos = self.positions[lo_i] + (self.positions[hi_i] - self.positions[lo_i]) * frac
        tan = (1.0 - frac) * self.tangents[lo_i] + frac * self.tangents[hi_i]
        tan[flat] = self.tangents[hi_i][flat]
        norm = np.hypot(tan[:, 0], tan[:, 1])
        weak = norm < 1e-9
        if weak.any():
            tan[weak] = self.tangents[hi_i][weak]
            norm[weak] = 1.0
        tan = tan / norm[:, None]
        nx, nz = -tan[:, 1], tan[:, 0]
        if self._merge is None and self.lane_move is None and self.nudge is None and self.room is None:
            off = np.zeros(len(sv))
        else:
            off = np.array([self.merge_at(s)[0] for s in stations], dtype=float)
        off = off + self.line_shift
        out = np.column_stack([pos[:, 0] + nx * off, pos[:, 1] + nz * off, nx, nz, off])
        return [tuple(row) for row in out.tolist()]

    def _line_point(self, s_value: float) -> Tuple[float, float, float, float, float]:
        point, tangent, _ = self._sample_path(s_value)
        nx, nz = -float(tangent[1]), float(tangent[0])
        offset = self.merge_at(s_value)[0] + self.line_shift
        return (float(point[0]) + nx * offset, float(point[1]) + nz * offset, nx, nz, float(offset))

    def clear_merge(self) -> None:
        self._merge = None
        if self.speed is not None:
            self.speed.set_extra_cap(None)

    def plan_merge(
        self,
        position: Sequence[float],
        heading: float,
        speed: float,
        lat_accel: float = 0.0,
    ) -> None:
        """Start the driving line under the car and blend it back to the road line.

        ``lat_accel`` is the car's current (left-positive) lateral acceleration,
        so the line also starts with the turn the car is already making.
        """
        if self.positions.shape[0] < 2:
            self._merge = None
            return
        s_now, road_error, path_heading = self._project(position)
        self._last_projection = (s_now, road_error, path_heading)
        # The line leaves along the car's nose, moving or not.  The turn the
        # car is already making only counts once it is rolling: at a crawl the
        # measured lateral acceleration is mostly noise, and dividing it by a
        # tiny speed would bend the line wildly.
        slope = math.tan(max(-1.2, min(1.2, _wrap_angle(path_heading - heading))))
        curvature = 0.0
        rolling = min(max((speed - 1.0) / 3.0, 0.0), 1.0)
        if rolling > 0.0:
            curvature = rolling * (lat_accel / (speed * speed) - self._curvature_at(s_now))
        # Size the manoeuvre for the speed the car is heading to, so a merge
        # planned while pulling away is not too sharp once it is up to speed.
        sizing_speed = max(speed, 0.5 * self._speed_limit_at(s_now))
        limits = self.merge_limits
        if self.tyres is not None:
            # A firmer way back asks no more of the tyres than they give here (dry asphalt's in full).
            share = min(float(self.tyres) / DRY_TYRES, 1.0)
            limits = replace(limits, firmer=(limits.firmer[0] * share, limits.firmer[1]),
                             turn_back=limits.turn_back * share, turn_back_brake=limits.turn_back_brake * share)
        self._merge = MergePath(road_error - self.line_shift - self.lane_move_at(s_now), slope, curvature,
                                sizing_speed, limits, now=speed)
        self._merge_start_s = s_now
        # A way back that slows the car: the speed plan keeps to it.
        caps = self._merge.speed_caps()
        if caps is not None and float(np.min(caps[1])) >= speed:
            caps = None
        if self.speed is not None:
            self.speed.set_extra_cap(None if caps is None else (caps[0] + s_now, caps[1]))

    def update_merge(
        self,
        position: Sequence[float],
        heading: float,
        speed: float,
        lat_accel: float = 0.0,
        *,
        hold: bool,
    ) -> None:
        """Keep the driving line current.

        With ``hold`` false (nobody is following the line) it is re-drawn from
        under the car every call.  With ``hold`` true the line stays put so a
        controller can track it, and is only re-drawn if the car has strayed
        more than ``merge_limits.replan_error`` from it.
        """
        if self.positions.shape[0] < 2:
            self._merge = None
            return
        if hold:
            s_now, road_error, _ = self._project(position)
            self._last_projection = (s_now, road_error, _)
            if abs(road_error - self.line_shift - self.merge_at(s_now)[0]) <= self.merge_limits.replan_error:
                return
        self.plan_merge(position, heading, speed, lat_accel)

    def _road_roll_lataccels(self, stations: np.ndarray) -> List[float]:
        """:meth:`_road_roll_lataccel_at` for an array of stations."""
        profile = self.plan_meta.get("cross_pitch_profile")
        route = getattr(profile, "__self__", None)
        if route is not None and hasattr(route, "rolls_at") and profile == route.roll_at:
            return [9.81 * math.sin(angle) for angle in route.rolls_at(stations).tolist()]
        return [self._road_roll_lataccel_at(s) for s in stations.tolist()]

    def _road_roll_lataccel_at(self, s_value: float) -> float:
        cross_pitch = float(self.plan_meta.get("cross_pitch", 0.0))
        profile = self.plan_meta.get("cross_pitch_profile")
        if callable(profile):
            angle = float(profile(float(s_value)))
        elif profile:
            angle = cross_pitch
            for segment in profile:
                start_s = float(segment.get("start_s", 0.0))
                end_s = float(segment.get("end_s", float("inf")))
                if start_s <= s_value <= end_s:
                    angle = float(segment.get("cross_pitch", cross_pitch))
                    break
        else:
            angle = cross_pitch
        return 9.81 * math.sin(float(angle))

    # ------------------------------------------------------------------

    def _project(self, position: Sequence[float]) -> Tuple[float, float, float]:
        pts = self.positions
        if pts.shape[0] < 2:
            return 0.0, 0.0, 0.0
        px, pz = float(position[0]), float(position[2] if len(position) > 2 else position[1])

        if self._last_projection is not None and self.s.size >= 2:
            s_guess = float(self._last_projection[0])
            (gx, gz), (tx, tz), _ = self._look_up(s_guess)
            s_candidate = s_guess + ((px - gx) * tx + (pz - gz) * tz)
            s_candidate = min(max(s_candidate, self.s.item(0)), self.s.item(-1))
            (cx, cz), (tx, tz), idx_cand = self._look_up(s_candidate)
            dx, dz = px - cx, pz - cz
            lateral_error = dx * -tz + dz * tx
            separation = math.sqrt(dx * dx + dz * dz)
            if separation <= max(25.0, abs(lateral_error) + 5.0):
                self._last_index = idx_cand
                return s_candidate, lateral_error, math.atan2(tx, tz)

        pos = np.array([px, pz], dtype=float)
        segs = pts[1:] - pts[:-1]
        seg_len_sq = np.sum(segs * segs, axis=1) + 1e-9

        def _project_range(start: int, end: int) -> tuple[int, np.ndarray, float, float]:
            rel_local = pos - pts[start:end]
            seg_local = segs[start:end]
            seg_len_local = seg_len_sq[start:end]
            t_local = np.clip(
                np.sum(rel_local * seg_local, axis=1) / seg_len_local,
                0.0,
                1.0,
            )
            proj_local = pts[start:end] + seg_local * t_local[:, None]
            dists_local = np.linalg.norm(pos - proj_local, axis=1)
            idx_local = int(np.argmin(dists_local))
            idx_global = start + idx_local
            return idx_global, proj_local[idx_local], t_local[idx_local], dists_local[idx_local]

        idx = None
        proj_point = None
        t_val = 0.0
        if self._last_index is not None:
            approx_idx = max(0, min(int(self._last_index), segs.shape[0] - 1))
            window = 6
            start = max(0, approx_idx - window)
            end = min(segs.shape[0], approx_idx + window + 1)
            if end - start > 0:
                idx, proj_point, t_val, dist = _project_range(start, end)
                if dist > 25.0:
                    idx = None

        if idx is None:
            rel = pos - pts[:-1]
            t = np.clip(np.sum(rel * segs, axis=1) / seg_len_sq, 0.0, 1.0)
            proj = pts[:-1] + segs * t[:, None]
            dists = np.linalg.norm(pos - proj, axis=1)
            idx = int(np.argmin(dists))
            proj_point = proj[idx]
            t_val = float(t[idx])

        self._last_index = idx
        s_val = float(self.s[idx] + t_val * (self.s[idx + 1] - self.s[idx]))
        tangent_norm = self._tangent_at(s_val)
        normal = np.array([-tangent_norm[1], tangent_norm[0]])
        lateral_error = float(np.dot(pos - proj_point, normal))
        path_heading = self._heading_at(s_val)
        return s_val, lateral_error, path_heading

    def _sample_path(self, s: float) -> tuple[np.ndarray, np.ndarray, int]:
        if self.positions.shape[0] < 2:
            return np.zeros(2, dtype=float), np.array([1.0, 0.0], dtype=float), 0
        point, tangent, index = self._look_up(s)
        return np.array(point), np.array(tangent), index

    def _look_up(self, s: float) -> tuple[tuple[float, float], tuple[float, float], int]:
        """Point, direction and segment of the road line at station ``s``, in plain numbers.

        Asked several times a step, for one station at a time.
        """
        at, total = self.s.item, self.s.size
        s = min(max(float(s), at(0)), at(-1))
        hi = max(1, min(int(self.s.searchsorted(s, side="right")), total - 1))
        lo = hi - 1
        s_lo, s_hi = at(lo), at(hi)
        frac = 0.0 if s_hi <= s_lo else (s - s_lo) / (s_hi - s_lo)
        p = self.positions.item
        x0, z0 = p(lo, 0), p(lo, 1)
        point = (x0 + (p(hi, 0) - x0) * frac, z0 + (p(hi, 1) - z0) * frac)
        if self.tangents.shape[0] == 0:
            return point, (1.0, 0.0), lo
        t = self.tangents.item
        tx, tz = t(hi, 0), t(hi, 1)
        if s_hi > s_lo:
            x, z = (1.0 - frac) * t(lo, 0) + frac * tx, (1.0 - frac) * t(lo, 1) + frac * tz
        else:
            x, z = tx, tz
        norm = math.sqrt(x * x + z * z)
        return point, (tx, tz) if norm < 1e-9 else (x / norm, z / norm), lo

    def _tangent_at(self, s: float) -> np.ndarray:
        if self.positions.shape[0] < 2 or self.tangents.shape[0] == 0:
            return np.array([1.0, 0.0], dtype=float)
        return np.array(self._look_up(s)[1])

    def _heading_at(self, s: float) -> float:
        tangent = self._tangent_at(s)
        return float(math.atan2(tangent[0], tangent[1]))

    def _compute_tangents(self, pts: np.ndarray, s: np.ndarray) -> np.ndarray:
        n = pts.shape[0]
        tangents = np.zeros_like(pts)
        if n < 2:
            return tangents
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        for i in range(1, n - 1):
            ds = max(s[i + 1] - s[i - 1], 1e-9)
            tangents[i] = (pts[i + 1] - pts[i - 1]) / ds
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = tangents / np.maximum(norms, 1e-9)
        return tangents

    def _sample_smooth_path(self, control_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if control_pts.shape[0] < 3:
            diffs = np.diff(control_pts, axis=0)
            if diffs.shape[0] == 0:
                tangents = np.array([[1.0, 0.0]], dtype=float)
            else:
                tangents = np.vstack((diffs[0], diffs))
                norms = np.linalg.norm(tangents, axis=1, keepdims=True)
                tangents = tangents / np.maximum(norms, 1e-9)
            curvature = np.zeros(control_pts.shape[0], dtype=float)
            return control_pts.copy(), tangents, curvature

        n = control_pts.shape[0]
        deriv = np.zeros_like(control_pts)
        tension = max(0.0, min(float(self.config.spline_tension), 1.0))
        scale = 1.0 - tension
        deriv[0] = scale * 0.5 * (-3.0 * control_pts[0] + 4.0 * control_pts[1] - control_pts[2])
        deriv[-1] = scale * 0.5 * (3.0 * control_pts[-1] - 4.0 * control_pts[-2] + control_pts[-3])
        for i in range(1, n - 1):
            deriv[i] = scale * 0.5 * (control_pts[i + 1] - control_pts[i - 1])

        spacing = max(float(self.config.sample_spacing_m), 0.05)
        samples: list[np.ndarray] = [control_pts[0]]
        tangents: list[np.ndarray] = []
        curvature: list[float] = []
        for i in range(n - 1):
            p0 = control_pts[i]
            p1 = control_pts[i + 1]
            m0 = deriv[i]
            m1 = deriv[i + 1]
            seg_len = float(np.linalg.norm(p1 - p0))
            steps = max(2, int(math.ceil(seg_len / spacing)))
            start = 0 if i == 0 else 1
            for j in range(start, steps + 1):
                t = j / steps
                h00 = 2.0 * t * t * t - 3.0 * t * t + 1.0
                h10 = t * t * t - 2.0 * t * t + t
                h01 = -2.0 * t * t * t + 3.0 * t * t
                h11 = t * t * t - t * t
                pos = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
                dp = (
                    (6.0 * t * t - 6.0 * t) * p0
                    + (3.0 * t * t - 4.0 * t + 1.0) * m0
                    + (-6.0 * t * t + 6.0 * t) * p1
                    + (3.0 * t * t - 2.0 * t) * m1
                )
                ddp = (
                    (12.0 * t - 6.0) * p0
                    + (6.0 * t - 4.0) * m0
                    + (-12.0 * t + 6.0) * p1
                    + (6.0 * t - 2.0) * m1
                )
                dp_norm = float(np.linalg.norm(dp))
                tangent = dp / max(dp_norm, 1e-9)
                cross = dp[0] * ddp[1] - dp[1] * ddp[0]
                kappa = float(cross / max(dp_norm ** 3, 1e-9))
                samples.append(pos)
                tangents.append(tangent)
                curvature.append(kappa)

        sampled = np.array(samples, dtype=float)
        tangent_arr = np.array(tangents, dtype=float)
        curvature_arr = np.array(curvature, dtype=float)
        dedup_pos = [sampled[0]]
        dedup_tan = [tangent_arr[0]]
        dedup_curv = [curvature_arr[0]]
        for idx, pt in enumerate(sampled[1:], start=1):
            if np.linalg.norm(pt - dedup_pos[-1]) > 1e-9:
                dedup_pos.append(pt)
                dedup_tan.append(tangent_arr[idx - 1])
                dedup_curv.append(curvature_arr[idx - 1])
        return (
            np.array(dedup_pos, dtype=float),
            np.array(dedup_tan, dtype=float),
            np.array(dedup_curv, dtype=float),
        )

    def _compute_curvature(self, pts: np.ndarray) -> np.ndarray:
        n = pts.shape[0]
        curv = np.zeros(n, dtype=float)
        if n < 3:
            return curv
        step = max(1, min(3, (n - 1) // 8))
        for i in range(n):
            if i < step:
                i0, i1, i2 = 0, min(step, n - 2), min(2 * step, n - 1)
            elif i > n - 1 - step:
                i0, i1, i2 = max(n - 1 - 2 * step, 0), max(n - 1 - step, 1), n - 1
            else:
                i0, i1, i2 = i - step, i, i + step
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            a = p1 - p0
            b = p2 - p1
            c = p2 - p0
            la = np.linalg.norm(a)
            lb = np.linalg.norm(b)
            lc = np.linalg.norm(c)
            denom = la * lb * lc
            if denom < 1e-6:
                curv[i] = 0.0
                continue
            cross = a[0] * b[1] - a[1] * b[0]
            curv[i] = 2.0 * cross / denom
        return curv

    def _curvature_at(self, s: float) -> float:
        if self.s.size == 0:
            return 0.0
        s_clamped = min(max(s, self.s[0]), self.s[-1])
        margin = min(self.s[-1], max(self.config.sample_spacing_m * 4.0, 0.0))
        if self.s[-1] > 2.0 * margin:
            s_clamped = min(max(s_clamped, margin), self.s[-1] - margin)
        return float(np.interp(s_clamped, self.s, self.curvature))

    def _curvatures_at(self, s: np.ndarray) -> np.ndarray:
        """:meth:`_curvature_at` for an array of stations."""
        if self.s.size == 0:
            return np.zeros(len(s))
        first, last = self.s[0], self.s[-1]
        s_clamped = np.minimum(np.maximum(s, first), last)
        margin = min(last, max(self.config.sample_spacing_m * 4.0, 0.0))
        if last > 2.0 * margin:
            s_clamped = np.minimum(np.maximum(s_clamped, margin), last - margin)
        return np.interp(s_clamped, self.s, self.curvature)

    def _speed_limit_at(self, s: float) -> float:
        if not self.speed_limits:
            return 0.0
        s_clamped = min(max(s, 0.0), self.s[-1] if self.s.size else s)
        mph = self.speed_limits[-1].get("speed_mph", 0.0)
        for seg in self.speed_limits:
            if seg["start_s"] <= s_clamped <= seg["end_s"]:
                mph = seg.get("speed_mph", mph)
                break
        return float(mph) * _MPH_TO_MPS


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


__all__ = ["PlannerConfig", "PlannerPreviewer"]
