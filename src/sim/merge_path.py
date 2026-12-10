"""Comfortable S-curve from wherever the car is back onto the road line."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class MergeLimits:
    """Comfort limits used to size a merge path.

      max_lat_accel: peak lateral acceleration of the manoeuvre [m/s^2]
      max_lat_jerk: peak lateral jerk of the manoeuvre [m/s^3]
      min_seconds: shortest manoeuvre, however small the offset [s]
      max_slope: steepest angle to the road line, as lateral/forward distance
      min_distance: shortest manoeuvre length [m]
      replan_error: while a controller is following the driving line, start a
        fresh merge when the car is this far from it [m]
    """

    max_lat_accel: float = 1.0
    max_lat_jerk: float = 1.5
    min_seconds: float = 2.0
    max_slope: float = 0.14
    min_distance: float = 10.0
    replan_error: float = 1.5


class MergePath:
    """Quintic lateral offset ``o(d)`` from the road line over distance ``d``.

    The profile starts at the car's current offset, closing angle and turn
    rate, and ends on the road line with zero slope and zero curvature, so
    both ends join smoothly.  ``road line + o(d)`` is the driving line a
    controller tracks; the car starts exactly on it.

    For a rest-to-rest quintic of height ``h`` lasting ``T`` seconds the peaks
    are ``5.77 * h / T^2`` (acceleration) and ``60 * h / T^3`` (jerk); the
    duration is chosen so neither exceeds the comfort limits.
    """

    def __init__(
        self,
        offset: float,
        slope: float,
        curvature: float,
        speed: float,
        limits: MergeLimits | None = None,
    ) -> None:
        limits = limits or MergeLimits()
        height = abs(offset)
        lateral_speed = abs(slope) * speed
        seconds = max(
            limits.min_seconds,
            math.sqrt(5.77 * height / max(limits.max_lat_accel, 1e-6)),
            (60.0 * height / max(limits.max_lat_jerk, 1e-6)) ** (1.0 / 3.0),
            # Enough time to cancel the lateral speed the car already has.
            2.0 * lateral_speed / max(limits.max_lat_accel, 1e-6),
        )
        self.length = max(
            limits.min_distance,
            speed * seconds,
            1.875 * height / max(limits.max_slope, 1e-6),
        )

        # Quintic in u = d / length with the end pinned to (0, 0, 0).
        d = self.length
        a0 = offset
        a1 = slope * d
        a2 = 0.5 * curvature * d * d
        self._coeffs = (
            a0,
            a1,
            a2,
            -10.0 * a0 - 6.0 * a1 - 3.0 * a2,
            15.0 * a0 + 8.0 * a1 + 3.0 * a2,
            -6.0 * a0 - 3.0 * a1 - a2,
        )

    def sample(self, distance: float) -> tuple[float, float, float]:
        """Return ``(offset, slope, curvature)`` at ``distance`` along the merge.

        ``slope`` is lateral metres per metre travelled and ``curvature`` its
        derivative, so at speed ``v`` the driving line moves sideways at ``v *
        slope`` and accelerates sideways at ``v^2 * curvature``.  Past the end
        (and before the start) the merge is flat on the road line.
        """
        if distance >= self.length:
            return 0.0, 0.0, 0.0
        d = self.length
        u = max(distance, 0.0) / d
        a0, a1, a2, a3, a4, a5 = self._coeffs
        offset = a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))
        slope = (a1 + u * (2 * a2 + u * (3 * a3 + u * (4 * a4 + u * 5 * a5)))) / d
        curvature = (2 * a2 + u * (6 * a3 + u * (12 * a4 + u * 20 * a5))) / (d * d)
        return offset, slope, curvature


__all__ = ["MergeLimits", "MergePath"]
