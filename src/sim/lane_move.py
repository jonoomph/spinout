"""A move into the next lane and, later, back: an offset of the driving line along the road.

The driving line slides over by one lane width on a quintic, so it leaves and
arrives with no slope and no bend, holds there, and slides back the same way
once the controller says where (``begin_back``).  As it is laid along the road
rather than in time, the planner's preview and plan show the whole S-curve
ahead, as a driver sees where the car will go.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

# Sideways acceleration a calm lane change peaks at [m/s^2]; a rest-to-rest
# quintic of height h lasting T seconds peaks at 5.77 h / T^2.
LANE_CHANGE_LAT_ACCEL = 0.8
MIN_LENGTH = 30.0


def lane_change_length(width: float, speed: float) -> float:
    """Road a calm lane change of ``width`` metres takes at ``speed`` [m]."""
    seconds = math.sqrt(5.77 * abs(width) / LANE_CHANGE_LAT_ACCEL)
    return max(MIN_LENGTH, max(speed, 0.0) * seconds)


def _h(u: float) -> Tuple[float, float, float]:
    """Quintic smoothstep and its first two derivatives at ``u`` in [0, 1]."""
    if u <= 0.0:
        return 0.0, 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0, 0.0
    return (
        u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u),
        30.0 * u * u * (1.0 - u) ** 2,
        60.0 * u - 180.0 * u * u + 120.0 * u ** 3,
    )


@dataclass
class LaneMove:
    """Over by ``width`` (left-positive) from ``start_s`` over ``length``, and back from ``back_s``."""

    start_s: float
    width: float
    length: float
    back_s: float = math.inf
    back_length: float = 0.0

    @property
    def out_end(self) -> float:
        return self.start_s + self.length

    @property
    def end_s(self) -> float:
        return self.back_s + self.back_length

    def begin_back(self, s: float, length: float) -> None:
        """Slide back to the lane it came from, starting at ``s`` (not before it is over)."""
        self.back_s = max(float(s), self.out_end)
        self.back_length = float(length)

    def sample(self, s: float) -> Tuple[float, float, float]:
        """``(offset, slope, curvature)`` of the move at station ``s``."""
        h1, d1, dd1 = _h((s - self.start_s) / self.length)
        if math.isfinite(self.back_s) and self.back_length > 0.0:
            h2, d2, dd2 = _h((s - self.back_s) / self.back_length)
            lb = self.back_length
        else:
            h2 = d2 = dd2 = 0.0
            lb = 1.0
        w, lo = self.width, self.length
        return w * (h1 - h2), w * (d1 / lo - d2 / lb), w * (dd1 / (lo * lo) - dd2 / (lb * lb))

    def done(self, s: float) -> bool:
        return s >= self.end_s

    def changing(self, s: float, reach: float = 0.0) -> Optional[Tuple[str, float]]:
        """The lane change under way at ``s`` or starting within ``reach``.

        Returns ``(side, metres to it)``, side "left" or "right", or None.
        """
        towards = "left" if self.width > 0.0 else "right"
        away = "right" if self.width > 0.0 else "left"
        if self.start_s - reach <= s < self.out_end:
            return towards, max(self.start_s - s, 0.0)
        if math.isfinite(self.back_s) and self.back_s - reach <= s < self.end_s:
            return away, max(self.back_s - s, 0.0)
        return None


@dataclass
class Nudge:
    """The line eased over to go round something: from ``start_offset`` at ``start_s``
    to ``offset`` over ``length``, held, then back to nothing from ``back_s`` over
    ``back_length``.  Offsets are left-positive [m]; see ``src.controllers.hazards``.
    """

    start_s: float
    start_offset: float
    offset: float
    length: float
    back_s: float
    back_length: float

    @property
    def end_s(self) -> float:
        return self.back_s + self.back_length

    def sample(self, s: float) -> Tuple[float, float, float]:
        """``(offset, slope, curvature)`` at station ``s``."""
        h1, d1, dd1 = _h((s - self.start_s) / self.length)
        h2, d2, dd2 = _h((s - self.back_s) / self.back_length)
        step, lo, lb = self.offset - self.start_offset, self.length, self.back_length
        return (self.start_offset + step * h1 - self.offset * h2,
                step * d1 / lo - self.offset * d2 / lb,
                step * dd1 / (lo * lo) - self.offset * dd2 / (lb * lb))

    def done(self, s: float) -> bool:
        return s >= self.end_s


def nudge_length(change: float, speed: float, lat_accel: float, least: float = 6.0) -> float:
    """Road a sideways move of ``change`` metres takes at ``speed`` peaking at ``lat_accel`` [m]."""
    seconds = math.sqrt(5.77 * abs(change) / max(lat_accel, 1e-3))
    return max(least, max(speed, 0.0) * seconds)


__all__ = ["LaneMove", "Nudge", "lane_change_length", "nudge_length", "LANE_CHANGE_LAT_ACCEL"]
