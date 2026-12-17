"""Comfortable S-curve from wherever the car is back onto the road line."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class MergeLimits:
    """Comfort limits used to size a merge path.

      max_lat_accel: peak lateral acceleration of the manoeuvre [m/s^2]
      max_lat_jerk: peak lateral jerk of the manoeuvre [m/s^3]
      min_seconds: shortest manoeuvre, however small the offset [s]
      max_slope: steepest angle to the road line, as lateral/forward distance
      min_distance: shortest manoeuvre length [m]
      max_turn_accel: lateral acceleration allowed when the car arrives at a
        steep angle and has to straighten up in a short distance [m/s^2]
      max_start_bend: cap on how far the car's current turn rate may bend the
        start of the path, as a multiple of the offset
      max_curvature: tightest bend the line may ask for, whatever the speed
        [1/m]; a slow car can corner gently but cannot turn on the spot
      max_distance: longest manoeuvre the curvature limit may stretch to [m]
      replan_error: while a controller is following the driving line, start a
        fresh merge when the car is this far from it [m]
      stray: how much further from the road line than the car is now the
        comfortable merge may swing before a firmer way back is looked for [m]
      firmer: lateral acceleration [m/s^2] and tightest bend [1/m] of the
        firmer merge tried next, at the speed the car is going; taken if it
        swings no further than ``firmer_stray`` [m] (a small correction is not
        worth slowing for)
      turn_back: failing that (the car is heading well away, or fast), the car
        turns back at once as tightly as this lateral acceleration [m/s^2]
        allows, slowing at ``turn_back_brake`` [m/s^2] while it heads away (and
        picking up speed again at ``turn_back_accel`` once headed back), the
        bend coming on no faster than ``turn_back_jerk`` [m/s^3], never tighter
        than ``turn_back_curvature`` [1/m], and not slowing below
        ``turn_back_least`` [m/s]
    """

    max_lat_accel: float = 1.0
    max_lat_jerk: float = 1.5
    min_seconds: float = 2.0
    max_slope: float = 0.14
    min_distance: float = 10.0
    replan_error: float = 1.5
    max_turn_accel: float = 4.0
    max_start_bend: float = 3.0
    max_curvature: float = 0.07
    max_distance: float = 150.0
    stray: float = 1.0
    firmer: tuple = (2.0, 0.07)
    firmer_stray: float = 2.5
    turn_back: float = 3.5
    turn_back_brake: float = 4.0
    turn_back_jerk: float = 12.0
    turn_back_curvature: float = 0.15
    turn_back_least: float = 3.0
    turn_back_accel: float = 1.2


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
        now: float | None = None,
    ) -> None:
        """``speed`` sizes the comfortable merge; ``now`` is the car's own (``speed`` if left out),
        from which a firmer way back slows it."""
        limits = limits or MergeLimits()
        height = abs(offset)
        inbound = offset * slope < 0.0  # already heading toward the road line
        # Heading away, the car first has to cancel its lateral speed.
        outbound_speed = 0.0 if inbound else abs(slope) * speed
        seconds = max(
            limits.min_seconds,
            math.sqrt(5.77 * height / max(limits.max_lat_accel, 1e-6)),
            (60.0 * height / max(limits.max_lat_jerk, 1e-6)) ** (1.0 / 3.0),
            2.0 * outbound_speed / max(limits.max_lat_accel, 1e-6),
        )
        length = max(
            limits.min_distance,
            speed * seconds,
            1.875 * height / max(limits.max_slope, 1e-6),
        )
        if inbound:
            # A car already closing on the line meets it sooner than the
            # comfort length.  Beyond 2.5 * height / slope the quintic would
            # swing across the line and come back from the far side, so cap the
            # length there, but leave room to turn parallel within the
            # available grip.
            straighten = speed * speed * abs(slope) / max(limits.max_turn_accel, 1e-6)
            length = min(length, max(2.5 * height / abs(slope), straighten, limits.min_distance))
        self._offset, self._slope, self._curvature = offset, slope, curvature
        self._limits = limits
        self._table = None
        # The way back: the comfortable one unless it swings far off; then firmer ones.
        self.lat_accel = limits.max_lat_accel
        self.brakes = 0.0
        while True:
            self._shape(length)
            # A short merge sized for low speed can still be too tight to
            # steer; stretch it until the car can actually follow it.
            if length >= limits.max_distance or self._peak_curvature() <= limits.max_curvature:
                break
            length = min(length * 1.25, limits.max_distance)
        if self.swing() > limits.stray:
            self._rejoin(speed if now is None else now)

    def _shape(self, length: float) -> None:
        """Lay the quintic over ``length`` metres."""
        self.length = length
        # Start with the turn the car is already making, but not so much of
        # it that the line balloons away from the car (e.g. while sliding).
        d = self.length
        curvature = self._curvature
        bend = 0.5 * curvature * d * d
        bend_limit = self._limits.max_start_bend * (abs(self._offset) + 0.5)
        if abs(bend) > bend_limit:
            curvature *= bend_limit / abs(bend)

        # Quintic in u = d / length with the end pinned to (0, 0, 0).
        a0 = self._offset
        a1 = self._slope * d
        a2 = 0.5 * curvature * d * d
        self._coeffs = (
            a0,
            a1,
            a2,
            -10.0 * a0 - 6.0 * a1 - 3.0 * a2,
            15.0 * a0 + 8.0 * a1 + 3.0 * a2,
            -6.0 * a0 - 3.0 * a1 - a2,
        )

    def swing(self) -> float:
        """How much further from the road line the merge goes than where it starts [m]."""
        if self._table is not None:
            return max(float(np.max(np.abs(self._table[:, 1]))) - abs(self._offset), 0.0)
        u = np.linspace(0.0, 1.0, 81)
        return max(float(np.max(np.abs(self._offsets(u)))) - abs(self._offset), 0.0)

    def _offsets(self, u):
        a0, a1, a2, a3, a4, a5 = self._coeffs
        return a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))

    # Lengths tried for a firmer merge, shortest first [m].
    _TRIES = tuple(float(x) for x in np.geomspace(10.0, 1500.0, 48))

    def _rejoin(self, speed: float) -> None:
        """Take a firmer way back than the comfortable one, which swung too far from the road.

        First the shortest merge the car can take at its speed within ``limits.firmer``; if
        that too swings further than ``limits.stray``, the car turns back at once and slows
        (:meth:`_turn_back`).  A small correction never slows the car; heading well away, it does.
        """
        limits = self._limits
        lat, tightest = limits.firmer
        u = np.linspace(0.1, 1.0, 60)            # (the start carries the car's own turn)
        speed = max(float(speed), 0.0)
        found = None
        for length in self._TRIES:
            self._shape(length)
            _, slope, bend = self._sample_many(u)
            kappa = np.abs(bend) / (1.0 + slope * slope) ** 1.5
            if np.abs(bend).max() <= tightest and speed * speed * kappa.max() <= lat * 1.0001:
                found = (length, self.swing())
                break
        if found is not None and found[1] <= limits.firmer_stray:
            self.lat_accel = lat
            return
        self._turn_back(speed)
        if found is not None and self.swing() > found[1] - limits.stray:
            # Slowing would hardly keep it nearer the road: not worth it.
            self._table, self.brakes, self.lat_accel = None, 0.0, lat
            self._shape(found[0])

    # Step of the turn back [m of path].
    _STEP = 0.25

    def _turn_back(self, speed: float) -> None:
        """Turn back to the road line at once, braking while heading away from it.

        Driven out step by step as a driver would: aiming at a point on the road line a
        couple of seconds ahead (no more than 35 degrees to it), turning toward that aim as
        tightly as the speed allows and the bend may come on, and braking while heading away
        or while the aim is far off the nose.  It ends on the line, straight along it.
        """
        L = self._limits
        o = float(self._offset)
        psi = math.atan(self._slope)
        v = top = max(speed, 0.0)
        # It starts with the car's own turn, but no tighter than it may turn back.
        start = min(L.turn_back_curvature, L.turn_back / max(v * v, 1e-6))
        kap = max(-start, min(start, float(self._curvature)))
        brake = 0.0
        dp = self._STEP
        rows = []
        s = 0.0
        for i in range(40000):
            rows.append((s, o, psi, kap, v))
            if i * dp > 5.0 and abs(o) < 0.03 and abs(psi) < 0.003 and abs(kap) < 3e-4:
                break
            look = max(2.0 * v, 8.0)
            aim = -max(-0.6, min(0.6, math.atan(o / look)))
            turn = (aim - psi) / max(0.6 * v, 3.0)
            most = min(L.turn_back_curvature, L.turn_back / max(v * v, 1e-6))
            turn = max(-most, min(most, turn))
            rate = min(L.turn_back_jerk / max(v, 1.0) ** 3, 0.05) * dp
            kap += max(-rate, min(rate, turn - kap))
            away = o * math.sin(psi) > 0.0 and abs(psi) > 0.03
            want = L.turn_back_brake if (away or abs(aim - psi) > 0.35) and v > L.turn_back_least else 0.0
            ease = 8.0 / max(v, 1.0) * dp                    # braking comes on at 8 m/s^3
            brake += max(-ease, min(ease, want - brake))
            if brake > 0.0:
                v = max(math.sqrt(max(v * v - 2.0 * brake * dp, 0.0)), min(v, L.turn_back_least))
            elif not away and abs(aim - psi) < 0.2:
                # Headed back: speeding up again, as far as the bend allows.
                v = min(math.sqrt(v * v + 2.0 * L.turn_back_accel * dp), top,
                        max(math.sqrt(L.turn_back / max(abs(kap), 1e-6)), v))
            psi = max(-1.45, min(1.45, psi + kap * dp))
            o += math.sin(psi) * dp
            s += math.cos(psi) * dp
        tab = np.array(rows, dtype=float)
        # What little is left of the offset at the end is taken out over the last third.
        u = np.clip((tab[:, 0] - 0.67 * tab[-1, 0]) / max(0.33 * tab[-1, 0], 1e-6), 0.0, 1.0)
        tab[:, 1] -= tab[-1, 1] * u * u * (3.0 - 2.0 * u)
        self._table = tab
        self.length = float(tab[-1, 0])
        self.lat_accel = L.turn_back
        self.brakes = L.turn_back_brake

    def _sample_many(self, u: np.ndarray):
        """``(offset, slope, curvature)`` at fractions ``u`` of the merge."""
        d = self.length
        a0, a1, a2, a3, a4, a5 = self._coeffs
        offset = self._offsets(u)
        slope = (a1 + u * (2 * a2 + u * (3 * a3 + u * (4 * a4 + u * 5 * a5)))) / d
        curvature = (2 * a2 + u * (6 * a3 + u * (12 * a4 + u * 20 * a5))) / (d * d)
        return offset, slope, curvature

    def speed_caps(self):
        """Where a turn back must be taken slowly: ``(distances, speeds)``, or None.

        None for a merge that does not slow the car (the road's own caps are enough).
        """
        if self._table is None or self.brakes <= 0.0:
            return None
        t = self._table
        return t[:, 0].copy(), t[:, 4] + 0.3

    def _peak_curvature(self) -> float:
        """Tightest bend the merge adds to the road line, past its first metres.

        The very start is skipped: it carries the turn the car is already
        making, which is the car's doing rather than something the line asks.
        """
        peak = 0.0
        for k in range(2, 21):
            peak = max(peak, abs(self.sample(self.length * k / 20.0)[2]))
        return peak

    def sample(self, distance: float) -> tuple[float, float, float]:
        """Return ``(offset, slope, curvature)`` at ``distance`` along the merge.

        ``slope`` is lateral metres per metre travelled and ``curvature`` its
        derivative, so at speed ``v`` the driving line moves sideways at ``v *
        slope`` and accelerates sideways at ``v^2 * curvature``.  Past the end
        (and before the start) the merge is flat on the road line.
        """
        if distance >= self.length:
            return 0.0, 0.0, 0.0
        if self._table is not None:
            # A turn back: the bend is the line's own (it is steep), not the offset's.
            t = self._table
            at = max(distance, 0.0)
            return (float(np.interp(at, t[:, 0], t[:, 1])), math.tan(float(np.interp(at, t[:, 0], t[:, 2]))),
                    float(np.interp(at, t[:, 0], t[:, 3])))
        d = self.length
        u = max(distance, 0.0) / d
        a0, a1, a2, a3, a4, a5 = self._coeffs
        offset = a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))
        slope = (a1 + u * (2 * a2 + u * (3 * a3 + u * (4 * a4 + u * 5 * a5)))) / d
        curvature = (2 * a2 + u * (6 * a3 + u * (12 * a4 + u * 20 * a5))) / (d * d)
        return offset, slope, curvature


__all__ = ["MergeLimits", "MergePath"]
