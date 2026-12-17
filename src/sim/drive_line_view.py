"""Geometry for the driving line drawn on the road ahead of the car.

The line shows the plan, not just the path: it is green where the car holds
or gains speed and shades through amber to red the harder the plan brakes.
Thin chevrons ride on it wherever the speed is changing: pointing ahead while
accelerating, back at the car while braking, and closer together the stronger
the change.  A bar across the line marks where the car will stop.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Line colour against planned braking [m/s^2] (positive = slowing down).
_BRAKE_COLORS = (
    (0.15, (0.0, 1.0, 0.0)),
    (0.8, (1.0, 0.85, 0.0)),
    (1.6, (1.0, 0.08, 0.05)),
)
CHEVRON_COLOR = (1.0, 1.0, 1.0, 1.0)
# Chevron spacing by how hard the speed changes: (|accel| at least, metres).
_CHEVRON_SPACING = ((1.2, 2.5), (0.6, 5.0), (0.2, 10.0))
CHEVRON_WIDTH = 1.1      # m across
CHEVRON_DEPTH = 0.55     # m from the tips to the point
CHEVRON_THICKNESS = 0.11  # m
CHEVRON_GROWS = 0.15     # m/s^2 past its threshold by which a chevron is full size
STOP_BAR_WIDTH = 2.6     # m across the lane
STOP_BAR_LENGTH = 0.45   # m along the lane
SIGNAL_COLORS = {
    "red": (1.0, 0.08, 0.05, 1.0),
    "yellow": (1.0, 0.8, 0.0, 1.0),
    "green": (0.1, 1.0, 0.2, 1.0),
}
STOP_BAR_COLOR = (1.0, 0.08, 0.05, 1.0)

# x, z, left-normal x, left-normal z of a point on the line.
LinePoint = Tuple[float, float, float, float]


def accel_color(accel: float) -> Tuple[float, float, float, float]:
    """Line colour for a planned acceleration."""
    braking = -float(accel)
    stops = _BRAKE_COLORS
    if braking <= stops[0][0]:
        return (*stops[0][1], 1.0)
    for (b0, c0), (b1, c1) in zip(stops[:-1], stops[1:]):
        if braking <= b1:
            t = (braking - b0) / (b1 - b0)
            return (*(a + (b - a) * t for a, b in zip(c0, c1)), 1.0)
    return (*stops[-1][1], 1.0)


def chevron_spacing(accel: float) -> Optional[float]:
    """Metres between chevrons for a planned acceleration (None: no chevrons)."""
    magnitude = abs(float(accel))
    for threshold, spacing in _CHEVRON_SPACING:
        if magnitude >= threshold:
            return spacing
    return None


def chevron_size(station: float, accel: float) -> float:
    """How large (0 to 1) the chevron at ``station`` is drawn for the planned acceleration there.

    It grows as the acceleration passes what its place asks for, rather than popping up:
    with the plan made afresh every frame, one just at the limit blinked.
    """
    size = 0.0
    for threshold, spacing in _CHEVRON_SPACING:
        if abs(station / spacing - round(station / spacing)) < 1e-6:
            size = max(size, (abs(float(accel)) - threshold) / CHEVRON_GROWS)
    return min(size, 1.0)


def chevron_stations(stations: Sequence[float], accels: Sequence[float]) -> List[Tuple[float, float]]:
    """Where chevrons go: ``(station, accel)`` pairs.

    Chevrons sit at fixed stations (multiples of their spacing), so they stay
    put on the road as the car drives towards them, and each goes by the plan at
    its own station (the samples in ``stations`` move along with the car).
    """
    if len(stations) < 2:
        return []
    finest = min(spacing for _, spacing in _CHEVRON_SPACING)
    marks = np.arange(math.ceil(stations[0] / finest), math.ceil(stations[-1] / finest)) * finest
    planned = np.interp(marks, stations, accels)
    return [(float(s), float(a)) for s, a in zip(marks, planned) if chevron_size(s, a) > 0.0]


def _quad(out: list, a, b, c, d, color) -> None:
    for corner in (a, b, c, c, b, d):
        out.extend(corner)
        out.extend(color)


def build_line_vertices(
    stations: Sequence[float],
    points: Sequence[LinePoint],
    accels: Sequence[float],
    height: Callable[[float, float], float],
    *,
    width: float,
    lift: float,
    stop_bars: Iterable[Tuple[float, str]] = (),
    offsets: Optional[Sequence[float]] = None,
    surface: Optional[Callable[[float, float], Optional[float]]] = None,
) -> np.ndarray:
    """Triangles (x y z r g b a) for the line, its chevrons and stop bars.

    ``points[i]`` is the line at ``stations[i]`` and ``accels[i]`` the planned
    acceleration there.  ``height(x, z)`` is the ground height.  ``stop_bars``
    lists ``(station, colour name)``: ``"stop"`` or a signal colour.

    ``surface(station, lateral)``, when given, is a fast lookup of the ground
    height ``lateral`` metres left of the road line; it may return ``None``
    (out of its range), and then ``height`` is asked instead.  ``offsets[i]``
    is how far left of the road line ``points[i]`` already is.
    """
    n = min(len(stations), len(points), len(accels))
    if n < 2:
        return np.zeros(0, dtype="f4")
    stations = [float(s) for s in stations[:n]]
    half = 0.5 * width
    verts: list = []

    edges = []
    offsets = [0.0] * n if offsets is None else [float(o) for o in offsets[:n]]

    def ground(s, lateral, x, z):
        if surface is not None:
            y = surface(s, lateral)
            if y is not None:
                return y
        return float(height(x, z))

    for (x, z, nx, nz), accel, s, off in zip(points[:n], accels[:n], stations, offsets):
        y = ground(s, off, x, z) + lift
        edges.append(((x + nx * half, y, z + nz * half), (x - nx * half, y, z - nz * half), accel_color(accel)))
    for (l0, r0, c0), (l1, r1, c1) in zip(edges[:-1], edges[1:]):
        for corner, color in ((l0, c0), (r0, c0), (l1, c1), (l1, c1), (r0, c0), (r1, c1)):
            verts.extend(corner)
            verts.extend(color)

    def frame_at(s: float):
        """Position, forward and left unit vectors of the line at station ``s``."""
        i = min(max(bisect_right(stations, s) - 1, 0), n - 2)
        span = stations[i + 1] - stations[i]
        t = (s - stations[i]) / span if span > 1e-9 else 0.0
        x0, z0, nx0, nz0 = points[i]
        x1, z1, nx1, nz1 = points[i + 1]
        x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
        fx, fz = x1 - x0, z1 - z0
        norm = math.hypot(fx, fz) or 1.0
        fx, fz = fx / norm, fz / norm
        return x, z, fx, fz, -fz, fx, s, offsets[i] + (offsets[i + 1] - offsets[i]) * t

    def place(x, z, fx, fz, lx, lz, s, off, along, across, extra):
        px, pz = x + fx * along + lx * across, z + fz * along + lz * across
        return (px, ground(s + along, off + across, px, pz) + lift + extra, pz)

    for s, accel in chevron_stations(stations, accels[:n]):
        frame = frame_at(s)
        # The point leads when accelerating and trails when braking.
        direction = 1.0 if accel > 0.0 else -1.0
        size = chevron_size(s, accel)
        half_w = 0.5 * CHEVRON_WIDTH * size
        tip = direction * 0.5 * CHEVRON_DEPTH * size
        tail = -tip
        thick = direction * CHEVRON_THICKNESS * size
        for side in (1.0, -1.0):
            _quad(
                verts,
                place(*frame, tail, side * half_w, 0.012),
                place(*frame, tail + thick, side * half_w, 0.012),
                place(*frame, tip - thick, 0.0, 0.012),
                place(*frame, tip, 0.0, 0.012),
                CHEVRON_COLOR,
            )

    half_bar = 0.5 * STOP_BAR_WIDTH
    for s, kind in stop_bars:
        if s < stations[0] or s > stations[-1]:
            continue
        frame = frame_at(s)
        color = SIGNAL_COLORS.get(kind, STOP_BAR_COLOR)
        _quad(
            verts,
            place(*frame, 0.0, half_bar, 0.02),
            place(*frame, 0.0, -half_bar, 0.02),
            place(*frame, STOP_BAR_LENGTH, half_bar, 0.02),
            place(*frame, STOP_BAR_LENGTH, -half_bar, 0.02),
            color,
        )
    return np.array(verts, dtype="f4")


__all__ = [
    "accel_color",
    "build_line_vertices",
    "chevron_spacing",
    "chevron_stations",
]
