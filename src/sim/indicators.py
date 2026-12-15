"""Turn signals: when a driver puts them on, which way, and when the lamps are lit.

A driver signals a turn some seconds before it (more road at speed), and a
move into the next lane a moment before the wheel goes over; the signal goes
off once the turn or the move is done.  The lamps then blink at
:data:`BLINK_HZ`, lit for the first half of each beat.

Sides are left-positive, as everywhere else: +1 left, -1 right, 0 none.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

MPH = 0.44704
BLINK_HZ = 1.5             # beats a second (90 a minute)


def turn_lead(speed: float) -> float:
    """How far before a turn the signal goes on, at ``speed`` [m/s] [m]."""
    return float(np.clip(3.0 * speed, 30.0, 80.0))


def change_lead(speed: float) -> float:
    """How far before a move into the next lane the signal goes on [m]."""
    return float(np.clip(2.0 * speed, 15.0, 40.0))


def route_signals(route) -> List[Tuple[float, float, int]]:
    """Where along ``route`` the signal is on: ``(from s, to s, side)``, in order."""
    spans = []
    s, mph = np.asarray(route.s, dtype=float), np.asarray(route.mph, dtype=float)

    def limit(at: float) -> float:
        return float(np.interp(at, s, mph)) * MPH if len(s) else 10.0

    for item in getattr(route, "maneuvers", ()):
        kind = item.get("kind")
        if kind in ("left", "right"):
            side = 1 if kind == "left" else -1
        elif kind in ("exit", "merge") and item.get("side") in ("left", "right"):
            # (Leaving for a ramp, and joining the road from one: towards the lane it moves into.)
            side = 1 if item["side"] == "left" else -1
        else:
            continue
        at = float(item["s"])
        spans.append((at - turn_lead(limit(at)), float(item.get("end_s", at + 15.0)), side))
    for item in getattr(route, "lane_changes", ()):
        side = 1 if item.get("side") == "left" else -1
        at = float(item["s"])
        spans.append((at - change_lead(limit(at)), float(item["end_s"]), side))
    return sorted(spans)


def signal_at(spans, s: float) -> int:
    """The side signalled at station ``s`` (the latest to have gone on wins)."""
    side = 0
    for on, off, way in spans:
        if on > s:
            break
        if s <= off:
            side = way
    return side


def lit(seconds_on) -> np.ndarray:
    """Whether the lamps are lit ``seconds_on`` after the signal went on (lit at once)."""
    return (np.asarray(seconds_on, dtype=float) * BLINK_HZ) % 1.0 < 0.5


__all__ = ["BLINK_HZ", "change_lead", "lit", "route_signals", "signal_at", "turn_lead"]
