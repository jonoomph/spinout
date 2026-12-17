"""Stop signs and red lights the car goes through: what each costs.

Judged by what the sign is and what the light really showed, whether or not the
driver could see it (behind a tree, a lorry, in the rain): missing one is as
dangerous either way.  The drive goes on.  Costs are in the drive's units (one
a second of driving): always far more than the stop would have taken, more than
junk in the road, and less than the crash it might have been
(``traffic/collide.py``).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .fast import clip

RED_LIGHT = 200.0           # run at RED_SPEED or more; LEAST of it at a crawl
RED_SPEED = 15.0            # m/s
STOP_SIGN = 120.0           # not slowed for at all; LEAST of it for one all but stopped at
STOP_SPEED = 8.0            # m/s at the slowest that counts in full
LEAST = 0.25
STOPPED = 0.5               # m/s or less, somewhere in the last BEFORE metres, is a stop
BEFORE = 8.0
OVER = 2.0                  # m past where it should have stood that it is over the line (as the planner has it)
ASIDE = 8.0                 # m from the route's line beyond which the car is not on that road at all


def red_light_cost(speed: float) -> float:
    return RED_LIGHT * float(clip(speed / RED_SPEED, LEAST, 1.0))


def stop_sign_cost(slowest: float) -> float:
    return 0.0 if slowest <= STOPPED else STOP_SIGN * float(clip(slowest / STOP_SPEED, LEAST, 1.0))


class StopJudge:
    """Watches the car over each stop line of its route, once."""

    def __init__(self) -> None:
        self._slowest: Dict[tuple, float] = {}
        self._done: Dict[tuple, str] = {}
        self._last: Optional[float] = None

    def step(self, stops, s: float, aside: float, speed: float, time: float) -> List[dict]:
        """What has just been run, from the car's station ``s`` on its route: ``kind``, ``penalty``, ``speed``, ``seen``."""
        out: List[dict] = []
        last, self._last = self._last, s
        if last is None or abs(s - last) > 5.0 or abs(aside) > ASIDE:
            return out                       # just put here, or off somewhere else
        for p in stops:
            if p.kind not in ("stop_sign", "signal") or not -BEFORE <= s - p.s <= OVER + 5.0:
                continue
            key = (p.kind, p.ref, round(float(p.s), 1))
            if key in self._done:
                continue
            slowest = self._slowest[key] = min(self._slowest.get(key, float("inf")), speed)
            if not last < p.s + OVER <= s:
                continue
            red = p.kind == "signal" and p.state_fn is not None and p.state_fn(time) == "red"
            cost = stop_sign_cost(slowest) if p.kind == "stop_sign" else red_light_cost(speed) if red else 0.0
            self._done[key] = "ran" if cost > 0.0 else "kept"
            if cost > 0.0:
                out.append({"kind": "red_light" if red else "stop_sign", "penalty": round(cost, 1),
                            "speed": float(speed if red else slowest), "seen": bool(p.known)})
        return out


__all__ = ["StopJudge", "red_light_cost", "stop_sign_cost"]
