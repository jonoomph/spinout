"""Scenes: a few seconds of driving in a small world made by hand, set up exactly.

    from tests.scenes import Hole, Start, play

    def test_a_pothole_is_missed_with_a_small_move():
        run = play("test_flat", 6.0, start=Start(100.0, speed=13.0), holes=[Hole(140.0, 0.6)])
        assert not run.struck and run.widest < 0.7

A scene names its world (one of ``src/sim/roads/testworlds.py``), says where the car
starts and how fast, and what is around it: things standing in the road, junk and
potholes lying in it, vehicles left at the side, vehicles driving, people crossing.
Places are metres along the car's own way (``s``) and metres left of its line (``left``).
:func:`play` drives it with the built-in driver for so many seconds and returns what
happened, a row every step, to assert on.

Each world is built once in a test run and used again by every scene in it, so a scene
costs little more than the seconds it simulates (about a tenth of them).

    VISUALIZE=1 pytest tests/... -k NAME       watch any of them in a window, in real time
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

VISUALIZE = os.environ.get("VISUALIZE", "0") not in ("", "0")
if not VISUALIZE:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

from src.sim.scenario import Animal, Driver, Hole, Junk, Level, Parked, Start, Thing, Walker  # noqa: E402  (re-exported)

DT = 0.01


@dataclass
class Run:
    """What happened in a scene: one entry of each list for every step."""

    env: object
    t: List[float] = field(default_factory=list)
    s: List[float] = field(default_factory=list)            # along the car's way [m]
    left: List[float] = field(default_factory=list)         # left of its line [m]
    v: List[float] = field(default_factory=list)            # speed [m/s]
    reason: List[str] = field(default_factory=list)         # what the driver says it is doing
    crash: Optional[str] = None                             # what was hit, if the drive ended on something
    struck: List[dict] = field(default_factory=list)        # junk and potholes run over, with what each cost
    closest: float = float("inf")                           # nearest the car came to anyone or anything stood in the road [m]

    def arrays(self):
        return (np.asarray(self.t), np.asarray(self.s), np.asarray(self.left), np.asarray(self.v))

    @property
    def widest(self) -> float:
        """The furthest the car went from its line [m]."""
        return float(np.max(np.abs(self.left))) if self.left else 0.0

    @property
    def slowest(self) -> float:
        return float(np.min(self.v)) if self.v else 0.0

    @property
    def fastest(self) -> float:
        return float(np.max(self.v)) if self.v else 0.0

    @property
    def reasons(self) -> set:
        return {r for r in self.reason if r}

    @property
    def cost(self) -> float:
        return float(self.env.episode_cost)

    def at(self, s: float) -> int:
        """The step at which the car reached ``s`` along its way (the last one, if it never did)."""
        along = np.asarray(self.s)
        hit = np.flatnonzero(along >= s)
        return int(hit[0]) if hit.size else len(along) - 1

    def between(self, s0: float, s1: float) -> np.ndarray:
        """Which steps the car was between ``s0`` and ``s1`` along its way."""
        along = np.asarray(self.s)
        return (along >= s0) & (along <= s1)

    def hardest_brake(self, over: float = 0.2) -> float:
        """The most speed lost in ``over`` seconds, as a deceleration [m/s^2]."""
        v, n = np.asarray(self.v), max(int(round(over / DT)), 1)
        return float(np.max(v[:-n] - v[n:]) / over) if len(v) > n else 0.0


def make(world: str = "test_flat", *, start: Optional[Start] = None, drive: bool = True, seed: int = 0, **what):
    """The environment of a scene, ready to step: ``what`` is any of a :class:`Level`'s lists
    (``things``, ``junk``, ``holes``, ``parked``, ``drivers``, ``walkers``, ``animals``) and ``cfg`` for anything else."""
    from src.controllers.pid import PIDDriveController
    from src.sim.environment import Environment

    extra = what.pop("cfg", None) or {}
    level = Level("scene", world=world, start=start or Start(), limit=1e9, finish=1e9, **what)
    cfg = {"seed": seed, "scenario": level, "dt": DT, "substeps": 3, "realtime": VISUALIZE, **extra}
    env = Environment(cfg, mode="eval" if VISUALIZE else "train")
    env.reset(seed=seed)
    if VISUALIZE:
        env.init_renderer()
    if drive:
        controller = PIDDriveController()
        controller.attach(env)
        env.attach_controller(controller)
        controller.enable()
    return env


def play(world: str = "test_flat", seconds: float = 6.0, *, until: Optional[float] = None, command=None, **what) -> Run:
    """Drive a scene for ``seconds`` (or until the car is ``until`` metres along its way, or
    has hit something) and return what happened.  ``command`` drives it by hand: a
    function of the environment returning the controls for each step."""
    env = what.pop("env", None) or make(world, drive=command is None, **what)
    run = Run(env)
    scenario, controller = env.scenario, getattr(env, "_controller", None)
    decider = getattr(controller, "decider", None)
    for _ in range(int(round(seconds / DT))):
        env.step(command(env) if command is not None else None, [])
        position = env.car.body.pos
        s, left = scenario.locate((position[0], position[2]))
        run.t.append(float(env.time))
        run.s.append(s)
        run.left.append(left)
        run.v.append(float(np.hypot(env.car.body.vel[0], env.car.body.vel[2])))
        run.reason.append(getattr(decider, "reason", "") or "")
        if env.crash is not None or (until is not None and s >= until):
            break
    crash = env.crash
    run.crash = None if crash is None else crash["kind"] if isinstance(crash, dict) else getattr(crash, "kind", None)
    run.struck = list(env.struck)
    run.closest = float(scenario.closest)
    return run


__all__ = ["Animal", "DT", "Driver", "Hole", "Junk", "Level", "Parked", "Run", "Start", "Thing", "Walker", "make", "play"]
