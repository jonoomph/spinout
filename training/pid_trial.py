"""Train a fresh lane planner on whole drives and score it through the game's controllers."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import pid_plan
from .practice import valid_reference
from .recovery import recovered
from .pid_driver import Tracker
from .sim import FPS, Views, _drive, open_env, run_many

OUT = Path("training/runs/lane-pid")
KINDS = ("center", "lane", "across_in", "across_out")


class Oracle(Tracker):
    """Expert control for supervised examples and comparisons. Send teacher plans through the same compressed interface."""
    controls_speed = True

    def step(self, telemetry, manual):
        if self._env.time + 1e-9 >= self.next_capture:
            self.current = pid_plan.decode(telemetry.state, pid_plan.label(telemetry))
            self.next_capture = self._env.time + 1 / FPS
        return self.follow(telemetry.state, manual)


def world(seed, template, cfg=None):
    env = open_env(seed, template, {**(cfg or {}), "stay_in_lane": True})
    route = env.world.route
    if route.lane_changes or any(m["kind"] != "straight" for m in route.maneuvers):
        raise ValueError("Unexpected maneuver in lane practice")
    return env


def place(env, seed, kind):
    from src.sim.place import Spot, put, way_back
    from .recovery import spot_for
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    warmup = _drive(env, 4., lambda: None)
    if warmup["ended"] != "time" or warmup["violations"]:
        return None
    if kind.startswith("across"):
        # Just across the divider, never a full lane away. Preserve the expert feasibility check.
        side = -env.world.convention.side_sign
        for _ in range(12):
            angle = side * rng.uniform(2., 6.) * (-1 if kind.endswith("in") else 1)
            spot = Spot(side * rng.uniform(1.9, 2.3), angle, rng.uniform(3., 6.))
            if not way_back(env, spot):
                break
        else:
            return None
    else:
        spot = spot_for(env, kind, rng)
    if spot:
        put(env, spot)
    return spot


def demonstration(seed, template, kind=None, distance=False, steering_noise=None):
    from src.controllers.pid import PIDDriveController
    from src.sim.device import Device

    env = world(seed, template)
    views = Views(Device(env))
    rows, trace = [], []

    class Teacher(PIDDriveController):
        def step(self, telemetry, manual):
            if collecting:
                target = pid_plan.label(telemetry, env._planner if distance else None)
                rows.append((*views(), pid_plan.sensors(telemetry.state), target))
                trace.append(errors(telemetry))
            command = super().step(telemetry, manual)
            if steering_noise is not None and collecting and telemetry.state.v_ego > 3:
                # Perturb the real car only after saving the clean expert plan.
                gain = self.steer_gain(telemetry.state.v_ego)
                command.steer += steering_noise[len(rows) - 1] / max(gain, 10.)
                return command.clipped()
            return command

    teacher = Teacher(control_rate_hz=10.)
    env.attach_controller(teacher)
    teacher.enable()
    collecting = False
    spot = place(env, seed, kind) if kind else None
    if kind and not spot:
        return {"skipped": True}, None
    collecting = True
    report = _drive(env, env.time + (8 if kind else 40), lambda: None)
    ok = valid_reference(report)
    if kind:
        report["spot"] = vars(spot)
        ok = recovered(trace, report["ended"] != "time" or bool(report["violations"]))
    report["accepted"] = ok
    return report, tuple(np.stack(v) for v in zip(*rows)) if ok else None


def errors(t):
    return abs(t.target.road_lateral_error), abs(t.target.road_heading_error), t.state.v_ego


def collect(distance=False):
    scenes = [(s, template) for s in range(1, 7) for template in ("country", "town")]
    scenes += [(s, "country", k) for s in range(11, 17) for k in KINDS]
    jobs = [(s, w, k[0] if k else None, distance) for s, w, *k in scenes]
    data = run_many(demonstration, jobs, 5)
    OUT.mkdir(exist_ok=True, parents=True)
    log = "distance-demonstrations.json" if distance else "demonstrations.json"
    (OUT / log).write_text(json.dumps([scenes, [r for r, _ in data]], indent=2))
    return [d for _, d in data if d is not None]


def train(steps, distance=False):
    data = collect(distance)
    print("Accepted", len(data), "drives", flush=True)
    from .pid_fit import fit
    fit(data, OUT, steps, distance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--distance", action="store_true")
    args = parser.parse_args()
    train(args.steps, args.distance)
