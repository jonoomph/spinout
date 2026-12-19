"""Small fixed placements to check the planner contract before scaling up."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import pid_plan
from .one_road import check_road
from .pid_driver import LaneDriver
from .pid_trial import errors, world
from .recovery import recovered
from .road_scale import MODELS
from .score_pid import Oracle
from .sim import FPS, _drive, run_many

OUT = Path("training/runs/signals")
SEEDS = (102, 702, 801, 802)
OFFSETS = (-1., -.45, .45, 1., "left", "right")


def center_label(telemetry, planner):
    """Track the lane itself, independent of how the teacher chose to return to it."""
    plan = pid_plan.label(telemetry, planner)
    plan[:2] = telemetry.target.road_lateral_error, 10 * telemetry.target.road_heading_error
    stations = planner._last_projection[0] + pid_plan.METRES
    curve = planner._curvatures_at(stations) / pid_plan.SCALE[0]
    plan[3::4] = np.where(stations <= planner.s[-1], curve, np.nan)
    return plan


def trial(name, seed, offset, warmup=6, cfg=None):
    from src.sim.place import Spot, put, way_back

    env = world(seed, "country", cfg)
    check_road(env)
    env.attach_controller(Oracle())
    env._controller.enable()
    if _drive(env, warmup, lambda: None)["ended"] != "time":
        raise ValueError("Warmup failed")
    planner = env._planner
    width = planner.plan_meta["lane_width"]
    left = {"left": width, "right": -width}.get(offset, offset)
    spot = Spot(left, 0., 8.)
    reason = way_back(env, spot)
    # On empty roads retain even off-pavement stress tests, flagged separately.
    put(env, spot)
    trace = []

    class Reference(Oracle):
        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                label = center_label if name == "center" else pid_plan.label
                plan = label(telemetry, planner)
                self.current = pid_plan.decode(telemetry.state, plan, distance_plan=True)
                self.next_capture = env.time + 1 / FPS
            return self.follow(telemetry.state, manual)

    if name in ("merge", "center"):
        driver = Reference()
    else:
        driver = LaneDriver(MODELS["ten"] if name == "baseline" else OUT / f"{name}.onnx")
    env.attach_controller(driver)
    driver.enable()

    def monitor():
        if env.time + 1e-9 >= warmup + (len(trace) + 1) / FPS:
            trace.append(errors(env._telemetry))

    report = _drive(env, warmup + 8, monitor)
    ok = recovered(trace, report["ended"] != "time" or bool(report["violations"]))
    result = dict(seed=seed, offset=offset, left=left, reason=reason, ok=ok,
                  ended=report["ended"], violations=report["violations"],
                  errors=[round(d, 3) for d, _, _ in trace])
    return result


def check(name):
    rows = run_many(trial, [(name, s, x) for s in SEEDS for x in OFFSETS], 6)
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=2))
    for seed in SEEDS:
        print(name, seed, [(r["offset"], r["ok"], (r["errors"] or [None])[-1], r["ended"], r["reason"])
                           for r in rows if r["seed"] == seed], flush=True)


def moving(name, seed, direction):
    """Apply a one-second steering bias without resetting the car or the recurrent state."""
    env = world(seed, "country")
    check_road(env)
    trace = []

    class Nudged(LaneDriver):
        def step(self, telemetry, manual):
            command = super().step(telemetry, manual)
            if 6 <= env.time + 1e-9 < 7:
                gain = max(self.steer_gain(telemetry.state.v_ego), 10.)
                command.steer += direction * 3.5 / gain
                return command.clipped()
            return command

    env.attach_controller(Nudged(MODELS["ten"] if name == "baseline" else OUT / f"{name}.onnx"))
    env._controller.enable()

    def monitor():
        if env.time + 1e-9 >= (len(trace) + 1) / FPS:
            trace.append(errors(env._telemetry))

    report = _drive(env, 14., monitor)
    failed = report["ended"] != "time" or bool(report["violations"]) or len(trace) != 14 * FPS
    prior = max((d for d, _, _ in trace[:60]), default=None)
    peak = max((d for d, _, _ in trace[60:90]), default=None)
    ok = recovered(trace, failed) and prior <= 1.25
    return dict(seed=seed, direction=direction, ended=report["ended"], prior=prior, peak=peak,
                ok=bool(ok), tail=max((d for d, _, _ in trace[-10:]), default=None))


def nudges(names):
    for name in names:
        rows = run_many(moving, [(name, s, sign) for s in SEEDS for sign in (-1, 1)], 4)
        (OUT / f"{name}-moving.json").write_text(json.dumps(rows, indent=2))
        print(name, "moving", [(r["seed"], r["direction"], r["ok"], r["peak"], r["tail"])
                               for r in rows], flush=True)


def full(names, group):
    from .road_scale import OUT as BASE, compare, evaluate

    if group in ("new", "fresh"):
        seeds = (951, 952, 953) if group == "new" else range(1201, 1209)
        refs = run_many(evaluate, [("expert", s, "normal") for s in seeds], 4)
        (OUT / f"{group}-expert.json").write_text(json.dumps(refs, indent=2))
    elif group == "full":
        by_seed = {r["seed"]: r for split in ("train", "reserved")
                   for r in json.loads((BASE / f"{split}-expert.json").read_text())}
        refs = [by_seed[s] for s in (*SEEDS, 803, 804, 805)]
    else:
        refs = json.loads((BASE / f"{group}-expert.json").read_text())
    for name in names:
        path = MODELS["ten"] if name == "baseline" else OUT / f"{name}.onnx"
        rows = run_many(evaluate, [("joint", r["seed"], "normal", path) for r in refs], 6)
        for row, ref in zip(rows, refs, strict=True):
            row.update(compare(row, ref))
        (OUT / f"{name}-{group}.json").write_text(json.dumps(rows, indent=2))
        print(name, [(r["seed"], r["passed"], r["deviation"], r["ended"]) for r in rows], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--nudge", action="store_true")
    group.add_argument("--full", dest="group", action="store_const", const="full")
    group.add_argument("--group", choices=("train", "reserved", "new", "fresh"))
    OUT.mkdir(exist_ok=True, parents=True)
    args = parser.parse_args()
    if (args.group or args.nudge) and set(args.names) & {"center", "merge"}:
        parser.error("Reference drivers are for placement checks only")
    if args.nudge:
        nudges(args.names)
    elif args.group:
        full(args.names, args.group)
    else:
        for name in args.names:
            check(name)
