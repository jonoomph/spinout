"""Compare controllers on identical generated lane-following worlds and placements."""
import argparse
import json

from src.controllers.pid import PIDDriveController
from . import pid_plan
from .pid_driver import LaneDriver, Tracker
from .pid_trial import KINDS, OUT, errors, place, world
from .practice import metrics, valid_reference
from .recovery import BASE, recovered
from .sim import FPS, _drive, model_controller, run_many


class Oracle(Tracker):
    """Evaluation only. Send teacher plans through the same compressed interface."""
    controls_speed = True

    def step(self, telemetry, manual):
        if self._env.time + 1e-9 >= self.next_capture:
            self.current = pid_plan.decode(telemetry.state, pid_plan.label(telemetry))
            self.next_capture = self._env.time + 1 / FPS
        return self.follow(telemetry.state, manual)


def drive(name, seed, template, kind=None, seconds=40):
    env = world(seed, template)
    spot = None
    if kind:
        env.attach_controller(PIDDriveController())
        env._controller.enable()
        spot = place(env, seed, kind)
        if not spot:
            return None
    if name == "expert":
        driver = PIDDriveController()
    elif name == "oracle":
        driver = Oracle()
    elif name == "baseline":
        driver = model_controller(str(BASE))
    else:
        driver = LaneDriver(OUT / f"{name}.onnx")
    env.attach_controller(driver)
    driver.enable()
    trace = []
    last = start = env.time
    first = []
    sample = start
    stopped, resumed = set(), set()

    def monitor():
        nonlocal last, sample
        if env.time + 1e-9 < sample:
            return
        sample += 1 / FPS
        d, h, v = errors(env._telemetry)
        trace.append((d, h, v))
        # Observation only. Count a stop at the line followed by a crossing.
        station = env._planner._last_projection
        if station is not None:
            for stop in env._planner.stops:
                if stop.kind not in ("stop_sign", "signal"):
                    continue
                key = (stop.kind, stop.s)
                gap = stop.s - station[0]
                if -0.5 <= gap <= 3 and abs(v) < .25:
                    if stop.kind == "stop_sign" or (stop.state_fn and stop.state_fn(env.time) == "red"):
                        stopped.add(key)
                if key in stopped and gap < -2 and v > 1 and not env.violations:
                    resumed.add(key)
        if abs(v) > .25:
            last = env.time
        if not first and (env.violations or d > 1.25 or env.time - last > 5):
            first.append(round((last if env.time - last > 5 else env.time) - start, 2))

    report = _drive(env, start + (8 if kind else seconds), monitor)
    report.update(seed=seed, world=template, kind=kind)
    report["stopped"] = sorted(k for k, _ in stopped)
    report["resumed"] = sorted(k for k, _ in resumed)
    if first:
        report["trigger_s"] = first[0]
    if kind:
        report["spot"] = vars(spot)
        report["recovered"] = recovered(trace, report["ended"] != "time" or bool(report["violations"]))
    return report


def score(name):
    scenes = [(s, template) for s in (101, 102, 103) for template in ("country", "town")]
    drills = [(s, "country", k) for s in (201, 202, 203) for k in KINDS]
    rows = run_many(drive, [(name, *case) for case in scenes + drills], 5)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(json.dumps(rows, indent=2))
    refs = json.loads((OUT / "expert.json").read_text())
    pairs = [(r, ref) for r, ref in zip(rows[:len(scenes)], refs) if valid_reference(ref)]
    result = metrics([r for r, _ in pairs], [ref for _, ref in pairs])
    trials = []
    for row, ref in zip(rows[len(scenes):], refs[len(scenes):]):
        if row is None and ref is None:
            continue
        if not row or not ref or row["spot"] != ref["spot"]:
            raise ValueError("Unmatched placement")
        trials.append(row)
    print(name, result, "recovered", sum(r["recovered"] for r in trials), "of", len(trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lights", action="store_true", help="extend town drives through a red light")
    parser.add_argument("names", nargs="+", choices=["expert", "oracle", "baseline", "planner", "distance"])
    args = parser.parse_args()
    for name in args.names:
        if args.lights:
            rows = run_many(drive, [(name, seed, "town", None, 60) for seed in (1, 101)], 2)
            OUT.mkdir(exist_ok=True, parents=True)
            (OUT / (name + "-lights.json")).write_text(json.dumps(rows, indent=2))
            for r in rows:
                print(name, r["seed"], r["stopped"], r["resumed"], r["violations"], r["ended"])
        else:
            score(name)
