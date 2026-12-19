"""Generate separate, whole expert returns and normal drives for pose learning."""
import argparse
import json

import numpy as np

from . import pid_plan
from .one_road import check_road
from .pid_driver import LaneDriver
from .pid_trial import errors, world
from .practice import valid_reference
from .recovery import recovered
from .road_scale import TRAIN
from .score_pid import Oracle
from .signal_check import OUT
from .sim import FPS, Views, _drive, run_many

CACHE = OUT / "motion"
VALIDATION = (801, 802, 803, 804, 805)


def accepted(report, trace, kind):
    failed = report["ended"] != "time" or bool(report["violations"]) or report["crash"] is not None
    duration = 8 if kind == "return" else 40
    if failed or len(trace) != duration * FPS:
        return False
    return valid_reference(report) if kind == "normal" else recovered(trace, False)


def capture(seed, kind):
    from src.sim.device import Device
    from src.sim.place import Spot, put, way_back

    env = world(seed, "country")
    check_road(env)
    views = Views(Device(env))
    rows = []
    # Force short real steering mistakes during the drive, keeping all memory intact.
    noise = np.zeros(int(40 * FPS))
    if kind == "push":
        rng = np.random.default_rng([seed, 42])
        for start in range(45, 350, 50):
            noise[start:start + rng.integers(7, 13)] = rng.choice([-1., 1.]) * rng.uniform(2., 4.)

    learner = LaneDriver(OUT / "fusion-motion.onnx") if kind == "student" else None
    if learner:
        learner.reset()
    assisted = []

    class Teacher(Oracle):
        takeover_until = 0.

        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                t = telemetry.target
                pose = np.array([t.road_lateral_error, 10 * t.road_heading_error], dtype="f")
                rows.append((*views(), pid_plan.sensors(telemetry.state), pose, errors(telemetry)))
                if learner:
                    # Keep the learner's history current even while the expert is driving.
                    road, wide, state = rows[-1][:3]
                    feed = dict(road=road[None], wide=wide[None], scalars=state[None], memory=learner.memory)
                    plan, learner.memory = learner.session.run([learner.output, "next_memory"], feed)
                    if abs(pose[0]) > .65 or abs(pose[1]) > np.radians(4.5) * 10:
                        self.takeover_until = env.time + 2.
                    takeover = env.time < self.takeover_until or env.time >= 37.
                    assisted.append(takeover)
                    if not takeover:
                        self.current = pid_plan.decode(telemetry.state, plan[0], distance_plan=True)
                        self.next_capture = env.time + 1 / FPS
            command = super().step(telemetry, manual)
            if kind == "push" and telemetry.state.v_ego > 3:
                gain = max(self.steer_gain(telemetry.state.v_ego), 10.)
                command.steer += noise[len(rows) - 1] / gain
                return command.clipped()
            return command

    env.attach_controller(Teacher())
    env._controller.enable()
    rng = np.random.default_rng([seed, 41])
    if kind == "return":
        if _drive(env, rng.uniform(4., 8.), lambda: None)["ended"] != "time":
            raise ValueError("Short warmup")
        shifts = rng.permutation([-.32, .32, -.95, .95])
    else:
        shifts = [0.]
    results = []
    for i, shift in enumerate(shifts):
        reason = ""
        if kind == "return":
            spot = Spot(float(shift * env._planner.plan_meta["lane_width"]),
                        float(rng.uniform(-3, 3)), float(rng.uniform(7, 10)))
            reason = way_back(env, spot)
            # Empty-road stress tests include the shoulder. Retain only successful returns.
            put(env, spot)
        rows.clear()
        duration = 8 if kind == "return" else 40
        report = _drive(env, env.time + duration, lambda: None)
        ok = accepted(report, [r[-1] for r in rows], kind)
        key = f"{seed}-{kind}-{i}"
        if ok:
            road, wide, state, pose = [np.stack(x) for x in list(zip(*rows))[:4]]
            np.savez(CACHE / f"{key}.npz", road=road, wide=wide, state=state, pose=pose)
        results.append(dict(key=key, seed=seed, shift=shift, reason=reason, accepted=ok,
                            ended=report["ended"], frames=len(rows), worst=report["worst_off"],
                            assisted=int(sum(assisted))))
        if report["ended"] != "time" or report["violations"] or report["crash"] is not None:
            break
    print(seed, kind, sum(r["accepted"] for r in results), "/", len(results), flush=True)
    return results


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true")
    mode.add_argument("--student", action="store_true")
    args = parser.parse_args()
    if args.student or args.push:
        kind = "student" if args.student else "push"
        jobs = [(s, kind) for s in TRAIN]
        filename = f"{kind}.json"
    else:
        jobs = [(s, d) for s in TRAIN + VALIDATION for d in ("return", "normal")]
        filename = "manifest.json"
    reports = run_many(capture, jobs, 5)
    (CACHE / filename).write_text(json.dumps(sum(reports, []), indent=2))
