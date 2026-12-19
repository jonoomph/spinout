"""Collect complete expert returns from both sides of a generated road."""
import numpy as np

from . import pid_plan
from .one_road import check_road
from .pid_trial import Oracle, errors, world
from .recovery import recovered
from .signal_check import OUT
from .sim import FPS, Views, _drive

CACHE = OUT / "motion"


def accepted(report, trace):
    failed = report["ended"] != "time" or bool(report["violations"]) or report["crash"] is not None
    return len(trace) == 8 * FPS and recovered(trace, failed)


def capture(seed):
    from src.sim.device import Device
    from src.sim.place import Spot, put, way_back

    env = world(seed, "country")
    check_road(env)
    views = Views(Device(env))
    rows = []

    class Teacher(Oracle):
        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                t = telemetry.target
                pose = np.array([t.road_lateral_error, 10 * t.road_heading_error], dtype="f")
                rows.append((*views(), pid_plan.sensors(telemetry.state), pose, errors(telemetry)))
            return super().step(telemetry, manual)

    env.attach_controller(Teacher())
    env._controller.enable()
    rng = np.random.default_rng([seed, 41])
    if _drive(env, rng.uniform(4., 8.), lambda: None)["ended"] != "time":
        raise ValueError("Short warmup")
    results = []
    for i, shift in enumerate(rng.permutation([-.32, .32, -.95, .95])):
        spot = Spot(float(shift * env._planner.plan_meta["lane_width"]),
                    float(rng.uniform(-3, 3)), float(rng.uniform(7, 10)))
        reason = way_back(env, spot)
        # Empty-road stress tests include shoulders. Keep only successful returns.
        put(env, spot)
        rows.clear()
        report = _drive(env, env.time + 8, lambda: None)
        ok = accepted(report, [r[-1] for r in rows])
        key = f"{seed}-return-{i}"
        if ok:
            road, wide, state, pose = [np.stack(x) for x in list(zip(*rows))[:4]]
            np.savez(CACHE / f"{key}.npz", road=road, wide=wide, state=state, pose=pose)
        results.append(dict(key=key, seed=seed, shift=shift, reason=reason, accepted=ok,
                            ended=report["ended"], frames=len(rows), worst=report["worst_off"]))
        if report["ended"] != "time" or report["violations"] or report["crash"] is not None:
            break
    print(seed, "return", sum(r["accepted"] for r in results), "/", len(results), flush=True)
    return results
