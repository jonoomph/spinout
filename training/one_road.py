"""One empty road. Train on one expert drive and isolate steering and speed errors."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import pid_plan
from .pid_driver import LaneDriver
from .pid_trial import OUT as PRIOR, demonstration, world
from .score_pid import Oracle
from .sim import FPS, _drive, run_many

OUT = Path("training/runs/one-road")
SEED = 102
SECONDS = 40


def check_road(env):
    if env.world.route.maneuvers or any(stop.kind != "end" for stop in env._planner.stops):
        raise ValueError("This experiment requires an uninterrupted road")


def mix(student, teacher, mode):
    """Only used by assisted diagnostics. Lateral includes bank, heading and curvature."""
    if mode not in ("learned-speed", "learned-steering"):
        raise ValueError(mode)
    lateral, longitudinal = (student, teacher) if mode == "learned-steering" else (teacher, student)
    result = longitudinal.copy()
    result[:2] = lateral[:2]
    result[3::4] = lateral[3::4]
    result[6::4] = lateral[6::4]
    return result


class Assisted(LaneDriver):
    def __init__(self, checkpoint, mode):
        super().__init__(checkpoint)
        self.mode = mode
        self.controls_speed = mode == "learned-steering"

    def step(self, telemetry, manual):
        self.teacher = telemetry
        return super().step(telemetry, manual)

    def accept(self, outputs):
        plan, memory = outputs
        if self.mode == "expert-pose":
            # Diagnostic ceiling for correcting only the two near-field outputs.
            t = self.teacher.target
            plan = plan.copy()
            plan[0, :2] = t.road_lateral_error, 10 * t.road_heading_error
            return super().accept((plan, memory))
        reference = pid_plan.label(self.teacher, self._env._planner)
        super().accept((mix(plan[0], reference, self.mode)[None], memory))


def drive(mode, folder):
    env = world(SEED, "country")
    check_road(env)
    if mode == "expert":
        driver = Oracle()
    elif mode in ("learned-speed", "learned-steering"):
        driver = Assisted(folder / "distance.onnx", mode)
    else:
        driver = LaneDriver((PRIOR if mode == "baseline" else folder) / "distance.onnx")
    env.attach_controller(driver)
    driver.enable()
    trace = []

    def sample():
        if env.time + 1e-9 >= (len(trace) + 1) / FPS:
            s, offset, _ = env._planner._last_projection
            state = env._telemetry.state
            trace.append((s, offset, state.v_ego, np.degrees(state.steering_angle)))

    report = _drive(env, SECONDS, sample)
    return report, np.asarray(trace)


def summarize(report, trace, reference):
    # Compare at the same road station. A slower car sees each bend later.
    s, offset, speed, angle = trace.T
    ref, _, target_speed, target_angle = reference.T
    valid = (s >= ref.min()) & (s <= ref.max())
    stations, indices = np.unique(ref, return_index=True)

    def mae(actual, target):
        if not valid.any():
            return None
        expected = np.interp(s[valid], stations, target[indices])
        return round(float(np.abs(actual[valid] - expected).mean()), 3)

    outside = np.flatnonzero(abs(offset) > 1.25)
    return dict(ended=report["ended"], seconds=report["seconds"], metres=round(float(s[-1] - s[0]), 1),
                first_deviation_s=(int(outside[0]) + 1) / FPS if outside.size else None,
                mean_offset=report["mean_off"], worst_offset=report["worst_off"],
                speed_mae=mae(speed, target_speed), steering_deg_mae=mae(angle, target_angle))


def score(folder):
    modes = ["expert", "learned-steering", "learned-speed", "joint"]
    if (PRIOR / "distance.onnx").is_file():
        modes.insert(1, "baseline")
    runs = run_many(drive, [(m, folder) for m in modes], 5)
    results = {}
    for mode, (report, trace) in zip(modes, runs):
        results[mode] = summarize(report, trace, runs[0][1])
        print(mode, results[mode], flush=True)
        np.savetxt(folder / f"{mode}.csv", trace, delimiter=",", header="station,offset,speed,wheel_deg")
    (folder / "results.json").write_text(json.dumps(results, indent=2))


def verify(folder, lag):
    """Run to the expert finish with a fixed delay in 60 Hz simulation frames."""
    finish = np.loadtxt(folder / "expert.csv", delimiter=",")[-1, 0]
    env = world(SEED, "country")
    check_road(env)

    class Delayed(LaneDriver):
        queued = None

        def accept(self, outputs):
            self.queued = outputs
            self.apply_at = self._env.time + lag / 60

        def step(self, telemetry, manual):
            if self.queued is not None and self._env.time + 1e-9 >= self.apply_at:
                super().accept(self.queued)
                self.queued = None
            return super().step(telemetry, manual)

    driver = (Delayed if lag else LaneDriver)(folder / "distance.onnx")
    env.attach_controller(driver)
    driver.enable()
    offsets = []
    while env.time < SECONDS + 10:
        _, _, done, truncated, _ = env.step(None, [])
        station, offset, _ = env._planner._last_projection
        offsets.append(abs(offset))
        if done or truncated or station >= finish:
            break
    return dict(delay_frames=lag, reached=bool(station >= finish and not env.crash),
                time=round(env.time, 2), worst_offset=round(float(max(offsets)), 3))


def perturbation(seed):
    rng = np.random.default_rng(seed)
    # A new random lateral acceleration bias every 1.5 s.
    hold = round(1.5 * FPS)
    return np.repeat(rng.uniform(-1.6, 1.6, int(SECONDS * FPS) // hold + 1), hold)


def train(folder, steps, disturbances, absolute_speed):
    jobs = [(SEED, "country", None, True, None)]
    jobs.extend((SEED, "country", None, True, perturbation(i)) for i in range(disturbances))
    runs = run_many(demonstration, jobs, 5)
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(seed=SEED, steps=steps, disturbances=disturbances, absolute_speed=absolute_speed)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "lessons.json").write_text(json.dumps([r for r, _ in runs], indent=2))
    for report, _ in runs:
        print("Lesson", report["accepted"], report["worst_off"], report["metres"], flush=True)
    data = [row for r, row in runs if r["accepted"]]
    if runs[0][1] is None or (disturbances and len(data) < 2):
        raise RuntimeError("Missing successful demonstrations")
    from .pid_fit import fit
    fit(data, folder, steps, distance=True, absolute_speed=absolute_speed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check latency after scoring")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--disturbances", type=int, default=0)
    parser.add_argument("--absolute-speed", action="store_true")
    args = parser.parse_args()
    if args.disturbances < 0 or args.steps < 1:
        parser.error("Use a nonnegative disturbance count and positive training steps")
    folder = OUT / f"noise-{args.disturbances}" if args.disturbances else OUT
    if args.absolute_speed:
        folder = folder / "absolute"
    if args.verify:
        checks = run_many(verify, [(folder, lag) for lag in (0, 1, 2)], 3)
        (folder / "delays.json").write_text(json.dumps(checks, indent=2))
        print(checks)
    else:
        if not args.score_only:
            train(folder, args.steps, args.disturbances, args.absolute_speed)
        score(folder)
