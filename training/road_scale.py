"""Compare the one-road and ten-road models on fixed, disjoint country roads."""
import argparse
import hashlib
import json

import numpy as np

from .one_road import OUT as SINGLE, SEED, SECONDS, Assisted, check_road, perturbation
from .pid_driver import LaneDriver
from .pid_trial import Oracle, demonstration
from .practice import valid_reference
from .sim import RUNS, _drive, open_env, run_many

OUT = RUNS / "ten-roads"
TRAIN = (SEED, *range(701, 707), 708, 709, 711)


def lessons(seeds=TRAIN, disturbances=6, workers=7):
    for seed in seeds:
        jobs = [(seed, "country", None, True, noise)
                for noise in [None, *(perturbation(i) for i in range(disturbances))]]
        runs = run_many(demonstration, jobs, workers)
        (OUT / f"lessons-{seed}.json").write_text(json.dumps([r for r, _ in runs], indent=2))
        accepted = [row for report, row in runs if report["accepted"]]
        print("Accepted", len(accepted), "on", seed, flush=True)
        if runs[0][1] is None or len(accepted) < 2:
            raise RuntimeError(f"Missing clean or disturbed drive on {seed}")
        yield from accepted


def train(reuse=False):
    from .pid_fit import fit
    OUT.mkdir(parents=True, exist_ok=True)
    fit(None if reuse else lessons(), OUT, 5000, distance=True, absolute_speed=True,
        intermediate=500, cache=OUT / "features.pt")


RESERVED = tuple(range(801, 811))
CHANGES = {
    "evening": {"sun_time_hours": 18.5},
    "rain": {"weather": "wet", "precipitation": "rain", "precipitation_strength": .6},
    "car": {"car_index": 1},
}
OFFSETS = {"left": .45, "right": -.45}
MODELS = {
    "one": SINGLE / "noise-6/absolute/distance.onnx",
    "early": OUT / "distance-500.onnx",
    "ten": OUT / "distance.onnx",
}


def evaluate(name, seed, change, checkpoint=None, cfg=None):
    from src.sim.place import Spot, put, way_back

    env = open_env(seed, "country", {**(cfg or {}), "stay_in_lane": True, **CHANGES.get(change, {})})
    check_road(env)
    geometry = hashlib.sha256(env.world.route.points.tobytes()).hexdigest()
    if change in OFFSETS:
        env.attach_controller(Oracle())
        env._controller.enable()
        _drive(env, 5, lambda: None)
        spot = Spot(OFFSETS[change], 0., float(env._telemetry.state.v_ego))
        reason = way_back(env, spot)
        if reason:
            raise ValueError(reason)
        put(env, spot)
    if name == "expert":
        driver = Oracle()
    elif name in ("learned-speed", "learned-steering", "expert-pose"):
        driver = Assisted(checkpoint or MODELS["ten"], name)
    else:
        driver = LaneDriver(checkpoint or MODELS[name])
    env.attach_controller(driver)
    driver.enable()
    start = env.time
    origin = env._planner._last_projection[0]
    deviation = None
    offset2 = None

    def monitor():
        nonlocal deviation, offset2
        offset = abs(float(env._planner._last_projection[1]))
        if deviation is None and offset > 1.25:
            deviation = round(env.time - start, 2)
        if offset2 is None and env.time - start >= 2 - 1e-9:
            offset2 = round(offset, 3)

    r = _drive(env, start + SECONDS, monitor)
    return dict(seed=seed, change=change, geometry=geometry, ended=r["ended"],
                metres=round(r["metres"] - float(origin), 1), worst_off=r["worst_off"],
                mean_off=r["mean_off"], stationary_end_s=r["stationary_end_s"],
                violations=r["violations"], deviation=deviation, offset2=offset2,
                duration=round(r["seconds"] - start, 2))


def compare(r, ref):
    if any(r[k] != ref[k] for k in ("seed", "change", "geometry")):
        raise ValueError("Different roads")
    if not valid_reference(ref) or ref["metres"] < 1:
        raise ValueError(f"Invalid reference {ref}")
    progress = r["metres"] / ref["metres"]
    passed = valid_reference(r) and progress >= .8 and r["stationary_end_s"] < 4
    return dict(progress=round(progress, 3), passed=passed)


def score(name, group):
    cases = [(s, "normal") for s in (TRAIN if group == "train" else RESERVED)]
    if group == "conditions":
        cases = [(SEED, k) for k in ("normal", *CHANGES, *OFFSETS)]
    reference = OUT / f"{group}-expert.json"
    if name != "expert" and not reference.is_file():
        raise ValueError(f"Run the expert on {group} first")
    rows = run_many(evaluate, [(name, *case) for case in cases], 5)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{group}-{name}.json"
    refs = rows if name == "expert" else json.loads(reference.read_text())
    for r, ref in zip(rows, refs, strict=True):
        if group == "conditions" and r["geometry"] != rows[0]["geometry"]:
            raise ValueError("Road geometry changed")
        r.update(compare(r, ref))
    dest.write_text(json.dumps(rows, indent=2))
    print(group, name, sum(r["passed"] for r in rows), "/", len(rows),
          "median progress", np.median([r["progress"] for r in rows]),
          "crashes", sum(r["ended"] == "crash" for r in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="use previously encoded ten-road lessons")
    parser.add_argument("--group", choices=["conditions", "reserved", "train"], default="reserved")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if not args.train and not args.models:
        parser.error("Choose --train or list the models to score")
    if set(args.models) - {"expert", "learned-speed", "learned-steering", "expert-pose", *MODELS}:
        parser.error("Choose from expert, one, early, ten, learned-speed, learned-steering and expert-pose")
    if args.train:
        train(args.reuse)
    for name in args.models:
        score(name, args.group)
