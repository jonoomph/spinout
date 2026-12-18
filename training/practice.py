"""Train on entire live drives, rewind before the first failure, then demonstrate and retry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .sim import FPS, _drive, model_controller, open_env, run_many


def state(env):
    body = env.car.body
    return np.concatenate(([env.time], body.pos, body.vel, body.angvel,
                           body.rot.rotate(np.array([0., 0., 1.]))))


def drive(path, scene, seconds, expert=False, prefix=None, tracking="direct", pixels=False):
    """Replay prior controls from reset, then use either PID or the current policy."""
    from src.sim.control_api import DriverCommand

    seed, world, *config = scene
    env = open_env(seed, world, *config)
    x, y, commands, poses, trim = [], [], [], [], []
    if pixels and (not expert or prefix is not None):
        raise ValueError("Pixel collection requires a continuous expert drive")
    images = []
    triggers = []
    start = 0 if prefix is None else len(prefix["commands"])

    def step(driver, telemetry, manual):
        poses.append(state(env))
        trim.append((driver._trim, driver._prev_v, driver._accel))
        if len(commands) < start:
            # Advance the *new* network's memory using the original history.
            driver.predict()
            command = DriverCommand(*prefix["commands"][len(commands)])
            target = driver.unlabeled()
        elif expert:
            command, target = driver.expert_sample(telemetry, manual, pixels=pixels)
            if pixels:
                images.append(driver.pixels)
        else:
            command = driver.command(telemetry, manual)
            target = driver.unlabeled()
        commands.append((command.steer, command.throttle, command.brake))
        x.append(driver.features)
        y.append(target)
        return command

    driver = model_controller(str(path), lesson=step, tracking=tracking)
    driver.attach(env)
    env.attach_controller(driver)
    driver.enable()
    history = []
    if start:
        while env.time < prefix["pose"][0] - 1e-9:
            _, _, ended, truncated, _ = env.step(None, [])
            where = env._planner._last_projection
            if where is not None:
                history.append((env.time, float(where[0]), abs(float(where[1])), abs(env._telemetry.state.v_ego)))
            if ended or truncated:
                raise RuntimeError("Replay ended before the requested branch")
        if len(commands) != start or not np.allclose(state(env), prefix["pose"], rtol=0., atol=1e-6):
            raise RuntimeError("Divergent replay, refusing to train or score this branch")
        driver._trim, driver._prev_v, driver._accel = prefix["trim"]
    if expert:
        if start:
            driver.take_over(seconds + 1)
        else:
            driver.expert, driver.expert_until = True, seconds + 1

    last_moving = env.time

    def monitor():
        nonlocal last_moving
        where = env._planner._last_projection
        if abs(env._telemetry.state.v_ego) > 0.25:
            last_moving = env.time
        if triggers:
            return
        if env.violations:
            triggers.append((env.time, env.violations[0]["kind"]))
        elif where is not None and abs(where[1]) > 1.25:
            triggers.append((env.time, "deviation"))
        elif env.time - last_moving > 5:
            triggers.append((last_moving, "standstill"))

    report = _drive(env, seconds, monitor, history=history)
    report.update(seed=seed, world=env.world.network.template, branch_s=round(start / FPS, 2))
    if config:
        report.update(car=env.car_info, weather=env.weather, terrain=str(env.terrain_type),
                      hour=config[0]["sun_time_hours"])
    if not triggers and report["ended"] in ("crash", "off_terrain"):
        triggers.append((env.time, report["ended"]))
    if triggers:
        report.update(trigger=triggers[0][1], trigger_s=round(float(triggers[0][0]), 2))
    if expert:
        episode = dict(report=report, x=np.stack(x), y=np.asarray(y, dtype=np.float32))
        if pixels:
            episode["images"] = np.stack(images)
        return episode
    return dict(report=report, commands=commands, poses=poses, trim=trim)


SCENES = [(1, None), (1, "town"), (18, "town"), (21, "town"), (24, "town")]


def extra_scenes(count, seed):
    """Vary the conditions deterministically so that every branch can be replayed."""
    if not count:
        return []
    from src.sim.environment import DATA_DIR

    cars = len(json.loads((DATA_DIR / "cars.json").read_text()))
    rng = np.random.default_rng(seed)
    used = {s for s, _ in SCENES}
    scenes = []
    while len(scenes) < count:
        scene_seed = int(rng.integers(2**31))
        if scene_seed in used:
            continue
        used.add(scene_seed)
        config = dict(car_index=int(rng.integers(cars)), weather=None, precipitation=None,
                      sun_time_hours=float(rng.uniform(5, 23)))
        scenes.append((scene_seed, None, config))
    return scenes


def rewind(run, seconds):
    report = run["report"]
    before = report.get("trigger_s", report["seconds"]) - seconds
    i = min(max(0, round(before * FPS)), len(run["commands"]) - 1)
    return dict(commands=run["commands"][:i], pose=run["poses"][i], trim=run["trim"][i])


def passed(report, reference):
    """Smoke criterion, including the first turn where the expert finished one."""
    turns = [turn for turn in reference["turns"] if turn["reached_exit"]]
    passed_turn = not turns or any(t["reached_exit"] and t["direction"] == turns[0]["direction"]
                                   for t in report["turns"])
    return (report["ended"] in ("time", "route_end") and not report["violations"]
            and report["worst_off"] <= 1.25 and report["metres"] >= 0.8 * reference["metres"]
            and report["signs_passed"] >= reference["signs_passed"] and passed_turn
            and report["stationary_end_s"] <= max(4., reference["stationary_end_s"] + 1))


def evaluate(path, scenes, seconds, workers, prefixes=None, expert=False):
    jobs = [(path, s, seconds, expert, prefixes[i] if prefixes else None) for i, s in enumerate(scenes)]
    return run_many(drive, jobs, workers)


def reports(rows):
    return [row["report"] for row in rows]


def teach(path, encoder, policy, episodes, steps, lr, seed):
    import lightning as L
    import torch
    from .episode import export_stream, fit

    L.seed_everything(seed)
    fit(policy, episodes, steps, lr)
    torch.save(policy.state_dict(), path.with_suffix(".pt"))
    export_stream(path, encoder, policy)


def practice(encoder, policy, scenes, examples, runs, summary, args, previous=()):
    from copy import deepcopy

    references = reports(examples)
    replay = list(previous)
    for number in range(len(summary["rounds"]) + 1, args.rounds + 1):
        parent = args.out / f"round-{number-1}.onnx"
        prefixes = None
        if args.lesson == "rewind":
            indices = [i for i, r in enumerate(runs) if not passed(r["report"], references[i])]
            if not indices:
                break
            lead = args.rewind[min(number, len(args.rewind)) - 1]
            prefixes = [rewind(runs[i], lead) for i in indices]
            selected = [scenes[i] for i in indices]
            demos = evaluate(parent, selected, args.seconds, args.workers, prefixes, expert=True)
            accepted = [i for i, d in enumerate(demos) if passed(d["report"], references[indices[i]])]
        else:
            from .playground import lesson_drive

            indices = list(range(len(scenes)))
            jobs = [(parent, scene, args.seconds, f"{args.seed}/{number}/{scene[0]}/{scene[1]}",
                     args.lesson == "disturb", args.guard_stops) for scene in scenes]
            demos = run_many(lesson_drive, jobs, args.workers)
            accepted = [i for i, d in enumerate(demos) if d["report"]["supervised_ticks"]]
        record = {"round": number, "scene_indices": indices, "expert": reports(demos),
                  "accepted_indices": [indices[i] for i in accepted]}
        if prefixes:
            record["rewind"] = lead
        else:
            events = [e for d in demos for e in d["report"]["events"]]
            record["lesson_metrics"] = {
                "disturbances": sum("action" in e for e in events),
                "takeovers": sum("takeover" in e for e in events),
                "handbacks": sum("handback" in e for e in events),
                "accepted_drives": len(accepted),
                "supervised_ticks": sum(d["report"]["supervised_ticks"] for d in demos),
            }
        summary["rounds"].append(record)
        if not accepted:
            record["unassisted"] = reports(runs)
            save(summary, args.out)
            break
        replay.extend((indices[i], demos[i]) for i in accepted)
        replay = replay[-args.buffer:]
        # Equal optimizer steps and batch sizes, with ordinary expert examples
        # taking the place of each recovery in the control branch.
        if args.control:
            control = args.out / f"control-{number}.onnx"
            repeats = [examples[i] for i, _ in replay]
            teach(control, encoder, deepcopy(policy), examples + repeats, args.updates, args.lr, args.seed + number)
            if prefixes:
                record["control_retry"] = reports(evaluate(control, selected, args.seconds, args.workers, prefixes))
            record["control_unassisted"] = reports(evaluate(control, scenes, args.seconds, args.workers))
        path = args.out / f"round-{number}.onnx"
        teach(path, encoder, policy, examples + [d for _, d in replay], args.updates, args.lr, args.seed + number)
        if prefixes:
            record["retry"] = reports(evaluate(path, selected, args.seconds, args.workers, prefixes))
        runs = evaluate(path, scenes, args.seconds, args.workers)
        record["unassisted"] = reports(runs)
        save(summary, args.out)


def metrics(rows, references):
    """Partial progress alongside the whole-drive gate. Count violations separately."""
    turns = [r["turns"][0] for r, ref in zip(rows, references)
             if ref["turns"] and ref["turns"][0]["reached_exit"] and r["turns"]]
    first = [r.get("trigger_s", r["seconds"]) for r in rows]
    return {
        "drives": len(rows),
        "median_before_trigger_s": round(float(np.median(first)), 2) if first else None,
        "passed": sum(passed(r, ref) for r, ref in zip(rows, references)),
        "crashes": sum(r["ended"] == "crash" for r in rows),
        "violations": sum(len(r["violations"]) for r in rows),
        "stationary_finishes": sum(r["stationary_end_s"] >= 4 for r in rows),
        "first_turns_expected": sum(bool(r["turns"] and r["turns"][0]["reached_exit"]) for r in references),
        "first_turns_on_route": sum(t["reached_exit"] and t["worst_off"] is not None and t["worst_off"] <= 1.25
                                    for t in turns),
    }


def holdout(paths, scenes, seconds, workers):
    """Score fixed, unseen scenes after training. No observations enter the buffer."""
    from .sim import expert_report

    jobs = [(seed, seconds, world, cfg) for seed, world, cfg in scenes]
    references = run_many(expert_report, jobs, workers)
    result = {"scenes": scenes, "expert": references, "models": {}}
    valid = [i for i, ref in enumerate(references) if valid_reference(ref)]
    result["scored_indices"] = valid
    for path in paths:
        rows = reports(evaluate(path, scenes, seconds, workers))
        scores = metrics([rows[i] for i in valid], [references[i] for i in valid])
        result["models"][path.stem] = {"drives": rows, "metrics": scores}
    return result


def valid_reference(reference):
    return (reference["ended"] in ("time", "route_end") and not reference["violations"]
            and reference["worst_off"] <= 1.25)


def save(summary, out):
    latest = summary["rounds"][-1] if summary["rounds"] else {}
    rows = latest.get("unassisted", summary["baseline"])
    summary["baseline_metrics"] = metrics(summary["baseline"], summary["expert"])
    for result in summary["rounds"]:
        result["metrics"] = metrics(result["unassisted"], summary["expert"])
        if "control_unassisted" in result:
            result["control_metrics"] = metrics(result["control_unassisted"], summary["expert"])
    print(f"Round {len(summary['rounds'])} from reset: {metrics(rows, summary['expert'])}", flush=True)
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2, default=str))
    tmp.replace(out / "summary.json")


def main():
    import lightning as L
    import torch
    from .episode import Policy, export_stream
    from .model import DrivingModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("training/runs/practice"))
    parser.add_argument("--encoder", type=Path, help="single-frame .pt for the frozen cameras (default ImageNet)")
    parser.add_argument("--seconds", type=float, default=40)
    parser.add_argument("--extra-scenes", type=int, default=0, help="additional randomized empty-road scenes")
    parser.add_argument("--holdout", type=int, default=0, help="unseen scenes for baseline and final evaluation only")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--steps", type=int, default=250, help="initial updates on whole expert drives")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--rewind", type=float, nargs="+", default=[4.0],
                        help="seconds before failure per round, repeating the last setting")
    parser.add_argument("--updates", type=int, default=100, help="optimizer updates per practice round")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--buffer", type=int, default=20, help="maximum recovery episodes in addition to the expert drives")
    parser.add_argument("--lesson", choices=("rewind", "correct", "disturb"), default="rewind",
                        help="rewind once, repeatedly correct, or also inject seeded driving errors")
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--plan", action="store_true", help="train future path and road geometry with control")
    plans.add_argument("--plan-probe", type=Path, help="freeze an existing 12-input policy and fit only its plan head")
    parser.add_argument("--guard-stops", action="store_true", help="ask the expert to demonstrate planned stops")
    parser.add_argument("--control", action="store_true", help="compare with equal updates on repeated original drives")
    args = parser.parse_args()
    if args.guard_stops and args.lesson == "rewind":
        parser.error("--guard-stops requires --lesson correct or disturb")
    if (min(args.workers, args.seconds, args.buffer, args.steps, args.updates, args.lr) <= 0
            or min(*args.rewind, args.rounds, args.extra_scenes, args.holdout, args.seed) < 0):
        parser.error("Invalid duration, step count, worker count, replay size or learning rate")

    args.out.mkdir(parents=True, exist_ok=True)
    L.seed_everything(args.seed, workers=True)
    encoder = DrivingModel(pretrained=args.encoder is None)
    if args.encoder:
        encoder.load_state_dict(torch.load(args.encoder, map_location="cpu", weights_only=True))
    encoder.eval().requires_grad_(False)
    policy = Policy(planning=args.plan or args.plan_probe is not None,
                    feedback=args.plan)
    if args.plan_probe:
        if not args.encoder:
            parser.error("--plan-probe needs the original --encoder")
        weights = torch.load(args.plan_probe, map_location="cpu", weights_only=True)
        missing, unexpected = policy.load_state_dict(weights, strict=False)
        if set(missing) != {"plan.weight", "plan.bias"} or unexpected:
            parser.error("--plan-probe expects a complete control-only policy")
        policy.requires_grad_(False)
        policy.plan.requires_grad_(True)
    initial = args.out / "initial.onnx"
    export_stream(initial, encoder, policy)
    random_scenes = extra_scenes(args.extra_scenes + args.holdout, args.seed)
    requested = SCENES + random_scenes[:args.extra_scenes]
    gathered = evaluate(initial, requested, args.seconds, args.workers, expert=True)
    examples, scenes, excluded = [], [], []
    for scene, episode in zip(requested, gathered):
        reference = episode["report"]
        if not valid_reference(reference):
            if scene in SCENES:
                raise RuntimeError(f"Expert failed the reference drive: {reference}")
            excluded.append(reference)
            continue
        scenes.append(scene)
        examples.append(episode)
    path = args.out / "round-0.onnx"
    teach(path, encoder, policy, examples, args.steps, 0.002, args.seed)
    runs = evaluate(path, scenes, args.seconds, args.workers)
    summary = {"args": vars(args), "scenes": scenes, "excluded": excluded,
               "expert": reports(examples), "baseline": reports(runs), "rounds": []}
    save(summary, args.out)
    practice(encoder, policy, scenes, examples, runs, summary, args)
    if args.holdout:
        trained = [r["round"] for r in summary["rounds"] if r["accepted_indices"]]
        paths = [path]
        if trained:
            paths.append(args.out / f"round-{trained[-1]}.onnx")
        result = holdout(paths, random_scenes[args.extra_scenes:], args.seconds, args.workers)
        (args.out / "holdout.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
