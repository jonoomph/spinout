"""Time-limited live scene practice with a rolling buffer and fixed validation drives."""

import argparse
import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .playground import lesson_drive
from .practice import SCENES, evaluate, extra_scenes, metrics, reports, valid_reference
from .sim import expert_report, run_many


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def report(out, state, status):
    checks = state["checks"]
    lines = ["# SpinOut overnight training", "", f"{datetime.now():%F %T} local time — {status}", "",
             f'{state["round"]} rounds, {state["updates"]} optimizer updates, {state["scenes"]} generated training scenes.',
             f'{state["experts"]} accepted expert drives and {state["lessons"]} accepted disturbance drives.',
             f'{state["ticks"]} supervised recovery ticks at 10 Hz. Restarts: {state["restarts"]}.', "",
             "The starting model is the one-round disturbance checkpoint. Each autonomous check uses the same "
             "reserved 40-second scenes. Higher time before the first trigger is better. A long legal wait can trigger too.",
             "", "| Round | Passed | Crashes | Violations | Stalled finishes | Median seconds before trigger |",
             "|---|---|---|---|---|---|"]
    for c in checks:
        lines.append("| {round} | {passed}/{drives} | {crashes} | {violations} | {stationary_finishes} | {median_before_trigger_s} |".format(**c))
    if checks:
        best = max(checks, key=lambda c: (c["passed"], -c["crashes"], -c["violations"],
                                          -c["stationary_finishes"], c["median_before_trigger_s"]))
        lines += ["", f'Best checked model by passes, then fewer crashes, violations and stalled finishes, then trigger time '
                  f'is [round {best["round"]}](round-{best["round"]}.onnx).',
                  f'Change from start to last check in median trigger time is '
                  f'{checks[-1]["median_before_trigger_s"] - checks[0]["median_before_trigger_s"]:+.2f} seconds.',
                  "Repeated validation is used for model selection. Confirm on fresh seeds before claiming generalization."]
    if state.get("error"):
        lines += ["", "Last worker or trainer error", "", state["error"]]
    write(out / "REPORT.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--hours", type=float, default=8)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.json"
    if progress.exists():
        state = json.loads(progress.read_text())
        if time.time() >= state["deadline"]:
            return
        state["restarts"] += 1
    else:
        state = dict(deadline=time.time() + args.hours * 3600, round=0, updates=0, scenes=0, experts=0,
                     lessons=0, ticks=0, checks=[], restarts=0, attempt=0)

    def save(status):
        print(datetime.now(), status, flush=True)
        write(progress, json.dumps(state, indent=2))
        report(out, state, status)

    save("Loading training state")
    try:
        train(args, state, save)
    except Exception as exc:
        state["error"] = repr(exc)[:500]
        save("Interrupted. See run.log for details.")
        raise
    save("Finished")


def train(args, state, save):
    import torch
    from .episode import Policy, DrivingModel, fit, export_stream

    out = args.out
    workers = args.workers
    initial = out / "round-0.onnx"
    if not state["round"]:
        for suffix in (".pt", ".onnx"):
            shutil.copyfile(args.start.with_suffix(suffix), initial.with_suffix(suffix))
    path = out / f'round-{state["round"]}.onnx'
    encoder = DrivingModel(pretrained=False)
    encoder.load_state_dict(torch.load(args.encoder, map_location="cpu", weights_only=True))
    encoder.eval().requires_grad_(False)
    policy = Policy()
    policy.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))

    # Reserve the first seeds independently of worker count. Each training batch is disjoint.
    pool = extra_scenes(10000, 1729)
    if "validation" not in state:
        refs = run_many(expert_report, [(s, 40, w, cfg) for s, w, cfg in pool[:12]], workers)
        state["validation"] = [(s, r) for s, r in zip(pool[:12], refs) if valid_reference(r)][:6]
        if not state["validation"]:
            raise RuntimeError("No valid validation scenes")
        save("Validation scenes selected")

    def check():
        scenes, refs = zip(*state["validation"])
        rows = reports(evaluate(path, scenes, 40, workers))
        scores = metrics(rows, refs)
        write(out / f'check-{state["round"]}.json', json.dumps(rows, indent=2))
        state["checks"].append(dict(round=state["round"], **scores))
        save(f'Checked round {state["round"]}')

    if not state["checks"]:
        check()
    anchors = evaluate(initial, SCENES, 40, workers, expert=True)
    anchors = [e for e in anchors if valid_reference(e["report"])]
    replay = []
    while time.time() < state["deadline"] - 150:
        if shutil.disk_usage(out).free < 5 * 1024**3:
            raise RuntimeError("Less than 5 GiB free")
        i = 12 + state["attempt"] * workers
        scenes = pool[i:i+workers]
        if not scenes:
            break
        state["attempt"] += 1
        n = state["round"] + 1
        save(f"Collecting round {n}")
        demos = evaluate(path, scenes, 60, workers, expert=True)
        lessons = run_many(lesson_drive, [(path, scene, 60, f"1729/{n}/{scene[0]}", True) for scene in scenes], workers)
        good = [e for e in demos if valid_reference(e["report"])]
        corrections = [e for e in lessons if e["report"]["supervised_ticks"]]
        state["scenes"] += len(scenes)
        state["experts"] += len(good)
        state["lessons"] += len(corrections)
        state["ticks"] += sum(e["report"]["supervised_ticks"] for e in corrections)
        write(out / f'batch-{state["attempt"]}.json', json.dumps(dict(scenes=scenes, expert=reports(demos),
                                                                    lessons=reports(lessons)), indent=2))
        if not good and not corrections:
            continue
        replay = (replay + good + corrections)[-96:]
        random.seed(1729+n)
        np.random.seed(1729+n)
        torch.manual_seed(1729+n)
        fit(policy, anchors + replay, 100, 0.0002)
        if not all(torch.isfinite(p).all() for p in policy.parameters()):
            raise RuntimeError("Non-finite model parameters")
        path = out / f"round-{n}.onnx"
        torch.save(policy.state_dict(), path.with_suffix(".pt"))
        export_stream(path, encoder, policy)
        state["round"] = n
        state["updates"] += 100
        save(f"Saved round {n}")
        if n == 1 or n % 4 == 0:
            check()
    if state["checks"][-1]["round"] != state["round"]:
        check()


if __name__ == "__main__":
    main()
