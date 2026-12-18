"""Compare live driving variants on identical expert frames, then evaluate without help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .memorize import seeds_of, table, train
from .sim import FPS, SCALARS, expert_drive, model_drive, run_many


def examples(drives, steps, feedback):
    """Keep sequences within one drive. Only trim incomplete tails."""
    lengths = [len(d["steer"]) // steps * steps for d in drives]
    if not all(lengths):
        raise ValueError("Each drive must have at least one complete sequence")
    data = {k: np.concatenate([d[k][:n] for d, n in zip(drives, lengths)]) for k in drives[0]}
    if not feedback:
        data["scalars"] = data["scalars"][:, :len(SCALARS)]
    return data


def speed_targets(drives):
    """One second ahead, in units of 10 m/s. Never look into the next drive."""
    horizon = int(FPS)
    targets = []
    for drive in drives:
        target = np.full(len(drive["steer"]), np.nan, dtype=np.float32)
        target[:-horizon] = drive["scalars"][horizon:, 0] * 30.0 / 10.0
        targets.append(target)
    return np.concatenate(targets)


def matched_data(original, additions, total, seed):
    """Fill unused recovery slots with expert frames for an equal number of updates."""
    missing = total - sum(len(a["steer"]) for a in additions)
    sample = np.random.default_rng(seed).choice(len(original["steer"]), missing)
    return {k: np.concatenate([v] + [a[k] for a in additions] + [v[sample]]) for k, v in original.items()}


def main():
    import lightning as L
    import torch

    from .model import DrivingModel, SpeedController, export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=seeds_of, default=[1, 2, 7])
    parser.add_argument("--seconds", type=float, default=40)
    parser.add_argument("--town-seeds", type=seeds_of, default=[],
                        help="append these seeds with the town layout, e.g. --seeds 1 --town-seeds 3,21,24")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=41, help="training RNG seed")
    parser.add_argument("--out", type=Path, default=Path("training/runs/compare"))
    parser.add_argument("--variants", nargs="+", choices=["base", "feedback", "group", "gru", "lstm", "speed"],
                        default=["base", "feedback", "group", "gru"])
    parser.add_argument("--pedal-check", action="store_true", help="also evaluate pedals with expert steering")
    parser.add_argument("--recoveries", action="store_true", help="compare two takeover rules with extra training")
    args = parser.parse_args()
    if args.recoveries and "base" not in args.variants:
        parser.error("--recoveries needs the base variant")
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = [(s, None) for s in args.seeds] + [(s, "town") for s in args.town_seeds]
    drives = run_many(expert_drive, [(s, args.seconds, world, 0, True) for s, world in scenes], args.workers)
    experts = [d.pop("report") for d in drives]
    summary = {"args": vars(args), "expert": experts}

    def evaluate(name, model, data, steps=1, continuation=False):
        out = args.out / name
        out.mkdir(exist_ok=True)
        model = train(data, 10 if continuation else args.epochs, 64, 1e-4 if continuation else 3e-4,
                      out, model, steps=steps)
        path = out / "base.onnx"
        export(SpeedController(model) if name == "speed" else model, str(path))
        torch.save(model.state_dict(), out / "base.pt")
        torch.cuda.empty_cache()
        for mode in (["full", "pedals"] if args.pedal_check else ["full"]):
            jobs = [(str(path), s, args.seconds, world, mode) for s, world in scenes]
            rows = run_many(model_drive, jobs, args.workers)
            summary[name if mode == "full" else name + "_pedals"] = rows
            print(name, mode, flush=True)
            table(experts, rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    for name in args.variants:
        L.seed_everything(args.seed, workers=True)
        steps = 16 if name in ("group", "gru", "lstm") else 1
        model = DrivingModel(feedback=name == "feedback", memory=256 if name in ("gru", "lstm") else 0,
                             lstm=name == "lstm")
        # Keep the shuffled window order identical across both sequence experiments.
        if steps > 1:
            torch.manual_seed(args.seed)
        data = examples(drives, steps, name == "feedback")
        if name == "speed":
            data["accel"] = speed_targets(drives)
        evaluate(name, model, data, steps)
        del data

    if args.recoveries:
        additions = {"extra": []}
        path = args.out / "base" / "base.onnx"
        for name, stall in (("lateral", 0), ("recovery", 4)):
            jobs = [(str(path), s, args.seconds, world, "full", (0.6, 6, 3), stall) for s, world in scenes]
            helped = run_many(model_drive, jobs, args.workers)
            summary[name + "_assisted"] = [d.pop("report") for d in helped]
            additions[name] = [d for d in helped if d["steer"] is not None]
        total = max(sum(len(d["steer"]) for d in rows) for rows in additions.values())
        original = examples(drives, 1, False)
        for name, rows in additions.items():
            L.seed_everything(args.seed, workers=True)
            model = DrivingModel(pretrained=False)
            model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
            evaluate(name, model, matched_data(original, rows, total, args.seed), continuation=True)


if __name__ == "__main__":
    main()
