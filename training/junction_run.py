"""Run the intersection experiment from a completed lane run."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .reproduce import new_run
from .speed_run import baseline, country_check


def collect(root, raw, workers, smoke):
    from .junction_data import capture, jump_samples
    from .sim import run_many

    sets = [("train", 71000, 28), ("train", 71500, 4), ("validation", 72000, 5), ("test", 73000, 6)]
    jobs = [(split, start+i, "country" if start == 71500 else "town")
            for split, start, count in sets for i in range(1 if smoke else count)]
    with (root / "roads.jsonl").open("x") as f:
        for i in range(0, len(jobs), workers):
            group = jobs[i:i+workers]
            results = run_many(capture, [(seed, kind, raw) for _, seed, kind in group], workers)
            for (split, _, _), row in zip(group, results, strict=True):
                f.write(json.dumps(dict(split=split, **row)) + "\n")
            f.flush()
    jumps = run_many(jump_samples, [(74000+i, raw) for i in range(1 if smoke else 16)], workers)
    (root / "jumps.json").write_text(json.dumps(jumps, indent=2))
    return jumps


def run(root, raw, args, number, checkpoint):
    import torch
    from . import junction, speed
    from .speed_roads import drive

    jumps = collect(root, raw, args.workers, args.smoke)
    splits = junction.split_roads(root)
    all_rows = jumps + [r for group in splits.values() for r in group]
    if len({r["geometry"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate geometry between drives and jumps")
    sample = raw / f"{splits['train'][0]['seed']}.npz"
    base = speed.restore(args.source, number)
    summary = dict(source=str(args.source), checkpoint=number,
                   baseline_max_error=speed.verify(base, checkpoint, sample))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 1 if args.smoke else 12
    original = base.reader.state_dict()
    tuned = junction.train_lanes(base.to(device), raw, splits, root, epochs)
    base.cpu()
    for cropped in (False, True):
        junction.train_controls(raw, splits, root, device, cropped, epochs)
    summary["jumps"] = junction.evaluate_jumps(root, raw, jumps, device)
    base.reader = tuned.cpu()
    summary["export_max_error"] = junction.export_driver(base, root, sample)
    if not args.smoke:
        base.width = base.state_width + base.lane_memory.width
        speed.export(base, root / "lanes.onnx")
        weights = {k: torch.lerp(original[k].cpu(), v, .6) if v.is_floating_point() else v
                   for k, v in base.reader.state_dict().items()}
        base.reader.load_state_dict(weights)
        summary["blend_max_error"] = junction.export_driver(base, root, sample, "junction-blend")
        towns = [("town", seed) for seed in range(62500, 62504)]
        for path in (checkpoint, root / "lanes.onnx", root / "junction-blend.onnx"):
            summary[path.stem] = country_check(args.source, root, path, args.workers, reuse=path == checkpoint)
            for assisted in (True, False):
                mode = "expert-speed" if assisted else "original-speed"
                rows = drive(path, towns, args.workers, assisted)
                (root / f"{path.stem}-{mode}.json").write_text(json.dumps(rows, indent=2))
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker")
    number, weights, checkpoint = baseline(args.source)
    os.environ["SPINOUT_RUNS"] = str(weights)
    root = new_run(Path("training/runs"), args.name)
    with TemporaryDirectory(dir=root) as folder:
        run(root, Path(folder), args, number, checkpoint)


if __name__ == "__main__":
    main()
