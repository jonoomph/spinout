"""Compare longitudinal heads against an existing dual-camera lane checkpoint."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .reproduce import new_run


def baseline(source):
    """Both the original hour run and a fresh train.sh run have a best.json."""
    selected = json.loads((source / "best.json").read_text())["checkpoint"]
    if (source / "ten-roads/distance.pt").exists():
        weights = source
        name = "perception-best"
    else:
        weights = source.parent
        name = f"perception-{source.name}-{selected:03}"
    checkpoint = weights / "signals" / f"{name}.onnx"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return selected, weights, checkpoint


def country_check(source, root, checkpoint, workers, reuse=False, split="validation"):
    """Keep the lane experiment's original pass criteria for a like-for-like comparison."""
    from .evaluate import summarize
    from .perception_roads import manifest
    from .road_scale import compare, evaluate
    from .sim import run_many

    refs = json.loads((source / f"drive-{split}-expert.json").read_text())
    if reuse:
        rows = json.loads((source / f"drive-{split}-{checkpoint.stem}.json").read_text())
    else:
        roads = [r for r in manifest(source) if r["split"] == split]
        jobs = [("joint", r["seed"], "normal", checkpoint, r["config"]) for r in roads]
        rows = run_many(evaluate, jobs, workers)
    for row, ref in zip(rows, refs, strict=True):
        row.update(compare(row, ref))
    (root / f"country-{split}-{checkpoint.stem}.json").write_text(json.dumps(rows, indent=2))
    return summarize(rows)


def run(root, source, number, checkpoint, args, temp):
    import torch
    from . import speed, speed_roads as roads
    from .sim import run_many

    base = speed.restore(source, number)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = dict(source=str(source), checkpoint=number, training=0, validation=0)
    count, validation = (1, 1) if args.smoke else (16, 4)
    jobs = list(roads.cases(count, validation))
    train, val, refs = [], [], []
    seen = set()
    sample = None
    for i in range(0, len(jobs), args.workers):
        group = jobs[i:i + args.workers]
        reports = run_many(roads.capture, [(*j, temp) for j in group], args.workers)
        for j, r in enumerate(reports):
            training = i + j < count * 2
            r["split"] = "train" if training else "validation"
            with (root / "roads.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")
            if not r["accepted"]:
                continue
            if r["geometry"] in seen:
                raise ValueError("Repeated road geometry")
            seen.add(r["geometry"])
            path = temp / f"{r['seed']}.npz"
            if sample is None:
                summary["baseline_max_error"] = speed.verify(base, checkpoint, path)
                sample = path
                base.to(device)
            data = speed.encode(base, path, device)
            if path != sample:
                path.unlink()
            if training:
                train.append(data)
            else:
                val.append(data)
                refs.append(r)
    if not train or not val:
        raise ValueError("Missing accepted training or validation drives")
    summary.update(training=len(train), validation=len(val))
    base.cpu()
    tests = [(r["template"], r["seed"]) for r in refs]

    def evaluate(path, expert_speed=False):
        jobs = [(t, s) for t, s in tests if not expert_speed or t == "town"]
        results = roads.drive(path, jobs, args.workers, expert_speed)
        name = "expert-speed" if expert_speed else path.stem
        scores = roads.score(results, [r for r in refs if not expert_speed or r["template"] == "town"])
        (root / f"drive-{name}.json").write_text(json.dumps(results, indent=2))
        return scores

    summary["baseline"] = evaluate(checkpoint)
    if not args.smoke:
        summary["original_roads"] = country_check(source, root, checkpoint, args.workers, reuse=True)
    if not args.smoke and any(t == "town" for t, _ in tests):
        summary["expert_speed"] = evaluate(checkpoint, True)["town"]
    for variant in args.variants:
        folder = root / variant
        folder.mkdir()
        epochs = 1 if args.smoke else (60 if variant == "joint" else 160)
        head, report = speed.fit(train, val, folder, epochs, variant)
        model = speed.Driver(base, head).eval()
        path = folder / f"{variant}.onnx"
        speed.export(model, path)
        report["export_max_error"] = speed.verify(model, path, sample)
        report["drives"] = evaluate(path)
        if not args.smoke:
            report["original_roads"] = country_check(source, root, path, args.workers)
        summary[variant] = report
        (root / "summary.json").write_text(json.dumps(summary, indent=2))
        print(variant, report["drives"], flush=True)
    if args.test:
        path = root / args.test / f"{args.test}.onnx"
        summary["country_test"] = {
            "baseline": country_check(source, root, checkpoint, args.workers, reuse=True, split="test"),
            args.test: country_check(source, root, path, args.workers, split="test"),
        }
        (root / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Lane run containing best.json")
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("joint", "visual", "jitter"), default=["visual"])
    parser.add_argument("--test", help="Also drive the original country test roads with one named variant")
    args = parser.parse_args()
    if args.test and (args.test not in args.variants or args.smoke):
        parser.error("--test requires a selected variant and a full run")
    if args.workers < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Choose positive workers and unique variants")
    number, weights, checkpoint = baseline(args.source)
    # The frozen backbone reads this on import. No output goes into the source run.
    os.environ["SPINOUT_RUNS"] = str(weights)
    root = new_run(Path("training/runs"), args.name)
    with TemporaryDirectory(dir=root) as temp:
        run(root, args.source, number, checkpoint, args, Path(temp))


if __name__ == "__main__":
    main()
