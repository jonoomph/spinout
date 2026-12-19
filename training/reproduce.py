"""Rebuild the dual-camera lane driver, from expert drives to an evaluated ONNX file."""
import argparse
import json
import os
from pathlib import Path
import shutil
from datetime import datetime

# The fourth replay originally stopped after 46 groups of six roads.
REPLAY = ((.0001, 444),) * 3 + ((.000035, 276),)


def new_run(parent, name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Use a single directory name for the run")
    root = parent / name
    root.mkdir(parents=True, exist_ok=False)
    return root


def bootstrap(device, workers, smoke):
    from . import motion_data, perception, perception_data, pid_fit, road_scale
    from .sim import run_many

    seeds = road_scale.TRAIN[:1] if smoke else road_scale.TRAIN
    road_scale.OUT.mkdir()
    print("1/4  Learning speed from expert drives", flush=True)
    lessons = road_scale.lessons(seeds, 1 if smoke else 6, workers)
    pid_fit.fit(lessons, road_scale.OUT, 2 if smoke else 5000, distance=True, absolute_speed=True)

    print("2/4  Learning lane geometry and recovery", flush=True)
    cache = perception_data.CACHE
    cache.mkdir(parents=True)
    motion_data.CACHE.mkdir()
    run_many(perception_data.capture, [(s,) for s in seeds], workers)
    camera = perception.backbone()[0].eval().to(device)
    for s in seeds:
        perception.encode_road(cache / f"{s}.npz", cache / f"{s}.pt", camera, device)
    del camera
    perception.train(device, epochs=1 if smoke else 16, seeds=seeds)
    groups = run_many(motion_data.capture, [(s,) for s in seeds], workers)
    rows = [row for group in groups for row in group]
    if not any(r["accepted"] for r in rows):
        raise RuntimeError("No usable expert recoveries")
    (motion_data.CACHE / "manifest.json").write_text(json.dumps(rows, indent=2))
    perception.train_history(device, recover=True, seeds=seeds, steps=2 if smoke else 300)


def road_sets(smoke):
    # A failed expert drive on 31050 was rejected in the reference run.
    train = [s for s in range(31000, 31445) if s != 31050]
    for split, seeds in (("validation", range(41000, 41015)), ("train", train), ("test", range(51000, 51015))):
        for seed in seeds[:1] if smoke else seeds:
            yield split, seed


def collect(root, device, workers, smoke):
    from .perception import backbone, encode_road
    from .perception_roads import render, manifest
    from .perception_scale import feature
    from .sim import run_many

    print("3/4  Rendering and encoding fixed train, validation and test roads", flush=True)
    camera = backbone()[0].eval().to(device)
    raw = root / "raw"
    raw.mkdir()
    (root / "features").mkdir()
    jobs = [(seed, split, raw) for split, seed in road_sets(smoke)]
    with (root / "roads.jsonl").open("x") as stream:
        for i in range(0, len(jobs), workers):
            for row in run_many(render, jobs[i:i+workers], workers):
                if "rejected" in row:
                    raise RuntimeError(f"Reference road failed to reproduce: {row}")
                seed = row["seed"]
                encode_road(raw / f"{seed}.npz", feature(root, seed), camera, device)
                stream.write(json.dumps(row) + "\n")
            stream.flush()
    manifest(root)  # Check geometry uniqueness across all three splits.
    (root / "encoded").touch()


def fit(root, device, smoke):
    from .perception import export
    from .perception_scale import load_reader, train, test
    from .temporal import make_memory

    print("4/4  Training and selecting by validation loss", flush=True)
    train(root, device, float("inf"), anchor_count=1 if smoke else 10, validation_count=1 if smoke else 15,
          replay=((.0001, 1),) if smoke else REPLAY)
    selected = json.loads((root / "best.json").read_text())["checkpoint"]
    for label, number in (("original", 0), ("best", selected)):
        export("returns", lane_memory=make_memory("pose", "cpu"), name=label,
               reader_state=load_reader(root, number))
    test(root, device, count=1 if smoke else 15)
    return selected


def clear_cache(root):
    """Only called on this process's exclusively created run directory."""
    for folder in ("raw", "features"):
        if (root / folder).is_dir():
            shutil.rmtree(root / folder)
    for folder in ("perception", "motion"):
        cache = root / "signals" / folder
        for path in cache.glob("*.npz"):
            path.unlink()
        for path in cache.glob("*.pt"):
            if path.stem.isdecimal():
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=datetime.now().strftime("lane-%Y%m%d-%H%M%S"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end check, no quality claim")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker")
    try:
        root = new_run(Path("training/runs"), args.name)
    except (FileExistsError, ValueError) as exc:
        parser.error(f"Choose a fresh --name. {exc}")
    # Set before importing training modules, including in multiprocessing children.
    os.environ["SPINOUT_RUNS"] = str(root.resolve())
    import torch
    from .sim import RUNS
    if RUNS != root.resolve():
        raise RuntimeError("Run this command in a fresh Python process")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training in {root} on {device}", flush=True)
    required = 4 if args.smoke else 140 + args.workers
    if shutil.disk_usage(root).free < required * 2**30:
        parser.error(f"Need {required} GiB free for temporary training data")
    try:
        bootstrap(device, args.workers, args.smoke)
        collect(root, device, args.workers, args.smoke)
        selected = fit(root, device, args.smoke)
    finally:
        clear_cache(root)
    from .evaluate import compare_models
    compare_models(root, selected, args.workers, args.smoke)
    print(f"Model saved in {root}/signals/perception-best.onnx")


if __name__ == "__main__":
    main()
