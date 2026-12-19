"""Build a bounded queue of whole dual-camera drives for a timed perception run."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .perception_data import capture
from .sim import run_many


def manifest(root):
    path = root / "roads.jsonl"
    if not path.exists():
        return []
    # The writer appends completed worker groups. Ignore an unfinished final line.
    rows = [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]
    rows = [r for r in rows if "rejected" not in r]
    if len({r["geometry"] for r in rows}) != len(rows):
        raise ValueError("Repeated road geometry")
    return rows


def conditions(seed):
    rng = np.random.default_rng([seed, 193])
    if seed % 2 == 0:
        return {}
    cfg = dict(sun_time_hours=round(float(rng.uniform(7., 18.5)), 2),
               terrain=str(rng.choice(["grass", "dirt", "sand", "snow"])))
    if rng.random() < .35:
        cfg.update(weather="wet", precipitation="rain", precipitation_strength=.45)
    if rng.random() < .5:
        cfg.update(car_index=1)
    return cfg


def render(seed, split, folder):
    cfg = conditions(seed)
    info = dict(seed=seed, split=split, config=cfg)
    try:
        info.update(capture(seed, folder, cfg))
    except ValueError as exc:
        info["rejected"] = str(exc)[:400]
    return info


def collect(root, until, workers=5, limit=440):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = root / "roads.jsonl"
    seen = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
    counts = {k: sum(r["split"] == k and "rejected" not in r for r in seen)
              for k in ("train", "validation", "test")}
    start = {"train": 31000, "validation": 41000, "test": 51000}
    for row in seen:
        key = row["split"]
        start[key] = max(start[key], row["seed"] + 1)
    while time.time() < until and counts["train"] < limit:
        if shutil.disk_usage(root).free < 70 * 2**30 or (root / "stop").exists():
            break
        if len(list(raw.glob("*.npz"))) >= 26:
            time.sleep(4)
            continue
        split = "train"
        if counts["validation"] < 15:
            split = "validation"
        elif counts["test"] < 15 and counts["train"] >= 20:
            split = "test"
        jobs = [(start[split] + i, split, raw) for i in range(workers)]
        rows = run_many(render, jobs, workers)
        with manifest.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
                counts[split] += int("rejected" not in row)
        start[split] += workers
        print(time.strftime("%T"), counts, flush=True)
    (root / "done").touch()


def drive(root, split, names, workers, count=15):
    """Compare exported policies and the expert under the original scene conditions."""
    from .road_scale import compare, evaluate
    from .signal_check import OUT

    roads = [r for r in manifest(root) if r["split"] == split][:count]
    if len(roads) < count:
        raise ValueError(f"Incomplete {split} set")
    for name in ("expert", *names):
        dest = root / f"drive-{split}-{name}.json"
        if name == "expert" and dest.exists():
            rows = json.loads(dest.read_text())
        else:
            path = None if name == "expert" else OUT / f"{name}.onnx"
            jobs = [("expert" if path is None else "joint", r["seed"], "normal", path, r["config"])
                    for r in roads]
            rows = run_many(evaluate, jobs, workers)
        for row, road in zip(rows, roads, strict=True):
            if (row["seed"], row["geometry"]) != (road["seed"], road["geometry"]):
                raise ValueError("Driving test differs from captured road")
        if name == "expert":
            refs = rows
        for row, ref in zip(rows, refs, strict=True):
            row.update(compare(row, ref))
        dest.write_text(json.dumps(rows, indent=2))
        print(name, sum(r["passed"] for r in rows), "/", len(rows),
              "mean offset", round(float(np.mean([r["mean_off"] for r in rows])), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--until", type=float)
    mode.add_argument("--drive", nargs="+", metavar="MODEL")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=440)
    args = parser.parse_args()
    if args.drive:
        drive(args.root, args.split, args.drive, args.workers)
    else:
        collect(args.root, args.until, args.workers, args.limit)
