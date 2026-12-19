"""Paired tests of lane supervision and camera fine tuning."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import pid_plan
from .one_road import perturbation
from .pid_trial import demonstration
from .practice import valid_reference
from .road_scale import RESERVED, TRAIN, OUT as BASE, compare, evaluate
from .sim import run_many

OUT = Path("training/runs/lane-trial")
FRESH = tuple(range(911, 921))
VARIANTS = ("control", "lanes", "camera", "both")
STATIONS = np.arange(4., 33., 4.)


def lane_targets(device):
    """Signed right distances to the lane center and both boundaries in camera coordinates."""
    from src.sim.device import sample_ahead, to_device_frame

    planner = device.env._planner
    route = device.env.world.route
    s = planner._last_projection[0]
    mask = (route.s >= s - 5.) & (route.s <= s + 65.)
    x, z = route.points[mask].T
    points = np.column_stack((x, route.height[mask], z))
    position, forward, right, up = device.pose()
    center = sample_ahead(to_device_frame(points, position, forward, right, up), STATIONS)[:, 0]
    edges = [sample_ahead(to_device_frame(route.lines[mask, k], position, forward, right, up),
                          STATIONS)[:, 0] for k in (1, 2)]
    # A distant turn may be several metres off axis.
    return (np.stack([center, *edges]) / (2 + STATIONS * .12)).astype("f").ravel()


def prepare():
    import torch
    from torch import nn
    from .pid_fit import Camera, encode

    OUT.mkdir(parents=True, exist_ok=True)
    camera = Camera().eval().requires_grad_(False)
    camera.net[-1][-1][-1] = nn.Identity()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera.to(device)
    original = torch.load(BASE / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    index = 0
    for seed in TRAIN:
        dest = OUT / f"road-{seed}.pt"
        if not dest.exists():
            jobs = [(seed, "country", None, True, n, True)
                    for n in [None, *(perturbation(i) for i in range(6))]]
            runs = run_many(demonstration, jobs, 7)
            expected = json.loads((BASE / f"lessons-{seed}.json").read_text())
            if [r["accepted"] for r, _ in runs] != [r["accepted"] for r in expected]:
                raise RuntimeError(f"Different accepted drives on {seed}")
            data = encode((d for _, d in runs if d is not None), camera, device)
            del runs
            torch.save(data, dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
        else:
            data = torch.load(dest, map_location="cpu", weights_only=True, mmap=True)
        for _, state, target in data:
            torch.testing.assert_close(state, original[index][1])
            torch.testing.assert_close(target[:, :pid_plan.SIZE], original[index][2], equal_nan=True)
            index += 1
        print("Matched", seed, index, flush=True)
        del data
    assert index == len(original)


def score(name, assisted=False, fresh_refs=None):
    mode = "learned-steering" if assisted else "joint"
    if fresh_refs is None:
        refs = json.loads((BASE / "reserved-expert.json").read_text())
        prefix = ""
    else:
        refs = fresh_refs
        prefix = "fresh-"
    checkpoint = BASE / "distance.onnx" if name == "baseline" else OUT / f"{name}.onnx"
    jobs = [(mode, ref["seed"], "normal", checkpoint) for ref in refs]
    rows = run_many(evaluate, jobs, 5)
    for row, ref in zip(rows, refs, strict=True):
        row.update(compare(row, ref))
    (OUT / f"{prefix}{name}-{mode}.json").write_text(json.dumps(rows, indent=2))
    print(name, mode, "passes", sum(r["passed"] for r in rows),
          "crashes", sum(r["ended"] == "crash" for r in rows),
          "median seconds before deviation or end",
          np.median([r["deviation"] or r["duration"] for r in rows]), flush=True)


def probe(fresh=False):
    import torch
    from .pid_fit import Camera, encode
    from .lane_fit import Trial, tail_maps
    from .road_probe import observations, forecast

    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera = Camera().eval().requires_grad_(False)
    tail = camera.net[-1][-1][-1]
    camera.net[-1][-1][-1] = torch.nn.Identity()
    seeds = FRESH if fresh else RESERVED
    rows = run_many(observations, [(s,) for s in seeds], 4)
    episodes = encode(rows, camera.to(device), device)
    results, per_road = {}, {}
    for name in ("baseline", *VARIANTS):
        trial = Trial(tail, name)
        if name != "baseline":
            trial.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True))
        trial.to(device).eval().requires_grad_(False)
        errors = []
        for maps, state, target in episodes:
            features = tail_maps(trial.tail, maps.to(device))
            out, _ = trial.planner(features, state[None].to(device))
            errors.append(forecast(out[0].cpu().numpy()) - target.numpy())
        results[name] = np.nanmean(abs(np.concatenate(errors)), axis=0).round(4).tolist()
        per_road[name] = {s: np.nanmean(abs(e), axis=0).round(4).tolist()
                          for s, e in zip(seeds, errors, strict=True)}
        print(name, results[name], flush=True)
    prefix = "fresh" if fresh else "probe"
    (OUT / f"{prefix}.json").write_text(json.dumps(results, indent=2))
    (OUT / f"{prefix}-roads.json").write_text(json.dumps(per_road, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="check predictions on ten further roads")
    parser.add_argument("--confirm", action="store_true", help="drive the fresh roads with baseline, control and both")
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    if args.train:
        from .lane_fit import train
        for name in (args.variant,) if args.variant else VARIANTS:
            train(name)
    if args.score:
        for assisted in (False, True):
            for name in (args.variant,) if args.variant else VARIANTS:
                score(name, assisted)
    if args.probe:
        probe()
    if args.fresh:
        probe(fresh=True)

    if args.confirm:
        refs = run_many(evaluate, [("expert", seed, "normal") for seed in FRESH], 4)
        (OUT / "fresh-expert.json").write_text(json.dumps(refs, indent=2))
        valid = [row for row in refs if valid_reference(row)]
        print("Valid references", len(valid), flush=True)
        for name in ("baseline", "control", "both"):
            score(name, fresh_refs=valid)
