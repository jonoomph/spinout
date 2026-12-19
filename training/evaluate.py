"""Compare both exports on identical roads, then probe recovery and speed separately."""
import json
from statistics import mean

from .perception_roads import drive, manifest
from .road_scale import compare, evaluate
from .signal_check import OFFSETS, OUT, SEEDS, moving, trial
from .sim import run_many


def summarize(rows):
    """Include both underspeed and overspeed, even if the old pass criterion allows the latter."""
    return dict(roads=len(rows), passed=sum(r["passed"] for r in rows),
                crashes=sum(r["ended"] == "crash" for r in rows),
                mean_drift_m=mean(r["mean_off"] for r in rows),
                progress_below_80pct=sum(r["progress"] < .8 for r in rows),
                progress_above_120pct=sum(r["progress"] > 1.2 for r in rows))


def recovery(root, roads, name, workers):
    jobs = [(name, r["seed"], x, 6, r["config"]) for r in roads for x in (-1., 1., "left", "right")]
    groups = {
        "placements": (trial, jobs),
        "familiar": (trial, [(name, s, x) for s in SEEDS for x in OFFSETS]),
        "moving": (moving, [(name, s, sign) for s in SEEDS for sign in (-1, 1)]),
    }
    scores = {}
    for group, (fn, cases) in groups.items():
        rows = run_many(fn, cases, workers)
        (root / f"{group}-{name}.json").write_text(json.dumps(rows, indent=2))
        scores[group] = dict(passed=sum(r["ok"] for r in rows), total=len(rows),
                             crashes=sum(r["ended"] == "crash" for r in rows))
        print(name, group, scores[group], flush=True)
    return scores


def diagnose(root, roads, workers):
    # The two original validation failures. Never use expert assistance in the pass totals.
    refs = {r["seed"]: r for r in json.loads((root / "drive-validation-expert.json").read_text())}
    modes = ("learned-steering", "learned-speed", "expert-pose")
    jobs = [(mode, r["seed"], "normal", OUT / "perception-best.onnx", r["config"])
            for r in roads if r["seed"] in (41006, 41007) for mode in modes]
    rows = run_many(evaluate, jobs, workers)
    for row, job in zip(rows, jobs, strict=True):
        row.update(compare(row, refs[row["seed"]]), mode=job[0])
    (root / "assisted.json").write_text(json.dumps(rows, indent=2))


def compare_models(root, selected, workers, smoke):
    models = {"perception-original": 0, "perception-best": selected}
    result = dict(smoke=smoke, selected=selected, models={})
    for name, number in models.items():
        scores = json.loads((root / f"test-{number:03}.json").read_text())
        result["models"][name] = dict(perception=scores["mean"])
    for split in ("validation", "test"):
        count = 1 if smoke else 15
        drive(root, split, models, workers, count=count)
        for name in models:
            rows = json.loads((root / f"drive-{split}-{name}.json").read_text())
            result["models"][name][split] = summarize(rows)
    if not smoke:
        roads = [r for r in manifest(root) if r["split"] == "validation"]
        for name in models:
            result["models"][name]["recovery"] = recovery(root, roads, name, workers)
        diagnose(root, roads, workers)
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"Checkpoint {selected} selected. Results in {root}/summary.json", flush=True)
