"""Replay the same initial poses for the expert and two unassisted policies."""

import json
import sys

from .recovery import BASE, OUT, KINDS, drill
from .practice import evaluate, metrics, reports, valid_reference
from .sim import run_many


def score(mode):
    path = OUT / "step-400.onnx" if mode == "trained" else BASE
    jobs = [(path, seed, [kind], mode == "expert") for seed in (201, 202, 203) for kind in KINDS]
    rows = [r for batch in run_many(drill, jobs, 6) for r in batch]
    for r in rows:
        r.pop("episode", None)
    (OUT / f"{mode}.json").write_text(json.dumps(rows, indent=2))
    print(mode, sum(r["recovered"] for r in rows), len(rows), flush=True)


def compare():
    def load(mode):
        return json.loads((OUT / f"{mode}.json").read_text())

    def poses(batch):
        return [(r["seed"], r["kind"], r["start"], r["spot"]) for r in batch]

    expert, baseline, trained = map(load, ("expert", "baseline", "trained"))
    for rows in (baseline, trained):
        if poses(rows) != poses(expert):
            raise RuntimeError("Mismatched recovery poses")
    for kind in (*KINDS, "all"):
        indices = [i for i, r in enumerate(expert) if r["recovered"] and kind in ("all", r["kind"])]
        print(kind, "expert", len(indices), "baseline", sum(baseline[i]["recovered"] for i in indices),
              "trained", sum(trained[i]["recovered"] for i in indices))

    # Also rerun the original ten uninterrupted drives against the stored baseline.
    ref = json.loads(BASE.with_suffix(".scores.json").read_text())
    fresh = reports(evaluate(OUT / "step-400.onnx", ref["scenes"], 40, 5))
    result = {"drives": fresh}
    for key, group in (("practice", range(5)), ("validation", range(5, 10))):
        valid = [i for i in group if valid_reference(ref["expert"][i])]
        result[key] = metrics([fresh[i] for i in valid], [ref["expert"][i] for i in valid])
        print(key, result[key])
    (OUT / "fresh.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    modes = sys.argv[1:] or ["expert", "baseline", "trained"]
    for mode in modes:
        if mode not in ("expert", "baseline", "trained"):
            raise ValueError(mode)
        score(mode)
    if "trained" in modes:
        compare()
