"""Evaluate exported policies with matching starts, without teacher interventions."""

import json
import sys

import numpy as np

from .practice import evaluate, metrics, reports, valid_reference
from .recovery import BASE, KINDS, drill
from .sim import run_many
from .vision_trial import OUT


def score(name, folder=OUT):
    checkpoint = folder / f"{name}.onnx"
    placements = json.loads((OUT / "placements.json").read_text())
    reference = [row for group in placements[12:] for row in group]
    jobs = [(checkpoint, seed, [kind], False) for seed in (201, 202, 203) for kind in KINDS]
    trials = [r for group in run_many(drill, jobs, 6) for r in group]
    keys = ("seed", "kind", "spot", "start")
    if len(trials) != len(reference) or any(a[k] != b[k] for a,b in zip(trials, reference) for k in keys):
        raise RuntimeError("Unmatched placements")
    result = dict(trials=trials)
    for key, group in [("all", trials), ("recoverable", [r for r, ref in zip(trials, reference) if ref["recovered"]])]:
        offsets = [r["offset_2s"] for r in group if r["offset_2s"] is not None]
        result[key] = dict(count=len(group), recovered=sum(r["recovered"] for r in group),
                           crashes=sum(r["crash"] for r in group), measured=len(offsets),
                           median_offset_2s=float(np.median(offsets)) if offsets else None)
        print(name, key, result[key], flush=True)
    baseline = json.loads(BASE.with_suffix(".scores.json").read_text())
    rows = reports(evaluate(checkpoint, baseline["scenes"], 40, 5))
    result["drives"] = rows
    for key, indices in (("practice", range(5)), ("validation", range(5, 10))):
        valid = [i for i in indices if valid_reference(baseline["expert"][i])]
        result[key] = metrics([rows[i] for i in valid], [baseline["expert"][i] for i in valid])
        print(name, key, result[key], flush=True)
    (folder / f"{name}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["control", "geometry", "tuned"]:
        score(name)
