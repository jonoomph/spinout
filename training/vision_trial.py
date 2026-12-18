"""Compare road-state supervision and camera fine-tuning on identical whole drives."""

import json
from pathlib import Path

import numpy as np

from .practice import SCENES, drive, valid_reference
from .recovery import BASE, KINDS, drill
from .sim import run_many

OUT = Path("training/runs/vision-trial")


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(BASE, seed, list(np.random.default_rng(seed).permutation(KINDS)), True, True)
            for seed in range(101, 113)]
    validation = [(BASE, seed, [kind], True, True) for seed in (201, 202, 203) for kind in KINDS]
    groups = run_many(drill, jobs + validation, 5)
    def accepted(batches):
        return [r.pop("episode") for batch in batches for r in batch if r["recovered"]]
    recovery = accepted(groups[:len(jobs)])
    test = accepted(groups[len(jobs):])
    (OUT / "placements.json").write_text(json.dumps(groups, indent=2))
    print("Recoveries and reserved placements", len(recovery), len(test), flush=True)
    anchors = run_many(drive, [(BASE, scene, 40, True, None, "direct", True) for scene in SCENES], 5)
    return [e for e in anchors if valid_reference(e["report"])], recovery, test


if __name__ == "__main__":
    data = collect()
    from .vision_fit import train
    train(*data)
