"""Evaluate direct control, path steering, and path plus speed tracking from identical resets."""

import argparse
import json
from pathlib import Path

from .practice import SCENES, drive, extra_scenes, metrics, reports, valid_reference
from .sim import expert_report, run_many


def compare(path, scenes, refs, workers):
    scores = {}
    for mode in ("direct", "path", "both"):
        jobs = [(path, s, 40, False, None, mode) for s in scenes]
        rows = reports(run_many(drive, jobs, workers))
        result = {"drives": rows}
        for group, indices in (("practice", range(len(SCENES))), ("validation", range(len(SCENES), len(rows)))):
            valid = [i for i in indices if valid_reference(refs[i])]
            result[group] = metrics([rows[i] for i in valid], [refs[i] for i in valid])
            print(path, mode, group, result[group], flush=True)
        scores[mode] = result
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    scenes = SCENES + extra_scenes(5, 41)
    jobs = [(s[0], 40, s[1], *s[2:]) for s in scenes]
    refs = run_many(expert_report, jobs, args.workers)
    scores = compare(args.checkpoint, scenes, refs, args.workers)
    args.checkpoint.with_suffix(".scores.json").write_text(
        json.dumps(dict(scenes=scenes, expert=refs, modes=scores), indent=2))


if __name__ == "__main__":
    main()
