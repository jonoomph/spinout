"""Unassisted driving and matched camera checks for visual lane feedback."""

import argparse
import json

from .recovery import BASE, KINDS, drill
from .score_vision import score
from .sim import run_many
from .spatial import OUT
from .vision_check import check_first_second


def additional_roads(name="spatial"):
    """One placement per new world. Interleave the policies so initial states can be compared."""
    cases = [(s, [KINDS[(s - 601) % len(KINDS)]]) for s in range(601, 619)]
    jobs = [(path, seed, kinds, False) for seed, kinds in cases for path in (BASE, OUT / f"{name}.onnx")]
    rows = run_many(drill, jobs, 5)
    keys = ("seed", "kind", "start", "spot")
    for first, second in zip(rows[::2], rows[1::2]):
        if len(first) != len(second) or any(
            a[k] != b[k] for a, b in zip(first, second) for k in keys
        ):
            raise RuntimeError("Mismatched starting poses")
    report = "additional.json" if name == "spatial" else f"additional-{name}.json"
    (OUT / report).write_text(json.dumps(rows, indent=2))
    for i, label in enumerate(("base", name)):
        group = [row for batch in rows[i::2] for row in batch]
        print(label, len(group), "recoveries", sum(r["recovered"] for r in group),
              "crashes", sum(r["crash"] for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--additional", nargs="?", const="spatial", choices=("spatial", "spatial96"))
    parser.add_argument("--first-second", action="store_true")
    args = parser.parse_args()
    if args.additional:
        additional_roads(args.additional)
    if args.first_second:
        checkpoints = {"base": BASE, "pooled": OUT / "pooled.onnx", "spatial": OUT / "spatial.onnx"}
        if (OUT / "spatial96.onnx").exists():
            checkpoints["spatial96"] = OUT / "spatial96.onnx"
        check_first_second(checkpoints, OUT)
    names = args.names
    if not (names or args.additional or args.first_second):
        names = ["pooled", "spatial"]
    for name in names:
        score(name, OUT)
