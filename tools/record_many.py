"""Record many drives at once, each the whole of its route, as fast as the machine goes.

    python -m tools.record_many --seeds 0-199 --out debug/drives
    python -m tools.record_many --seeds 0-49 --world town --workers 12
    python -m tools.record_many --seeds 0-9 --check      # drive them again and compare

Every drive is a folder ``OUT/<seed>`` as ``tools.record_drive`` writes it.  A
seed always gives the same drive, however many are recorded at once and in
whatever order: each has a process to itself, which nothing is left over in
from the drive before.  Run again, it goes on with the drives not yet done.

``--check`` records each seed afresh, beside what is there, and says whether
the car's every movement and the cameras' every pixel came out the same
(``fingerprint`` in ``meta.json``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# One thread each for the maths libraries: the drives themselves are what runs side by side.
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def seeds_of(text: str) -> list[int]:
    """``"0-3,8"`` as ``[0, 1, 2, 3, 8]``."""
    out: list[int] = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return list(dict.fromkeys(out))


def drive(seed: int, folder: Path, options: list[str]) -> dict:
    """Record one drive in a process of its own; what its ``meta.json`` says."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{seed}-", dir=folder.parent))
    try:
        done = subprocess.run(
            [sys.executable, "-m", "tools.record_drive", "--seed", str(seed), "--out", str(work), *options],
            cwd=ROOT, env={**os.environ, **ONE_THREAD}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if done.returncode != 0:
            raise RuntimeError((done.stderr or done.stdout).strip()[-1500:])
        meta = json.loads((work / "meta.json").read_text())
        # Only whole drives ever have their own name.
        if folder.exists():
            shutil.rmtree(folder)
        work.chmod(0o755)
        work.rename(folder)
        return meta
    finally:
        shutil.rmtree(work, ignore_errors=True)


def record_many(seeds: list[int], out: Path, workers: int, options: list[str], check: bool = False) -> dict:
    """Record ``seeds``; returns ``{seed: meta}``, with ``error`` in those that failed.

    With ``check``, each is recorded again and ``same`` says whether it came out as it was.
    """
    out = Path(out).resolve()
    results: dict = {}

    def one(seed: int) -> dict:
        folder = out / str(seed)
        kept = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else None
        if kept is not None and not check:
            return {**kept, "kept": True}
        if not check:
            return drive(seed, folder, options)
        if kept is None:
            kept = drive(seed, folder, options)
        again = out / f".check-{seed}"
        try:
            meta = drive(seed, again, options)
        finally:
            shutil.rmtree(again, ignore_errors=True)
        return {**meta, "same": meta["fingerprint"] == kept["fingerprint"]}

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        waiting = {pool.submit(one, seed): seed for seed in seeds}
        for future in as_completed(waiting):
            seed = waiting[future]
            try:
                meta = results[seed] = future.result()
            except Exception as error:
                results[seed] = {"error": str(error)}
                print(f"{seed}: failed\n{error}", flush=True)
                continue
            note = "already there" if meta.get("kept") else ""
            if "same" in meta:
                note = "the same again" if meta["same"] else "DIFFERENT from before"
            print(f"{seed}: {meta['world']}, {meta['seconds']:.0f} s, {meta['ended']} {note}".rstrip(), flush=True)
    took = time.perf_counter() - began
    fresh = [meta for meta in results.values() if "error" not in meta and not meta.get("kept")]
    driven = sum(meta["seconds"] for meta in fresh)
    if fresh:
        print(f"{len(fresh)} drives, {driven / 60:.1f} min of driving in {took / 60:.1f} min: "
              f"{driven / took:.1f} times real time")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=seeds_of, default=seeds_of("0-9"), help="which, as 0-99 or 3,5,8-12")
    parser.add_argument("--out", type=Path, default=Path("debug/drives"))
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1),
                        help="drives at once (by default, one for every two of the processor's threads)")
    parser.add_argument("--check", action="store_true", help="record again and compare with what is there")
    args, options = parser.parse_known_args()      # the rest is for tools.record_drive
    results = record_many(args.seeds, args.out, args.workers, options, args.check)
    bad = [seed for seed, meta in results.items() if "error" in meta or meta.get("same") is False]
    if bad:
        print("Not right:", ", ".join(str(seed) for seed in bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
