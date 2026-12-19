# Train the SpinOut lane driver

From the repository root on Linux, install [uv](https://docs.astral.sh/uv/) and run

```bash
./training/train.sh --name first
```

This creates a Python 3.12 environment, installs the pinned training packages, downloads the pretrained RegNet image weights on first use, and generates the driving data in SpinOut. No prior SpinOut checkpoints or recordings are needed.

Allow **a few hours** on a machine comparable to the reference RTX 5070 with 12 GB VRAM and 64 GB RAM. The simulator needs hardware OpenGL. The full run uses five workers and checks for **145 GiB free** after installation. About 131 GiB is temporary camera data. The script removes it on completion or a handled failure. Use `--workers 2` to limit simulator concurrency.

For a quick installation and pipeline check, run `./training/train.sh --smoke --name check`. This tiny run tests the entire training and export path but cannot teach reliable driving.

## Watch the result

```bash
training/.venv/bin/python -m training.watch --lane country --seed 801 \
  --checkpoint training/runs/first/signals/perception-best.onnx
```

Press **P** to compare the blue model path with the dashed green reference, show the model alone, or add predicted lane edges.

## Compare runs

Each run gets a fresh folder under `training/runs/`. Existing names are refused. Omit `--name` to use a timestamp. The entire folder is ignored by Git.

- **summary.json** compares the starting and selected models on the same roads, including drift, crashes, and unusually slow or fast progress.
- **metrics.jsonl** tracks training and validation loss, path error and jitter. **best.json** identifies the lowest validation loss. The script freezes that choice before opening the test scores.
- **signals/perception-best.onnx** is the standalone driver. The speed weights are in **ten-roads/distance.pt**, the initial lane reader and recovery GRU in **signals/perception/**, and subsequent readers in **reader-NNN.pt**.
- Full runs also check 60 off-center starts, 24 familiar placements, eight steering pushes, and separate assisted speed and steering diagnostics.

## What the script reproduces

The [recipe](reproduce.py) trains speed on ten roads, then learns lane geometry from both cameras and heading and offset corrections from expert recoveries. It freezes speed and the recovery GRU while improving the lane reader on 444 additional roads. The 15 validation and 15 test roads are separate.

The schedule matches the original 25,728 reader updates, including the final partial replay. GPU arithmetic and rendering can vary. The reference model passed 12 of 15 test drives. All three misses were slow, and some passes were too fast. These are empty country roads without intersections or traffic. See [reference results](../docs/training-practice.md#one-hour-dual-camera-run-on-procedural-country-roads).

## Experiment workflow

Use one named run per idea. Compare against the same baseline before changing another variable. Keep the winning model and a short record of the findings. Remove superseded runs once the results are recorded. Keep code that imports training dependencies in this folder.

Run tests with `training/.venv/bin/python -m pytest -n 0 training/tests`. To refresh pinned packages on the reference Linux machine, use `uv pip compile --python training/.venv/bin/python --no-header --no-annotate training/requirements.txt -o training/requirements.lock`.
