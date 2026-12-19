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

## Experiment with speed and stopping

Start from the best reader of a completed lane run. The following command compares three variants against the same frozen driver.

```bash
training/.venv/bin/python -m training.speed_run --source training/runs/first \
  --name speed-first --variants joint visual jitter --test jitter
```

For the original local checkpoint 15, use `--source training/runs/hour-01`. Use a fresh name for each experiment. Add `--smoke` to check the pipeline with four short drives and one training epoch per variant. Omit both `--variants` and `--test` to try just the visual version. The optional `--test` also runs one named variant on the original country test roads. Leave it off for smoke tests.

The script verifies the source ONNX, then trains a speed and acceleration plan using whole expert drives on 16 country and 16 town roads. Eight other roads are reserved for validation. Drives the expert fails are excluded. Only the two cameras, speed, steering angle and yaw rate enter the driver. The expert supplies labels for traffic controls and the intended stopping position. These are straight-through routes without other traffic.

- **joint** predicts traffic controls from the same recurrent state as speed.
- **visual** predicts control type and distance from camera features alone. It also adds dropout and trains longer.
- **jitter** uses the visual recipe and perturbs the speed input during training to discourage copying it.

Each export is one ONNX file with its own memory. The lane weights and original files stay fixed. Temporary images are removed during the run and on normal or handled exit. The compact features stay in memory.

Check **summary.json** and the individual drive reports before watching a candidate. They include the original country benchmark, speed and acceleration errors, traffic predictions, and live stops and restarts. The traffic matrix uses expert rows and predicted columns in the order none, stop sign, red, yellow, green. The expert-speed run is a steering diagnostic only. The new mixed-road score requires 80–120% of expert progress, while the original benchmark only has a lower bound. See the [speed experiment](../docs/training-practice.md#speed-and-stopping-from-checkpoint-15) for limitations.

## Intersection perception and repeatable approaches

Start with a full lane run. To reproduce the local experiment, replace `first` with `hour-01` and choose a new output name.

```bash
training/.venv/bin/python -m training.junction_run --source training/runs/first --name junctions
training/.venv/bin/python -m training.watch --lane town --seed 62001 \
  --checkpoint training/runs/junctions/junction-blend.onnx
```

The script trains the lane reader and compares two small object detectors on the same rendered views. It saves a fully tuned reader in `junction.onnx` and a 60% tuned, 40% original reader in `junction-blend.onnx`. Lane geometry uses the original 512×192 inputs. Detection gets the full 512×288 narrow view and the 512×192 wide view. The HUD shows predicted signs, lights and stop-line distance. **These predictions do not trigger braking.**

Use `--smoke` for a one-epoch pipeline check ending at `junction.onnx`. The full recipe uses about 8 GiB of temporary images on the reference machine. The script removes them on normal or handled exit. Read `lanes.json`, `jump-scores.json`, `summary.json` and the drive reports alongside the [experiment notes](../docs/training-practice.md#intersection-perception).

The same picker powers **J** and **Shift+J** in the game. For training, use a generated world and call the following between trials. Speed is in m/s, lead in metres and phase in simulation seconds.

```python
from src.sim.approach import Approach, targets

for target in targets(env.world):
    trial = Approach(target, lead=40, speed=7, phase=12)
    trial.start(env)
    # Drive the approach here. Call trial.start(env) again to reset it.
```

The world stays loaded. Each jump resets the car, controller, signal memory, traffic and counters. The jump check uses 16 other towns and tries four distances, repeating the same view at different light phases. Targets and the starting clock are setup and scoring data only.

## Experiment workflow

Use one named run per idea. Compare against the same baseline before changing another variable. Keep the winning model and a short record of the findings. Remove superseded runs once the results are recorded. Keep code that imports training dependencies in this folder.

Run tests with `training/.venv/bin/python -m pytest -n 0 training/tests`. To refresh pinned packages on the reference Linux machine, use `uv pip compile --python training/.venv/bin/python --no-header --no-annotate training/requirements.txt -o training/requirements.lock`.
