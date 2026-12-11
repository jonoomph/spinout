# Spinout

### Lightweight car dynamics sim for AI control on challenging terrain.

---

## Overview

**Spinout** is a fast, minimal, OpenGL-accelerated driving simulator built to test and train **AI controllers** (PID, RL, or custom models) in **accurate vehicle dynamics** over **randomly generated terrain and roads**.  

Forget the bloated dependencies and high-fidelity rendering of other simulators—Spinout is all about **speed, physics accuracy, and control evaluation**.

[Watch Video Demo](https://github.com/user-attachments/assets/329bb3c3-9c3f-4c3b-9294-0d1080335e63)

![sunset.png](img/sunset.png)
![grass.png](img/grass.png)
![rain.png](img/rain.png)
![dirt.png](img/dirt.png)

**Early-stage, but already usable for controller experiments and sim development.**

---
## What It Does

- **Drivable 3D sim, built for control work**  
  Fast vehicle dynamics, procedural terrain, and lightweight OpenGL rendering.

- **Generated road networks**  
  Country roads, crossroads, highway interchanges with ramps, and town grids, with stop signs, traffic signals, speed limits, lane closures, buildings, and trees.

- **A car that drives itself**  
  The built-in controller steers along a planned driving line and follows a speed plan: it slows for bends, stops at signs and red lights, and pulls away gently.

- **Planner-aware controller interface**  
  Your own controller receives vehicle state plus path targets and a preview of the road ahead, and returns steer, throttle, and brake.

- **comma-style device output**  
  Two forward cameras, accelerometer, gyroscope, speed, and steering angle, with labels for the future path and lane lines, in openpilot's coordinate frame.

- **openpilot in the driver's seat**  
  comma's [openpilot](https://github.com/commaai/openpilot) can drive the car as it drives a real Toyota Corolla: cameras, sensors, and CAN in; steering torque and acceleration back.

- **Scenario variation out of the box**  
  Different road surfaces, terrain types, weather, wind, and time of day.

## Quick Start

```bash
git clone https://github.com/jonoomph/spinout.git
cd spinout
pip install -r requirements.txt
python -m src.game
```

Press `S` in the demo to toggle self-driving, or `O` to engage openpilot (see [Driving with openpilot](#driving-with-openpilot)).

## For Developers

Run the tests (headless):

```bash
pytest -q
```

Read what a device on the windscreen would record:

```python
from src.sim.device import Device

frame = Device(env).read()
frame.road_image, frame.wide_image      # camera pictures
frame.accelerometer, frame.gyroscope    # motion sensors
frame.path, frame.lane_lines            # labels for training
```

Record a self-driven route to image frames plus an `.npz` of sensors and labels:

```bash
python -m tools.record_drive --world town --seconds 60 --out debug/drive
```

## Driving with openpilot

Spinout can hand the car to comma's [openpilot](https://github.com/commaai/openpilot), which runs in side processes under its own Python environment. Two ways:

- **The whole of openpilot**, in the game: it sees a 2020 Toyota Corolla and a comma device, and drives over simulated CAN, with its own screen.
- **Its driving model alone**, headless, scored against the simulator's ground truth.

### In the game

| Key | |
| --- | --- |
| `O` | Cruise button. The first press starts openpilot and engages it when ready (about 10 s); after that it engages and disengages. |
| Brake | Disengages. |
| Accelerator, steering | Override while held. Give it some accelerator to pull away from a stop. |
| `Q` / `E` | Left / right turn signal. |

What Spinout plays for openpilot:

- **Cameras:** road and wide, 20 Hz.
- **Sensors:** accelerometer and gyroscope at 100 Hz, GPS at 10 Hz.
- **Corolla CAN:** wheel speeds, steering, pedals, gear, cruise state, turn signal, and a radar with no cars on it.
- **Back from openpilot:** steering torque and acceleration over CAN, turned into wheel angle and pedals by simple power-steering and pedal models.

Good to know:

- **No route.** openpilot is never given one. While it drives, Spinout signals and drops the cruise speed to 15 mph ahead of each turn, as a driver following directions would.
- **Turn signal.** Above 20 mph it starts openpilot's own lane change (nudge the wheel to confirm). Below 20 mph it asks the model to turn at the junction; that rule is our one addition to openpilot (`turn_on_signal=False` removes it).
- **Model engine.** openpilot's model process runs the network with onnxruntime, since its PC default is too slow for 20 Hz here. The rest of openpilot is unchanged.
- **Expect rough driving.** Steering torque is capped as on the real Corolla (about 2 m/s² of cornering), so it runs wide in tight bends. Turns are wide, it can end up in the wrong lane, and it mostly rolls through stop signs.
- **Log:** `debug/openpilot/manager.log`.

### Setup

Needs [uv](https://docs.astral.sh/uv/). Tested against openpilot `4f3eb3f` (December 2026). Set `OPENPILOT_DIR` if the checkout is not at `~/apps/openpilot`.

The model alone (about 210 MB):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none https://github.com/commaai/openpilot.git ~/apps/openpilot
cd ~/apps/openpilot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy onnxruntime

# Fetch just the driving model (70 MB) in place of its pointer file.
model=openpilot/selfdrive/modeld/models/driving_supercombo.onnx
oid=$(awk '/^oid/{sub("sha256:","",$2); print $2}' $model)
curl -L -o $model https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256/$oid
```

The whole of openpilot, for the game (about 2 GB, same checkout):

```bash
git submodule update --init --depth 1
.venv/bin/python lfs.py pull
uv sync --frozen --inexact --all-extras
uv pip install --python .venv/bin/python onnxruntime
.venv/bin/scons -u -j8
```

### The model alone

```bash
python -m tools.openpilot_drive --world country --mode full --seconds 90
python -m tools.openpilot_drive --world town --mode full --turn-desires
```

`--mode` is `shadow` (openpilot only watches), `steer` (it steers, built-in pedals) or `full`. Each run writes a log, a summary, and pictures of the model's view with its lane lines and path drawn over the true ones.

## Roadmap

The long-term goal: use Spinout to generate large amounts of simulated driving, train a small neural network to drive on it, and eventually run that model on a [comma 3X](https://comma.ai) in a real car.

| | Stage | What it means |
|---|---|---|
| ✅ | **1. Simulator** | Fast vehicle physics, random terrain, curvy / hilly / banked roads, weather, wind, and several cars. |
| ✅ | **2. Controller interface** | Controllers get vehicle state, path targets, and a preview of the road ahead; they return steer, throttle, and brake. |
| ✅ | **3. Baseline driver** | A PID controller that steers along the lane and follows a speed plan, including stops at signs and signals. |
| ⬜ | **4. Expert driver** | The hard, unsolved part: driving *well*, not just staying in the lane. Braking points, speed through corners, approach lines, engine braking vs. the brake pedal, stopping smoothly at a sign on a downhill, yielding to an aggressive driver. The PID only bootstraps this. |
| 🟡 | **5. Richer worlds** | Intersections, traffic lights, stop signs, other traffic, cyclists, pedestrians, animals, and random static or moving obstacles. *Junctions, signals, and signs work today; nothing else moves on the road yet.* |
| 🟡 | **6. Driving dataset** | Record huge numbers of expert drives across random roads, conditions, and cars: video, sensors, and controls. *A recorder for camera frames, sensors, and labels exists; no dataset yet.* |
| ⬜ | **7. Driving model** | Train a neural network that drives these random courses on its own, inside the simulator. |
| ⬜ | **8. Sim-to-real video** | Close the gap between game-like renders and real camera footage, either with a more realistic renderer or by using AI video models to turn one simulated drive into many photo-real versions of the same road (different lighting, weather, surroundings). |
| ⬜ | **9. Real-world fine-tuning** | Fine-tune on real comma drive logs so the model handles real video and real sensors. |
| ⬜ | **10. Tiny model on a comma 3X** | Shrink the model to run on-device, then controlled test drives and safety testing. |
| ⬜ | **11. Open release** | Publish the model and an openpilot fork for others to experiment with, once it has proven safe in testing. |

✅ done · 🟡 in progress · ⬜ planned

## Why Spinout

Spinout is aimed at the gap between toy 2D controller demos and heavyweight driving stacks: fast to iterate on, grounded in real control problems, and simple enough to modify.
