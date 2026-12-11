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

- **Scenario variation out of the box**  
  Different road surfaces, terrain types, weather, wind, and time of day.

## Quick Start

```bash
git clone https://github.com/jonoomph/spinout.git
cd spinout
pip install -r requirements.txt
python -m src.game
```

Press `S` in the demo to toggle self-driving, or `O` to let [openpilot](https://github.com/commaai/openpilot)'s model drive (needs a checkout at `~/apps/openpilot`; see `src/openpilot_bridge`).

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
