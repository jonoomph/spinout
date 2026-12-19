# Spinout

### A fast, hackable driving sandbox for training and testing self-driving.

https://github.com/user-attachments/assets/d72d63fa-b51e-49f2-900e-656cca77a985

Spinout is a driving simulator in Python that installs in a minute and runs on a laptop. Every drive is a new world: winding country roads, hills, towns full of traffic and people, rain, fog and night. A built-in expert driver knows how to get through all of it, and every camera, radar and lidar reading comes with labels.

That makes it a place to:

- **Train perception and planning models.** Record as many expert drives as you like: camera video, radar, lidar, and the path the car really took.
- **Train and tune controllers.** Plug in your own steering and speed controller and race it against the built-in one on endless new roads.
- **Test self-driving systems.** Hand the car to [openpilot](https://github.com/commaai/openpilot) or your own stack, and see whether it drives as well as the expert.
- **Experiment.** It is a sandbox: the world, weather, traffic and time of day are all yours to script from Python.

| | |
|---|---|
| ![Rolling countryside](img/hills.png) | ![A busy town](img/city.png) |
| ![Rain and fog in town](img/rain.png) | ![Lidar and radar while turning after a stop sign](img/lidar.png) |
| ![Sunset](img/sunset.png) | ![Night under the street lights](img/night.png) |

## Quick start

```bash
git clone https://github.com/jonoomph/spinout.git
cd spinout
pip install -r requirements.txt
python -m src.game
```

Drive with the arrow keys, or press `S` and let the expert drive. Press `H` in the game for every key.

| Key | |
| --- | --- |
| `S` | Self-driving on or off |
| `O` | Hand the car to openpilot (see [below](#works-with-openpilot)) |
| `L` | Show what the radar and lidar see |
| `R` | A new drive |
| `M` | Mark something odd, with an optional note |
| `J` / `Shift+J` | Jump to an approach / repeat the last approach |
| `G` | Record the screen to an mp4 (60 fps, in `~/Videos/Spinout`); `G` again stops |
| `Esc` | Pause, with your score and the drive's seed |

Press **J** while driving, paused or on the crash screen. Use **Left / Right** to choose a stop sign, traffic light or intersection along the current route. **Up / Down** sets the distance before it (40 m by default), **W / S** changes starting speed and **A / D** changes the start clock. The menu shows the light at the selected start time. Press **Enter** to jump or **Esc** to cancel.

**Shift+J** repeats that setup on the same generated road. It starts a fresh drive, clearing the driver's memory, traffic history and score. Scripted scenarios and routes without junctions have no targets.

Every drive comes from a seed. Click it on the pause screen to copy it, and `python -m src.game --seed 482913` drives the same world, traffic and weather again.

Every drive is also recorded, exactly, in `debug/sessions/`. When you quit, the game prints the session's folder and its marks. `python -m tools.replay --mark 2` replays a mark from a few seconds before it, and reports what the driving did and why. Add `--watch` to watch it in a window. Run `python -m tools.replay` with no arguments for the latest session's marks.

## Features

**Endless worlds.** Country roads, hills, crossroads, highway interchanges and town grids, with stop signs, traffic lights, speed limits, overhead freeway signs, lane closures, concrete walls, buildings, trees, ponds and power lines. Roads show their age: patches, sealed cracks, old lane lines, and sign posts that lean. Each road is painted its own way (double, single or dashed yellow, passing zones, centre or edge lines only, or none), with paint from new to nearly worn away, and shoulders of gravel, dirt or pavement whose edges crumble into the grass. Weather, wind and time of day change from drive to drive.

**Real car physics.** Six real cars, from a Corolla to a Mustang GT and an F-150, built from their published specs and checked against their real 0–60 and braking times. Speed into a bend, braking downhill, and a heavy pickup versus a sedan all feel different.

**Traffic and people.** From empty roads to busy towns: cars, trucks, motorcycles, cyclists, and people walking, crossing and riding. Most behave. Some speed, tailgate, run lights, or step out without looking. Hit anything and the drive is over.

**Animals and birds.** Dogs, cats, cows, sheep, moose, buffalo, squirrels, turtles, frogs, alligators and lizards wander about with no sense of traffic, and may bolt any way when a car comes, even towards it. Crows, doves, robins, songbirds, ducks, hawks and vultures peck about in the road, sit on wires, poles, signs and roofs, and are slow to fly off; some will not fly at all. Hitting one costs you, though the drive goes on.

**An expert driver.** The built-in driver plans a path and a speed and follows them with a tuned controller. It stops at signs and lights, gives way, steers round obstacles, and changes lanes to turn, exit, or pass a slow car. It only reacts to what a camera could see, so a model can fairly learn from it.

**Cameras, radar and lidar.** Two forward cameras, motion sensors, a car-style radar, a spinning lidar and a blind-spot monitor, all fast enough for real time. Recordings come labelled: lane lines, road edges, the route ahead, and where the car really went next.

**Bring your own controller.** Your code gets the car's state and the planner's target, and returns steering, throttle and brake.

**Works with openpilot.** comma's openpilot drives the car just as it would a real Toyota Corolla, on its own screen.

**Cameras that film the car.** Press `C` to go round them: behind the car, the windscreen, from the roadside as it drives by, a drone, beside a front wheel, and straight above. `F` flies free.

**Scenario levels.** Quick scripted tests of the driving: cones, people crossing, a crowd, and passing a slow car in heavy traffic.

## Use it from Python

Drive with your own controller:

```python
from src.controllers.controller import BaseController
from src.sim.control_api import DriverCommand
from src.sim.environment import Environment

class MyDriver(BaseController):
    def step(self, telemetry, manual):
        target = telemetry.target            # where the planner wants the car
        steer = -0.3 * target.lateral_error - 1.0 * target.heading_error
        throttle = 0.4 if telemetry.state.speed < target.speed else 0.0
        return DriverCommand(steer=steer, throttle=throttle)

env = Environment({"world": "country", "seed": 7, "traffic": 0.5})
env.reset()
driver = MyDriver()
env.attach_controller(driver)
driver.enable()
for _ in range(3000):
    obs, reward, terminated, truncated, info = env.step()
```

Read the sensors, as a device on the windscreen would:

```python
from src.sim.device import Device

frame = Device(env, radar=True, lidar=True).read()
frame.road_image, frame.wide_image      # camera pictures
frame.lane_lines, frame.road_edges      # labels
frame.radar.tracks, frame.lidar.ranges
```

Record expert drives to train on:

```bash
python -m tools.record_drive --world town --seconds 60 --out debug/drive --radar --lidar
python -m tools.record_many --seeds 0-199 --out debug/drives          # many whole routes at once
python -m tools.record_many --seeds 0-9 --out debug/drives --check    # the same again, to the pixel?
```

Score the driving on the scenario levels:

```bash
python -m tools.scenarios                  # every level
python -m tools.scenarios crowd --watch    # watch one
```

## Works with openpilot

Spinout can hand the car to comma's [openpilot](https://github.com/commaai/openpilot). openpilot sees a 2020 Toyota Corolla with a comma device: cameras, sensors and CAN go in, and steering and acceleration come back. Press `O` in the game to engage it. You can also run openpilot's driving model by itself, headless, and score it against the simulator's ground truth:

```bash
python -m tools.openpilot_drive --world country --mode full --seconds 90
```

openpilot runs in its own Python environment and needs [uv](https://docs.astral.sh/uv/). Tested against openpilot 1.0 (`6c03e6e`); set `OPENPILOT_DIR` if your checkout is not at `~/apps/openpilot`.

<details>
<summary>Setup</summary>

The driving model alone (about 210 MB):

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
PATH="$PWD/.venv/bin:$PATH" scons -u -j8
```

</details>

## Roadmap

The long-term goal: generate lots of simulated driving, train a small neural network to drive on it, and run that model on a [comma 3X](https://comma.ai) in a real car.

| | Stage |
|---|---|
| ✅ | **Simulator:** car physics, generated roads and terrain, weather |
| ✅ | **Controllers:** a clean interface and a tuned baseline driver |
| ✅ | **Richer worlds:** junctions, signs, lights, traffic, cyclists, pedestrians |
| 🟡 | **Expert driver:** stops, gives way, goes round and passes; next, driving *well* |
| 🟡 | **Driving dataset:** the recorder works; no large dataset yet |
| ⬜ | **Driving model** trained in the simulator |
| ⬜ | **Sim-to-real:** closing the gap between rendered and real camera video |
| ⬜ | **Real-world fine-tuning** on real drive logs |
| ⬜ | **A tiny model on a comma 3X**, then careful real-world testing |
| ⬜ | **Open release** of the model and an openpilot fork |

✅ done · 🟡 in progress · ⬜ planned

## Contributing

Run the tests (headless and fast):

```bash
pip install -r requirements-dev.txt   # pytest, and matplotlib for the debug plots
pytest -q                      # everything but the long drives
SLOW=1 pytest -q               # with the long drives too
VISUALIZE=1 pytest -k s_curve  # watch one test in a window
```

Spinout is early, but already useful. Issues and pull requests are welcome.
