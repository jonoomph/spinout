# Spinout

### Lightweight car dynamics sim for AI control on challenging terrain.

---

## Overview

**Spinout** is a fast, minimal, OpenGL-accelerated driving simulator built to test and train **AI controllers** (PID, RL, or custom models) in **accurate vehicle dynamics** over **randomly generated terrain and roads**.  

Forget the bloated dependencies and high-fidelity rendering of other simulators—Spinout is all about **speed, physics accuracy, and control evaluation**.

![SpinOut: 34 seconds of generated roads, town traffic, rain and night, lidar, the planner passing a slow car, and openpilot driving](img/video.png)

| | |
|---|---|
| ![Rolling countryside](img/hills.png) | ![A busy town](img/city.png) |
| ![Rain and fog in town](img/rain.png) | ![Lidar and radar while turning after a stop sign](img/lidar.png) |
| ![Sunset](img/sunset.png) | ![Night under the street lights](img/night.png) |

**Early-stage, but already usable for controller experiments and sim development.**

---
## What It Does

- **Drivable 3D sim, built for control work**  
  Fast vehicle dynamics, procedural terrain, and lightweight OpenGL rendering.

- **Generated road networks**  
  Country roads, crossroads, highway interchanges with ramps, and town grids, with stop signs, traffic signals, speed limits, lane closures, buildings, and trees.

- **A car that drives itself**  
  The built-in controller steers along a planned driving line and follows a speed plan: it slows for bends, stops at signs and red lights, and pulls away gently. It changes lanes only for a reason: to make a turn or an exit, to get out of a lane closed ahead, or to pass a slow car. It stops at a sign for about a second and a half, as a person does.

- **Planner-aware controller interface**  
  Your own controller receives vehicle state plus path targets and a preview of the road ahead, and returns steer, throttle, and brake.

- **comma-style device output**  
  Two forward cameras, accelerometer, gyroscope, speed, and steering angle, with labels for the future path and lane lines, in openpilot's coordinate frame.

- **Traffic and people**  
  Anything from empty roads to dozens of cars, trucks, motorcycles and cyclists, with people on the sidewalks and crossing the street. Most behave; some speed, tailgate, run lights, drift in their lane or step out without looking.

- **Crashes that count**  
  Touching a vehicle, a person, a building, a post, a sign or a tree ends the drive with a penalty. Hitting a person costs the most.

- **Radar and lidar**  
  A forward radar that reports tracks as a car's does, with the speed of each, and an optional spinning lidar, both cheap enough to run in real time.

- **Simple car bodies**  
  Sedan, coupe, SUV and pickup shapes sized from each car's own dimensions, as wire or painted, with the camera, radar and lidar mounted where they would be.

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

Press `S` in the demo to toggle self-driving, or `O` to engage openpilot (see [Driving with openpilot](#driving-with-openpilot)). `Esc` pauses: the scene freezes, dimmed, with your score (one point a second plus any crash penalty, lower is better), distance, speeds, route progress, stop signs and the drive's seed; `Esc` again exits, `Enter` starts the drive over, and any other key drives on. The same screen shows when a drive ends, with `Esc` to exit and `Enter` to start over.

Every drive is made from a seed (a six-digit number, which a click on the pause screen copies) that rebuilds the same world, traffic and sky: `python -m src.game --seed 482913` drives it again, and `Enter` then starts that same drive over rather than a new one.

Starting over (`R`, or `Enter` on the pause screen) builds the new world in the background: the last scene stays on screen, dimmed, with a turning ring and the new drive's seed until it is ready.

While the world is being built a loading screen plays: a car picked at random rolls out of the dark and settles on its springs, mirrored in a black floor, as people walk, run and cycle past in front of it. It is a different car and a different crowd every time, and no two people on screen are the same. When the world is ready it keeps playing until you press a key.

## For Developers

Run the tests (headless, fast-forward, in parallel, every one seeded so it is the same each run):

```bash
pytest -q                      # everything but the long drives
SLOW=1 pytest -q               # with the whole-route drives too
VISUALIZE=1 pytest -k s_curve  # watch in a window at real speed, one test at a time
```

Read what a device on the windscreen would record:

```python
from src.sim.device import Device

frame = Device(env).read()
frame.road_image, frame.wide_image      # camera pictures
frame.accelerometer, frame.gyroscope    # motion sensors
frame.lane_lines, frame.road_edges     # labels for training
frame.intent, frame.intent_distance     # what the route does next: a model input
frame.blindspot                         # blind-spot monitor (left, right): a model input
frame.plan_path                         # where the built-in planner means to go
```

The path a model learns is where the car **really** went over the next 10 s, which no frame can know when it is read. A `DriveLog` keeps a drive's frames and fills in `path` and `path_speed` from the poses the device then reached:

```python
from src.sim.device import DriveLog

log = DriveLog()
while driving:
    env.step(...)
    log.add(device.read(images=False).arrays())
rows = log.arrays()                     # every field stacked; path is NaN past the end of the drive
```

The intent is what a navigation instruction tells a driver, since a camera cannot show which way a route goes: one of `none`, `turn_left`, `turn_right`, `lane_change_left`, `lane_change_right`, `keep_left`, `keep_right` (in the order of openpilot's desires), and how many metres ahead it begins.

Add radar and lidar (see [Radar and lidar](#radar-and-lidar)):

```python
frame = Device(env, radar=True, lidar=True).read()
frame.radar.tracks                      # up to 16 objects ahead
frame.lidar.ranges                      # (16, 360) metres
```

Record a self-driven route to image frames plus an `.npz` of sensors, intent and labels (`path` is where the car went, `plan_path` what the planner meant):

```bash
python -m tools.record_drive --world town --seconds 60 --out debug/drive --radar --lidar
```

## Cars and sensor mounts

Each car in `data/cars.json` gets a simple body in one of four shapes, by its category: sedan, coupe, SUV or pickup. It is drawn as wire, or painted with `B` (always as wire in wireframe mode, `F1`). The physics still uses the car's outer box.

| Sensor | Where it sits |
| --- | --- |
| Camera (the device) | Top centre of the windscreen, behind the glass |
| Radar | Front edge of the hood, on the centre line |
| Lidar | Centre of the roof, on top |

Heights follow the car: the camera is 1.35 m up in the Corolla and 1.83 m in the F-150. `car_model(car).mounts` in `src/sim/carmodel.py` has the positions; `DeviceConfig(mount_height=..., mount_forward=...)` overrides the camera's.

## Traffic vehicles and people

`src/sim/actors` makes the vehicles and people that fill the roads (see [Traffic](#traffic)), and the knobs that vary them. Everything comes from a seed, so the same seed always gives the same car, person or driver.

```python
from src.sim.actors import random_vehicle_spec, build_vehicle, random_driver
from src.sim.actors import random_person_spec, build_person, pose_person

spec = random_vehicle_spec(42)              # kind, size, mass, colour, extras, dirt
model = build_vehicle(spec)                 # mesh with parts (paint, glass, lights) and wheel bones
driver = random_driver(42, spec.kind)       # speed, following gap, how drunk or distracted

person = build_person(random_person_spec(7))
person.posed(pose_person(person, "walk", 0.3))      # also "run" and "stand"
```

- **Vehicles:** sedan, coupe, hatchback, wagon, crossover, SUV, minivan, pickup, van, step van, box truck (small to large), semi with a van, refrigerated, flatbed or tanker trailer, motorcycle (four types) and bicycle (four types).
- **People:** children to elders, with their own height, build, clothes, hair, hats, bags and phones, and their own walk (stride, arm swing, bounce, stoop, limp, sway). Riders sit on bicycles and motorcycles and pedal.
- **Behaviour:** each driver, walker and cyclist gets traits that the traffic model drives them by: how fast, how close, how attentive, how law-abiding.

See them all on one page, with moving walk, run and pedalling cycles:

```bash
python -m tools.actor_review --out debug/actor_review.html
```

## Buildings

Houses, flats, small offices, shops, towers, shacks, farmhouses, barns and sheds. A scene makes about thirty low-poly shapes (8 to 80 triangles each) and stands every building from them, each with its own width, depth, height, wall (plaster, brick, siding, planks, metal sheet, concrete, glass, stone), roof, colours, windows and door. A whole town of 350 buildings is about 10,000 triangles, drawn instanced.

Nothing is modelled on a wall: windows, doors, shopfronts and bricks are drawn by the shader from where on the wall a pixel is, so they keep their size on a building of any size and there are no layers to flicker. Windows light up at night.

To look at a scene's worth: `python -m tools.building_review` writes `debug/building_review.html`.

Round the homes stand bushes, hedges, conifers and flower beds (`src/sim/plants.py`): four shapes of at most 36 triangles, drawn instanced, each plant with its own size, green, flowers and outline. Leafy trees and bushes turn yellow, orange and red, a few in most worlds and most of them in an autumn one.

Low ground away from roads and buildings holds ponds (`src/sim/water.py`). A shallow bowl is dug for each, so nothing is flooded, and the water mirrors the sky, hills, trees and houses by looking them up in the picture already drawn: one copy of the screen while a pond is in view. Towns have none. The water is only looked at: a car can drive through it as through any dip.

## Traffic

Other road users are switched on with one setting. The game picks at random each time, from empty roads to a busy town, well or badly driven.

```python
env = Environment({"world": "town", "traffic": 0.6}, mode="eval")     # 0 empty .. 1 busiest
env = Environment({"traffic": {"vehicles": 20, "walkers": 10, "mix": "chaotic"}})
env = Environment({"traffic": "random"})                              # what the game does

obs, reward, terminated, truncated, info = env.step(command)
info["traffic"]         # {"vehicles": 20, "people": 10, ...}
info.get("crash")       # {"kind": "person", "penalty": 1000.0, "speed": 8.2, ...} when the drive ends in one
env.traffic.events      # what went wrong out there: ran_red_light, phantom_brake, jaywalk, collision, ...
```

- **How it moves.** Traffic has no physics. Each vehicle follows a route of its own through the same lanes, turns, stop lines and speed limits the player's car is given, and holds only a position along it, a speed and a sideways offset. Your car keeps its full physics at 300 Hz; traffic moves once per frame.
- **Drivers.** They keep a gap to whatever is ahead (other traffic, your car, a person in the road), slow for bends and lower limits, give way to what crosses their path, and cruise within 10 mph of the limit. Each has its own traits, so some tailgate, roll or run stop signs, run red lights, weave when drunk, miss things while looking away, or brake for nothing. One that cannot stop in time brakes hard and swerves.
- **People.** In towns they walk the sidewalks alone or in groups, wait for a gap and cross, sometimes without looking, sometimes running, sometimes stopping in the road. Some ride bicycles on the sidewalk; others ride in the road with the traffic. Outside towns some two and three lane roads have a sidewalk of their own, and people come and go round the homes: out of the door, across the yard, stopping a while.
- **People are where you are.** There are far more places to walk than people, so whoever is left more than 230 m behind is put down again 100 to 190 m away, mostly ahead. Nobody nearer than that is ever moved, in sight or not.
- **Crashes.** The drive ends (`reason` is `"crash"`) when your car touches anything, and the penalty is added to the cost of that step: a person or cyclist 1000, a vehicle 400, a building 300, a tree 250, a lamp post or signal pole 200, a sign 100, a bench or bin 60 (driving costs 1 a second). Change them with `"crash_penalties": {"sign": 20}`, or switch the check off with `"collisions": False`.
- **Traffic hitting traffic.** Far from your car nothing happens and they sort themselves out. Within 150 m the two brake to a stop and ease part of the way to the kerb, where they stand for half a minute.
- **Drawing.** A world makes at most 26 different meshes and repaints them for each vehicle and person. Every pose (wheels turning, a walking and a running stride, pedalling) is stored on the graphics card, so a frame costs one small buffer and one draw call per mesh. The cameras, radar and lidar all see the same traffic.

Cost on a laptop's built-in graphics (AMD Radeon 780M) at 1280 x 720, town world, from `python -m tools.traffic_bench`. A frame has 16.7 ms at 60 frames a second, and the car's physics runs 5 steps in each:

| Traffic | Vehicles | People | Whole frame | Slowest 1% | Moving traffic | Drawing traffic |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0 | 0 | 9.9 ms | 12.2 ms | | |
| Some | 26 | 22 | 11.4 ms | 14.5 ms | 0.8 ms | 0.6 ms |
| Busiest | 64 | 56 | 12.2 ms | 15.5 ms | 1.4 ms | 0.6 ms |

The meshes are about 1,500 triangles each, so nothing is swapped for a simpler shape with distance; traffic further than 320 m from the car is not drawn.

The built-in driver (`S`) is an expert that knows where everything really is, played fair (`src/sim/truth.py`): it knows only what the cameras could see (a 120° view ahead, nothing hidden behind a vehicle), half a second late, as a driver reacting, carried on from there; anything that drops out of view is remembered for 1.5 s. A model trained on its driving gets the same view. It is an adaptive cruise control: it picks out the nearest vehicle, person or cyclist in the car's own path, matches its speed, keeps a 1.6 s gap and queues down to a standstill (`src/controllers/follow.py`).

It gives way (`src/controllers/yielding.py`): anyone who will be in the car's path when it gets there is a stop on the plan, drawn on the road as a red bar a few metres short of them, and the car brakes as hard as that takes; it brakes at once when even that is not enough. It goes round what stands in the way (`src/controllers/around.py`): the line eases over in good time, by as little as passes with air (0.6 m, a metre for people), keeps to the side it picked, and comes back once past. It never goes up onto a kerb: on a town street that leaves only a little room on the car's own side, so it goes round on the other side or waits; into the other lane only when nothing is coming. When braking alone cannot stop in time it swerves as well, towards where the person is not heading, as far as the tyres allow.

It also makes room (`src/controllers/avoid.py`): when something coming the other way would pass too close, the driving line moves towards the car's own side of the road, by up to 1.8 m, which on a one-lane road puts the outside wheels off the pavement as the traffic itself does; beside a kerb it moves over only as far as keeps the car 0.3 m clear of it, and never towards the kerb through a turn. Town turns themselves swing a little wide of the corner, so the inside rear wheel stays off the kerb. It stays over until everything has gone by, then comes back. Where moving over cannot make room it slows, to a stop if it must. People and cyclists near the road get more: the line eases away from them where it can, and the car slows the closer they are (someone 1 m from the car's side is passed at about 6 m/s over their own speed, someone 3 m off at about 14 m/s), so a sidewalk in town costs nothing but a walker on a country shoulder does. Nobody drives along the middle lane of a three or five lane road: it belongs to neither direction.

The car has a blind-spot monitor (`src/sim/blindspot.py`), the rear corner radars a Toyota has: someone in the lane beside, from the mirrors to a few metres back, or coming up in it fast enough to be there within 3.5 s. openpilot gets it as the car's `BSM` message (and then will not change lanes into someone), a recorded frame has it as `frame.blindspot`, and the built-in driver checks it like a mirror before it moves over.

It passes, too (`src/controllers/overtake.py`). Held up by a car at least 3 m/s slower than it wants to go, where the lane beside runs the same way and stays open, with no turn, exit, lane change or stop on the route until it would be back, and nothing slower in that lane, it signals, moves over calmly (a lane change takes about five seconds), goes by, and signals back in once there is a comfortable gap behind. It does not pass people, cars queuing at a stop, or anything on a street with a limit under 25 mph. If it is held up in the passing lane too, it drops back in behind; it never cuts back in beside the car it is passing. It does not pull out while the blind-spot monitor shows someone beside or coming up in the passing lane, nor come back in while someone is beside it on that side. The car being passed is followed by reckoning once it is out of sight alongside.

Reverse is a gear like the others: each car has its gearbox's own reverse ratio, and the gearbox only changes direction at a standstill. On the keyboard, hold Down after the car has stopped to back up, and Up to stop and go forwards again.

### Scenario levels

Short scripted tests of the driving, on a flat straight track at noon (`src/sim/scenario.py`). Any collision fails a level; it is passed by reaching the finish in time.

| Level | What happens |
| --- | --- |
| `cones` | cones, barrels and a bin, at the edge of the lane, in it and on the centre line |
| `crossing` | someone crosses well ahead, a bicycle crosses, someone steps out and stands in the lane, someone runs out late |
| `crowd` | sixty people crossing back and forth; the car edges through as they let it |
| `traffic` | four lanes of traffic and a slow car ahead: pass it in time, only into gaps |

People never walk into the side of the car: near it, nobody steps closer. Moving over onto someone the blind-spot monitor shows beside fails a level too.

```bash
python -m tools.scenarios                  # drive and score every level
python -m tools.scenarios crowd --watch    # watch the planner drive one
python -m src.game --scenario crossing     # drive it yourself (S hands over)
```

Not there yet: deliberate lane changes and cut-ins (traffic only changes lanes where its route does), people waiting for the walk signal (they cross on gaps in traffic), hazard lights, and headlights that light the road (lamps glow at night but cast no beam).

## Radar and lidar

Both measure the same world the cameras see, drawn once more by the graphics card as distances into a picture a few dozen pixels high. Like the cameras they need the renderer. Press `L` in the game to see their returns.

```python
from src.sim.ranging import Lidar, LidarConfig, Radar

Radar(env).read().tracks                # long_dist, lat_dist, rel_speed per object
Lidar(env, LidarConfig(channels=32, azimuths=720)).read().points()
```

- **Radar:** 60 degrees wide, 200 m, 20 Hz, up to 16 tracks that keep their slot from scan to scan. It ignores the road and anything met at a glancing angle.
- **Lidar:** 16 beams between -15 and +15 degrees, one reading per degree right round, 100 m, 10 Hz. Each return says what it came off (ground, structure, building, sign, vehicle, person, cyclist).
- **Traffic:** both see every vehicle and person. A radar track's `rel_speed` is how fast that object is drawing away along the radar's line: a car ahead at your speed reads 0, a parked one or a building reads minus your speed.

Cost on a laptop's built-in graphics (AMD Radeon 780M), town world, from `python -m tools.sensor_bench`:

| Sensor | One reading | Share of real time |
| --- | --- | --- |
| Road camera, 964 x 604 (for comparison) | 5.8 ms | 11.6% at 20 Hz |
| Radar, 120 x 10 beams (default) | 1.9 ms | 3.9% at 20 Hz |
| Lidar, 16 x 360 (default) | 3.7 ms | 3.7% at 10 Hz |
| Lidar, 32 x 720 | 7.2 ms | 7.2% at 10 Hz |
| Lidar, 64 x 1440 | 21.7 ms | 21.7% at 10 Hz |
| Lidar, 128 x 2048 | 61.9 ms | 61.9% at 10 Hz |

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
- **Corolla CAN:** wheel speeds, steering, pedals, gear, cruise state, turn signal, and the radar's tracks of what stands ahead (there is no traffic yet, so no car to follow).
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
| 🟡 | **5. Richer worlds** | Intersections, traffic lights, stop signs, other traffic, cyclists, pedestrians, animals, and random static or moving obstacles. *Junctions, signals, signs, traffic, cyclists and pedestrians work today; animals and loose obstacles do not yet.* |
| 🟡 | **6. Driving dataset** | Record huge numbers of expert drives across random roads, conditions, and cars: video, sensors, and controls. *A recorder for camera frames, sensors, and labels exists; no dataset yet.* |
| ⬜ | **7. Driving model** | Train a neural network that drives these random courses on its own, inside the simulator. |
| ⬜ | **8. Sim-to-real video** | Close the gap between game-like renders and real camera footage, either with a more realistic renderer or by using AI video models to turn one simulated drive into many photo-real versions of the same road (different lighting, weather, surroundings). |
| ⬜ | **9. Real-world fine-tuning** | Fine-tune on real comma drive logs so the model handles real video and real sensors. |
| ⬜ | **10. Tiny model on a comma 3X** | Shrink the model to run on-device, then controlled test drives and safety testing. |
| ⬜ | **11. Open release** | Publish the model and an openpilot fork for others to experiment with, once it has proven safe in testing. |

✅ done · 🟡 in progress · ⬜ planned

## Why Spinout

Spinout is aimed at the gap between toy 2D controller demos and heavyweight driving stacks: fast to iterate on, grounded in real control problems, and simple enough to modify.
