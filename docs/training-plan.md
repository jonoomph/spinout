# Driving model: training plan and notes

## Current baseline

Use the [training recipe](../training/README.md) to rebuild the dual-camera lane driver. Keep its lane reader fixed for the next speed experiment. Measure both underspeed and overspeed, then add stop and resume scenarios. Earlier planning notes follow.


Planning notes from 16 December 2026, revised twice on 17 December, the second time around one live training loop. The steps were then put in a new order: a model drives early, the expert is improved alongside, and real roads are checked from the start. The trainer and [live smoke comparisons](training-smoke.md) now cover the first driving experiments. Each number is marked as one of:

- **measured**: run on the Zenbook (Ryzen 7 8840HS, Radeon 780M) on one of those days
- **published**: from comma's or LEAD's own pages, linked at the end
- **guess**: a starting point to test

## Goal

Train a small vision model in the simulator that can take over from the built-in self-driving, and later run on a comma 3X. Compare it with the built-in driver and openpilot on the same drives.

| Machine | Job |
|---|---|
| RTX 5070, 12 GB | Training, and large batches of drives. Ryzen 9 5900XT (16 cores, 32 threads), 62 GB of RAM, a 916 GB SSD with 377 GB free on 17 December |
| Zenbook | Testing inference, and extra sims |
| comma 3X | Final target, and the limit on model size |

## The plan

One live loop. The sims drive while the model trains, and old moments are thrown away. There is no big recorded dataset. The sim can save any moment, try something, see how it ends and go back, and the loop is built on that.

1. **Place** the car somewhere: on its line, or off it, turned, too fast or too slow. The expert drives the first 2 s or so, so the model has some history to look at.
2. **The model drives.** About once a second: save, let the expert drive 5 s from there, rewind. What the expert did is the label, and it is right wherever the model has got itself. (This is DAgger.) Early on the expert does most of the driving.
3. **Branch** where the model and the expert disagree: try about 5 choices from the same moment, let the expert finish each, and score them all.
4. **After a failure,** go back to the last moment from which the expert could still save it, and practise from just before. If the expert cannot save it from 8 s before either, it is the expert's fault or the world's: put it on the bug list and do not train on it.
5. **Train** from the rolling buffer, send the new model to the sims, and repeat.

Snapshots (the car put anywhere, pictures taken, nothing driven) can give the vision part a start. They are optional, and tested like every other part.

RL from pictures, from scratch, is ruled out: the Zenbook makes about 6 million moments a day, far too few. The branch scores already tell the model what each choice leads to, which is much of what RL would have to find out by trying. RL stays the last resort.

### Placing the car

- Off its line, at an angle, and at the wrong speed, with the road's real traffic and weather around it.
- Smaller angles and offsets at higher speed, and only where there is free space. A car put against a wall or pointed at the verge at 60 mph teaches nothing.
- Keep a placement only if the expert gets out of it.

Put anywhere without a check, 14 of 100 placements crashed (measured). With the check in `src/sim/place.py`, 1,073 of 1,076 got back with nothing hit, and the other three are refused now (see [Before training](#before-training)). About half the time no spot is offered: the car is standing, coming up to a stop, or part way round something.

### Branching

Someone walks out 45 m ahead of a car doing 13 m/s. Each choice is held for 2 s, then the expert takes over, 8 s in all. Costs are penalties plus seconds lost (measured):

| Distance to them | Brake hard | Brake | Coast | Hold speed | Speed up |
|---|---|---|---|---|---|
| 57 m | 5.8 | 5.1 | 4.1 | 4.1 | 1000 |
| 50 m | 6.0 | 5.2 | 4.6 | 4.6 | 1000 |
| 44 m | 6.1 | 5.5 | 5.1 | 1000 | 1000 |
| 37 m | 6.3 | 5.8 | 1000 | 1000 | 1000 |

So branches say which moments matter, by how much, and when it is too late. Two rules:

- **Learn the cost of every choice; do not copy the winner.** Someone at the kerb looks the same whether or not they are about to step out. Copying the winner teaches hindsight. Costs average out over many such moments to the right amount of caution, with no need to work out what the cameras could not see.
- **Do not let failures fill the buffer.** Moments picked because they ended badly make people seem to step out more often than they do, and the model will brake for nothing. Pick moments by what could be seen at the time, count replayed failures for less, and mix in lookalikes where nothing happens.

Start with speed choices only: brake hard, brake, coast, hold, speed up. Add moving left and right later. The costs are a little hopeful, because the expert finishes each branch, not the model.

### What each part is worth

Build the loop once and switch parts off: same small model, same training time, same unseen routes. This replaces the earlier comparison of three ways of teaching.

| Run | Where it is tested |
|---|---|
| Expert drives only, nothing else | Empty roads |
| Full loop without branching | Empty roads |
| The same, without placement | Empty roads |
| The same, with snapshots first | Empty roads |
| Full loop, with and without branching | Traffic |

### Steps and pass marks

Get the simplest model driving first, then add one part at a time and measure it. The pass marks are guesses.

1. **Read what a model needs.** Nothing is saved to disk at any step: a drive is its seed, and the sim makes it again when it is wanted. The labels still missing (the expert's steering and acceleration, the speed limit), and pictures at the model's own size (see [Before training](#before-training)).
2. **Memorize 10 drives and drive them again.** Ten seeds, driven by the expert straight into the trainer's buffer, over and over. A small trainer, an ONNX file, and a driver in the sim that runs it. This is a test of the plumbing, not of learning: memorizing is the easiest thing a network does, so a failure here is a wrong label, picture, unit or delay. Pass: the model drives all 10 again.
3. **Copy only, on empty roads.** The live loop with the model never at the wheel: the expert drives new seeds all the time, tested on unseen routes with the first small leaderboard. It will drift; the number is what every later part is measured against. Time the model on the comma 3X.
4. **Check against real roads, from here on with every model** (see [Real roads](#real-roads)).
5. **Rewind and placement** as proper parts of the sim, with tests, then the live loop without branching. Pass: on empty roads, finish at least 95% as many unseen routes as the expert. The 4-hour training target is for this step, not for full driving.
6. Add turns, stop signs and lights, to the same mark.
7. Fix the rest of what the expert should not know. Add traffic, people and weather, and turn branching on.
8. Consider RL only when two rounds in a row bring no real gain and the model is within about 3 points of the expert on 1,000 unseen seeds.

**Alongside all of it: the expert is the ceiling.** It got stuck on 9.4% of 1,000 routes and crashed at fault on 1.7% (measured), and a model that copies it can do no better. Sort the stuck drives by cause and fix the commonest first. Aim for under 3% stuck before step 7 (guess).

### Real roads

Nothing above shows the model a real picture, and a model that has only seen the sim will very likely not drive a real car. Do not leave this to the end.

- **Measure it early.** Run each model on recorded real drives and compare its path with where the car really went. Nothing is driven, so it is cheap and safe. It does not show how the model recovers, only whether it sees a real road at all.
- **Real drives to use:** comma2k19, 33 hours of California highway from a comma EON with the car's positions (published, MIT), to be checked: it has the long-range camera only, at 910 px focal length. Later, drives from our own 3X, which have both cameras.
- **What helps, in the order to try:** a vision part that starts from weights trained on photos; varying the sim's colours, noise, blur and exposure; training the vision part on real drives as well, with the real path as its label.
- If the real-road error does not come down as the sim score goes up, stop adding sim parts and work on this.

## First runs

17 December, `training/memorize.py`, on the 5070 machine: seeds 0–9, 40 s each, empty roads at noon, in the dry. The model sees one moment, both cameras at 512×192, with no memory; the vision parts are RegNetY-800MF from ImageNet weights, 12.4M parameters in all. The model is tested on the same seeds it learnt, so this shows the loop works, not that it drives roads it has not seen (measured).

| Run | Crashed | Metres (expert 4,142) |
|---|---|---|
| Expert drives only, 30 epochs | 8 of 10 | 2,102 |
| The same, with the car put off its line every 3 s | 9 of 10 | 2,365 |
| Then the model drives and the expert takes over, round 1 | 4 of 10 | 3,498 |
| Round 2 | 1 of 10 | 3,595 |
| Round 3 | 2 of 10 | 3,605 |
| Round 4 | 1 of 10 | 3,241 |

- **The plumbing works.** The ONNX file gives what the trained model gives to within 5e-6; the steering label turns back into the same steering exactly.
- **One plumbing bug, found and fixed:** the model's pedals were trimmed by the telemetry's acceleration, which is over one physics step and read 2.35 m/s² for a car standing still. Three of the ten drives never got going. It is now measured from the speed between moments, as the expert's own speed controller does.
- **Copying alone cannot drive, even roads it has learnt by heart.** It fitted the expert's steering to within 0.04 m/s² (labels average 0.5), and still crashed on 8 of 10. Working the pedals alone it drove all ten; steering alone it crashed or wandered off on all ten. Small steering errors add up, and it has never seen the car off its line.
- **Putting the car off its line helps a little; the expert taking over helps a lot.** A takeover happens when the car is 0.6 m or 6° off its line; the expert drives 3 s, and those moments are trained on. Takeovers fell from 54 to 30 in four rounds, and the metres the model drove between them from 36 to 95.
- **It levels off after two rounds,** still well short of the expert in towns: on seed 2 it stops 11 m short of a stop sign and never sets off again. From one picture it cannot tell it has already stopped. This needs the memory of the last seconds.
- **The expert cannot watch.** Asked for a command it does not drive with, its feedback winds up: it asked for +0.23 steering where on its own drive it gave +0.003. A takeover resets it and has the planner lay a way back, as a placement does.
- **Speed:** one sim makes the two pictures at about 8x real time on this machine; ten 40 s drives took 20 s. 30 epochs over 4,000 moments took about 4 minutes.

The [follow-up smoke comparisons](training-smoke.md) tested a 1.6 s GRU, driver feedback, and the speed plan during takeovers.

## Decisions

Agreed with Jonathan:

- Train on the 5070, test on the Zenbook, and deploy to the comma 3X.
- Copy the expert first; RL, if ever, after that.
- Train live: no large set of drives saved up front.
- Place the car anywhere and let the expert bring it back to its line.
- One loop with parts that switch off, in place of the A/B/C comparison.
- The simplest model drives first; each part is added after it and measured against it.
- The expert may act only on what the windscreen camera could see.
- Running a stop sign or a red light costs, whether or not it could be seen.

Working choices, to change if the tests say so:

| Topic | Choice |
|---|---|
| First model | Our own (option A below), about 12M parameters (guess). Grow it only if it cannot fit the data. |
| Vision part | RegNetY-800MF from torchvision, with its ImageNet weights (see [Model A](#model-a)) |
| Pictures | Long range 512×192 at 910 px focal length, and today's 120° view bent to 512×192, as sharp in the middle as the 768-wide 180° row below. Try 180° later. |
| Rate | 10 a second |
| Memory | The last 2 s at 10 Hz, and about 14 s before that at 1 Hz. Taking turns at an all-way stop can take the expert 13 s. |
| Inputs | Pictures, speed, the route's next turn and its distance, blind spots, the speed limit |
| Outputs | Steering and acceleration drive the car. Once branching is on, the cost of each speed choice as well. Path, lanes, road users, signs and lights are extra training signals. |
| openpilot's format | Keep its output conventions, drop its input format: our inputs need a fork anyway. |
| First drives | No overtaking and no snow. Add both later. |

The sims are likely to be the limit, so the 5070 machine's 16 cores may matter more than its GPU.

### Packages

Installing the simulator stays `pip install -r requirements.txt`: six packages, none of them for training. Tests and debug plots are in `requirements-dev.txt`.

- **Everything for training is in `training/`**, with its own `requirements.txt` and its own environment (`training/.venv`, Python 3.12). That environment holds the simulator's packages too, so one process can drive and train.
- **`training/` may import `src`, never the other way round.** `tests/test_dependencies.py` fails if anything in `src/`, `tools/` or `tests/` imports torch, lightning, onnx or `training`.
- **A model reaches the sim as an ONNX file.** Running it in a sim needs onnxruntime, which is imported only when a model is asked for.
- **Well-known packages, used as intended:** torch, torchvision for the vision part and its weights, Lightning for the training loop, checkpoints and mixed precision, onnx and onnxruntime. No hand-written training loop, and nothing under Apple's licence.
- The simulator's tests pass on Python 3.12 with numpy 2.5 as they do on 3.8 (1,172 passed, measured). Not checked: that a seed gives the same drive on both.

## Before training

- [x] **Stop signs and lights** count only once the windscreen camera could see them (`src/sim/sightline.py`): in the picture, facing the car, near enough for the weather, not behind hills, buildings, trees or vehicles, and half a second late. Other roads' lights are worked out from the car's own.
- [x] **Rain and fog** shorten how far off anything is known (`truth.sight_in`), by the same sum the pictures are drawn with (`sky.fog_density`). Checked against the long-range pictures.
- [x] **Running a stop sign or a red light** costs up to 120 or 200 (`src/sim/rules.py`), by what it really showed.
- [x] **Night:** people, cyclists, animals and things in the road are known only within the headlights, about 38 m (measured: plain at 35 m, all but gone at 45 m). Vehicles are known by their lamps. The expert drives no faster than it can stop in what it sees, about 34 mph, except on highways posted above 55 mph.
- [x] **The branch score** (`src/sim/score.py`): penalties, seconds lost against the planner's top speed, speeding, harsh braking and cornering, and near misses. In seven short scenes the sensible choice came out cheapest, and the expert was charged no near miss in 3 km of ordinary driving (measured). Leaving the road is not counted yet unless something is hit: add that before branching on sideways choices. A stretch that ends slower than the road allows is charged for getting back up to speed, so a choice is worth about the same wherever its stretch ends, and time on a slower way back after a placement is not counted as lost; the table under [Branching](#branching) was measured before both. The sim's own cost cannot rank branches, because standing still costs no more than driving.
- [ ] **Rewind** as a part of the sim, with a test that a replay matches exactly (see [Implementation notes](#implementation-notes)).
- [x] **Placement** (`src/sim/place.py`): `way_back` lays the way back the planner will, and refuses a spot unless it stays on the paving and clear of everyone, the car can be down to the road's speed and its stops, and the turn is one the car can make. `random_spot` finds one and `put` moves the car. Over 36 random worlds 1,073 of 1,076 placements got back with nothing hit (measured); the three that did not are refused now, and 320 more on the road where two of them crashed all got back. Still to do: after every placement, keep it only if the expert does get back (needs rewind).
- [ ] **Beside the car:** someone who leaves the side of the 120° view is forgotten after 1.5 s. Seed 596: the car turned left across a cyclist riding 7 m to its left.
- [ ] **Buildings and hills** do not hide road users from the expert yet; only vehicles do.
- [ ] **The route input** (`Device.route_intent`) also gives the expert's own decision to overtake, which nobody can supply when the model drives.
- [ ] **Overtaking** reads the route's coming stops, seen or not.
- [ ] **Grip** on snow and ice is read off the ground ahead, seen or not.
- [ ] **Labels missing from `Device.read`:** the expert's steering and acceleration, light colours as seen, road users, the speed limit.
- [ ] **Picture size:** the 0.25 scale in `tools/record_drive.py` gives a 662 px focal length at long range. Draw the pictures at the model's own size and focal length instead.

Once training runs, list the moments the model fits worst. If it cannot learn a moment, the expert may be using something the cameras cannot show.

## Options

| | Approach | For | Against |
|---|---|---|---|
| **A** | Our own model | Full control; can see 180° | Learns to see only from sim pictures |
| **B** | openpilot's vision part, frozen, plus our own small driving part | Quick to train; has seen real roads | Limited to openpilot's 59° wide view |
| **C** | Fine-tune all of openpilot's model | Strong start | No published training code; may forget real roads |

Do A. B is no longer the cheap test it looked: it needs an expert narrowed to 59° and drives of its own. Skip C for now.

## Model A

About 24M parameters at full size (guess); start at about 12M. Scarab, openpilot's small 1.0 model, is the ceiling: 27.9M parameters in its first training stage, plus 6.4M trained in its RL stage (published). Its file is 70 MB, which fits about 34M at 16 bits each. Its vision part is a 7.1M FastViT-T12. Speed depends on picture size as well as parameters, so time an untrained model on the 3X first.

- **Vision:** one network for long range and one for wide, about 7M each, joined afterwards. Do not stack the two pictures as layers of one image: the same pixel points in a different direction in each.
- **Memory:** a 4-layer transformer over the last 2 seconds and a sparser 14 before them, about 8M. Also takes speed, the next turn and its distance, and blind spots.
- **Outputs, about 2M:** path, steering, acceleration, lanes, road edges, road users and lights.
- **Do not feed in its own past commands.** It tends to learn "keep doing what I was doing".
- Start vision from weights trained on ordinary photos. Not FastViT, though Scarab uses it: it has Apple's own licence.
- **Vision part: RegNetY-800MF** from torchvision (BSD), about 5.6M parameters without its classifier. On the 5070 (measured, 17 December, torch 2.16): a training step on 64 pictures at 512×192 takes 87 ms, about 740 pictures a second, in 3.0 GB; exported to ONNX it is 22 MB and one picture takes 7 ms on that machine's CPU. It is plain and grouped convolutions with ReLU, which export to ONNX cleanly and train in less memory than EfficientNet for the same work. The others to time against it on the 3X, each one line to swap: EfficientNet-B0 (4.0M; openpilot used EfficientNets until 0.9.5, published) and ResNet-18 (11.2M, the simplest). A small ConvNeXt is a fourth, and needs the timm package: comma's large 1.0 model, Springbok, has a 349M ConvNeXt-XL vision part (reported by Unite.ai, not checked against the model card).

## Pictures

Pixels on a target, worked out from the geometry:

| Picture | Focal length (px) | Red light lamp (0.3 m) at 100 m | Person at 50 m | Pixels |
|---|---|---|---|---|
| openpilot long range, 512×256 | 910 | 2.7 px | 31 px | 131k |
| openpilot wide, 512×256, 59° | 455 | 1.4 px | 15 px | 131k |
| Flat 120°, 512×256 | 148 | 0.4 px | 5 px | 131k |
| 180° fisheye, 512×192 | 163 | 0.5 px | 5.5 px | 98k |
| 180° fisheye, 768×288 | 244 | 0.7 px | 8 px | 221k |

The fisheye rows assume pixels spread evenly by angle.

- **180° is nearly free.** A flat picture wastes pixels at its edges, so a fisheye of the same width is sharper in the middle.
- **Long range has to be sharp.** A comfortable stop from 45 mph takes about 90 m.
- **Small pictures suit close work**, and hide sim detail a model might wrongly rely on.

**A later layout to try:** long range 512×192 with the horizon about two thirds of the way down, plus a 180° fisheye at 512×192. That is 25% fewer pixels than openpilot. Overhead lights stay in the long-range view until about 28 m; openpilot's long-range view loses them at about 75 m, and its wide view takes over.

**How to choose:** record one set of drives in large, sharp pictures. Make about six layouts from it, train the same small network on each, and compare red-light distance, people at the sides, lane accuracy and speed. Put the best two or three through the leaderboard.

**Needed before 180° works:**

- A fisheye camera in the sim. It draws flat pictures only, so draw two or three views and bend them together.
- `FairPlay.fov_deg` in `src/sim/truth.py` widened from 120 in the same change. The expert must never react to something the model cannot see.
- Real measurements of the 3X wide lens. openpilot uses a focal length of 567 px on a 1928 px picture, which fits about 195° if pixels are spread evenly. Its own comment says the number is "probably wrong".
- The car's pillars and roof, which will hide part of the sides.

## Training

The vision part runs once on each new picture, and its features are kept with the moment. The memory and driving parts train on those, and the vision part trains on single moments at a slower pace. Features go stale as the vision part changes, so they are worked out again when it does.

| Trains on | Batch (guess, test on the 5070) |
|---|---|
| Single moments, whole model | 64 |
| Two-second clips, saved features | 256 |

- **Optimizer:** LEAD's defaults (read from its code): AdamW, learning rate 3e-4, weight decay 0.01, batch 64, bfloat16. Its cosine schedule over 31 epochs assumes a fixed dataset, so start with a constant rate here.
- **Vary** camera noise, blur, exposure, mounting angle and steering delay.
- **Path and driving labels** come from what the expert really did: in its 5 s from a saved moment, or while it had the car. Moments in between have labels for lanes, road users, signs and lights only. They are 0.1 s apart and nearly the same, so one driving label a second loses little.
- A 5 s run labels 5 s of path. Leave the rest of the 10 s path out of the loss.

### Loss

| Part | Weight (guess) |
|---|---|
| Path, as far as the label reaches (10 s at most) | 1.0 |
| Steering and acceleration, both in m/s² | 1.0 |
| Lanes, edges, road users and lights together | 0.5, lowered later |
| Cost of each choice, at branched moments | Set when branching is added |
| Jerk | Very small, so it never discourages an emergency stop |

- For branches, the model gives each choice a share, and the loss is the sum of share times cost. Cap the costs without changing their order: people, property, animals, junk.
- Use Laplace negative log likelihood for distances and accelerations: `abs(y - mu) / b + log(b)`, where the model predicts both `mu` and `b`. Leave out labels that are NaN.
- Steering in m/s² is `curvature * max(2.5, speed)**2`, the scaling `src/openpilot_bridge/worker.py` undoes.
- Predict one path. The openpilot checkout reads one (`parse_mdn('plan', in_N=0, out_N=0)`), though comma's 2025 paper used five.

### RL

- Last resort. Reward: the branch score, so progress and comfort minus penalties for people, property, animals and junk, in that order.
- comma's design (published): a TD3 variant, vision frozen, with a small bounded correction added to the trained policy. It used 50,000 one-minute segments for Scarab.
- One pass over that much driving takes about a day at 40x real time, and over a week at 4x.

## What is kept

| Kept | Where | Size |
|---|---|---|
| Rolling buffer: the last few hours of driving | RAM | About 1.5 GB an hour at 10 Hz, for a 512×256 pair as JPEG |
| Saved moments for rewinding: the last 10–15 s of each drive | Each sim's RAM | 8–23 MB each for what moves (measured) |
| Failures: seed, time and the commands given | Disk | Kilobytes |
| Models | Disk | Tens of MB each |
| A fixed list of seeds, for comparing model designs on the same drives | Disk | Kilobytes. Driven again for each comparison; a change to the sim changes the drives |

- **Why a buffer at all:** the GPU should learn faster than the sims drive (guess), so each moment is used several times. Training on moments in the order they come would also be training on near copies.
- **Mix** (guess): 50% events, 25% things that look like hazards but are not, 25% ordinary driving. If the model brakes for nothing, use more of the last two. If it reacts late, use more events.
- **Practice after a failure** starts about 5 s before the mistake and runs until things are settled, often 15–20 s.
- **The leaderboard** drives whole routes, natural mix, never cropped.

## Running it in parallel

- **Sims**, one process each, drive, label and branch, and send finished moments to the trainer. They pick up the newest ONNX file at the start of a drive.
- **Trainer** keeps the buffer, trains all the time, and writes an ONNX file about every 10 minutes.
- **Either side can restart.** A lost buffer fills again by driving.
- **Quick test** on fixed seeds about every 30 minutes. Keep the best model, not the latest.
- **Choose new drives** like the ones the model just failed, within the rule above on failures.
- **Balance the cores:** start with about half the sim time on driving and half on expert labels and branches (guess).

## Leaderboard

- The same seeds for every driver, never used for training: the built-in driver, openpilot's small and large 1.0 models, and each of ours.
- **Overall score:** share of the route completed, cut by penalties in the order people, property, animals, junk. Show at-fault crashes with people separately.
- **Categories:** safety, traffic rules, lane keeping, progress, comfort.
- **Detail:** by world, weather, time of day, traffic, paint wear and hazard type. Each failure keeps its seed and time for replay.
- **Two tables:** road following, which is fair to openpilot, and full routes with turns and junctions, which it is not really built for.
- **Score being stuck**, not only crashes.
- **End a drive when its route is finished.** Some take only 30 seconds.

| Drives | Use | 95% margin on a 5% crash rate |
|---|---|---|
| 100 | Quick check | ±4.3 points |
| 1,000 | Standard | ±1.4 |
| 10,000 | Release candidates | ±0.4 |

## Simulator speed

Measured again on 17 December, after the sim was made faster:

- 4 sims recording both cameras at 10 Hz: **7.4x** real time in total, 74 moments a second.
- Snapshots: one sim puts the car in random places and takes about **80 picture pairs a second**.
- Rewinding in the same process, pictures still working: saving what moves takes 3–17 ms and going back 1–4 ms. A save that also covers the world and the renderer takes 0.16 s and 131 MB in a town.
- Replays matched exactly, pictures included, on one country and one town seed (the town only with the fuller save).
- 8 s of future without pictures takes about 0.65–0.85 s in a small test world, 0.8 s on country roads and 1.8 s in towns and interchanges. So 5 choices at one moment cost about 4–9 s of one core.

Measured on 16 December, before that. All on the Zenbook, with both cameras:

| Setup | Speed |
|---|---|
| 1 sim, also drawing the window | 1.0x real time |
| 1 sim, window skipped | 1.5–1.8x |
| 4 sims, window skipped | 5.4x in total |
| 4 sims, no cameras at all | 8.3x in total, loading included |

Changes to one sim, over two 20-second drives (seeds 9101 and 9102):

| Change | Speed |
|---|---|
| None (`dt` 0.01, `substeps` 3, pictures at 20 Hz) | 1.8x |
| Tiny 32×16 pictures | 2.0–2.1x |
| Pictures at 10 Hz | 2.2–2.4x |
| `dt` 0.02, `substeps` 3 | 2.1–2.3x |
| `dt` 0.05, `substeps` 10 | 2.6x |

- Each simulated second costs about 0.28 s for driving and physics, and 0.28 s for pictures.
- Almost half the picture time is `Framebuffer.read_into`, waiting for the GPU. Reading pictures back a frame late should help.
- The rest is plain Python. The largest parts are `_update_wheel` (physics), `preview` (planner, run twice a step), traffic, wildlife, and road height lookups. These are the ones to compile.
- `dt` 0.05 with 10 substeps changes the physics step from 3.3 ms to 5 ms. Run the physics and controller tests and compare a few hundred drives before adopting it.
- Guess: 5–8x per sim with everything done, and 40–80x in total with 8–12 sims on the 5070 machine.
- Loading a world takes 1–10 s, with towns slowest. Take many placements from each world.
- A 512×256 long-range and wide pair is about 43 KB as JPEG at quality 90.
- The Zenbook had 27 GB free. Keep no more than 4 sims on it, and nothing else heavy beside them: it has 14 GB of RAM and ran out on 17 December.

## Implementation notes

**Simulator**

- **Rewind:** walk everything reachable from the `Environment` and its controller, copy each array, list, dict, attribute and random generator, and write the copies back into the same objects. Nothing is pickled, and the GPU objects are left alone.
- Skipping `world`, `terrain` and `render_ctx` makes the save small, but the town then did not replay exactly. These also change and have to be saved: `BuiltEdge._last` (where the last road lookup was), and the camera, shadow, headlight, puddle and cloud values in `RenderContext` and `SunShadows`. A few arrays in there change too; find them by comparing before and after a drive.
- `os.fork` also splits a drive, but a forked copy cannot safely use the GPU, so it gives no pictures.
- **Placing the car:** `place.put(env, spot)`. It keeps what the driver had seen of the road users about it; a plain `reset()` of the controller leaves it blind for half a second.
- **The expert cannot simply watch.** While it is not driving, the planner draws its line again from under the car at every step and `PIDDriveController.step` is not called. Save, let it drive, and rewind instead.
- Set `env.skip_render = True` to stop drawing the window while still taking camera pictures. On four test scenes the pictures differed by at most 1.3 levels out of 255 on average.
- Set `realtime: False`, or the sim is held to the clock.
- Get a GPU context as the game does: `SDL_VIDEODRIVER=offscreen`, then a hidden pygame OpenGL window. A standalone `moderngl` context fell back to slow software drawing (llvmpipe) most times. Check `env.render_ctx.ctx.info["GL_RENDERER"]` in each worker.
- Start each worker as a new process (`spawn`), with `OMP_NUM_THREADS=1`.
- `tools/record_drive.py` writes a drive's pictures and labels to disk, for looking at what a model is given; training does not use it. `DriveLog` fills in the path afterwards.
- `Device.route_intent()` and `frame.blindspot` already provide the route and blind-spot inputs.

**openpilot**

- The bridge runs any ONNX file in this format through `src/openpilot_bridge/worker.py`. The file needs the `output_slices` metadata.
- The checkout is at 1.0, `6c03e6e`, updated 16 December 2026. Its `driving_supercombo.onnx` is Scarab: the model ID inside it (`b387361f-...`) is the one on comma's 1.0 model card.
- The earlier checkout, `4f3eb3f`, already had the same weights in a repackaged file, so older results in `debug/openpilot/` from 11 December on are Scarab too.
- Build with openpilot's own Python first on the path, or scons fails with `No module named 'capnp'`: `PATH="$PWD/.venv/bin:$PATH" scons -u -j4`.
- The large model, Springbok, is not in the checkout. One ID on the model card, `96459b27-...`, is also on Hugging Face (766 MB), but check that it is Springbok.
- Inputs: `new_img` [2, 6, 128, 256] uint8 (long range, then wide), `desire` [8], `traffic_convention` [1, 2], `action_t` [1, 2], and three `state_` inputs to pass back in each frame. Output: `outputs` [1, 2580].
- For option B, the 512 vision features of the newest frame are `next_state_feat_q[-1, 0]`. Tested: they do not depend on earlier features or on `desire`, but they do depend on the recent pictures in `state_img_q`.
- Speed: about 13 ms a frame on the Zenbook's CPU with onnxruntime (measured). The budget is 50 ms at 20 Hz, or 100 ms at 10 Hz.
- **Bug to fix for the leaderboard:** `tools/openpilot_drive.py` reports path errors as null. It reads `frame.path`, which only `DriveLog` fills in, after the drive.
- **Runs are not always exact repeats.** The same model on town seed 2 gave slightly different numbers twice, while country seed 2 matched exactly. Find out why before comparing models drive by drive.
- The whole of openpilot (the `O` key) runs only in real time, so use the model alone for large batches and the whole of openpilot for spot checks.
- To test it headless, hold the brake until `status["engageable"]`, release it, call `press_cruise()`, then give some throttle until about 5 m/s. Without the brake the car can roll back down a hill, and engaging while it rolls backwards makes it run away.
- **Not fixed:** openpilot often warns "locationd Temporary Error" in the sim. The game also drops to 12–15 frames a second on the Zenbook some way into a drive with all of openpilot running, and then falls behind real time. Find the cause of both before scoring the whole of openpilot.
- openpilot does not know the route. On seed 672924 (fog, wet road, faint paint) it stays on the highway where the route takes the exit, which the sim scores as leaving the lane. Score exits separately.
- comma's models are on Hugging Face (`commaai/openpilot_driving_models`, MIT). The folders are not labelled with model names.
- A 180° view and turn distance need a small openpilot fork, because its warp and inputs are fixed.

## The expert today

1,000 whole routes on 17 December, before the sight fixes: 88.5% finished, 9.4% got stuck, 1.7% had a crash that was the expert's fault (measured).

The day before, 32 random two-minute drives, seeds 9000–9031, random traffic, 28 km (measured):

- 30 had no crash and did not get stuck.
- **Seed 9018:** hit a wall at about 11 mph after a highway exit, about 1.8 m off its line. Cause not found.
- **Seed 9007:** moved out about 1.5 m, stopped at 29 m to give way, and never set off again.
- Two failures in 32 is about 6%, but the true rate could be anywhere from 2% to 20%.

Found since, and fixed: on country seed 5, at 60 mph at night, it swerved for a bag first seen 21 m ahead, hit the bag anyway, then a wall at 47 mph. It now brakes in a straight line for junk it cannot miss. It still hits the bag: the night speed limit does not apply on roads posted above 55 mph, and this road, a six-lane highway in a country world, is posted 60. Only highways are posted above 55 (checked over 12 country worlds). Open: whether a highway with no divider, where junk and animals are as likely as anywhere, should be let off the night limit.

Do not train on the expert's crashes and stuck drives. Put them on its bug list.

openpilot 1.0 so far, too few drives to judge by (seed 2, 16 December):

- Model alone, country, 60 s: stayed on the road for 514 m.
- Model alone, town: left the road after 19 s and 83 m.
- Whole of openpilot, country: drove about 690 m, then ran off a bend with "Turn Exceeds Steering Limit" and hit a building.

## What others found

- **Scoring choices by letting the expert finish** is a known method, AggreVaTe (Ross and Bagnell, 2014). It builds on DAgger.
- **Copying alone drifts.** A copy-only comma model passed 5 of 24 lane-centring tests, against 24 of 24 after training in a simulator.
- **An expert that knows too much hurts.** LEAD raised its score on CARLA's Longest6 test from 22.5 to 34.1 by limiting the expert to what the model could see.
- **73 hours** of driving was enough for LEAD's final model, trained on four L40S cards for about a week.
- LEAD's best model also uses lidar and radar, and its authors list recovery as a weakness.

## Sources

- [openpilot 1.0](https://blog.comma.ai/1.0release/) and its [model card](https://blog.comma.ai/1.0release-model-card/)
- [openpilot 0.11.2](https://blog.comma.ai/0112release/)
- [Learning to Drive from a World Model](https://arxiv.org/html/2504.19077v1) (comma, 2025)
- [LEAD paper](https://arxiv.org/html/2512.20563v1) and [code](https://github.com/autonomousvision/lead) (MIT)
