# Driving model: training plan and notes

Planning notes from 16 December 2026. Nothing here is built yet. Each number is marked as one of:

- **measured**: run on the Zenbook (Ryzen 7 8840HS, Radeon 780M) that day
- **published**: from comma's or LEAD's own pages, linked at the end
- **guess**: a starting point to test

## Goal

Train a small vision model in the simulator that can take over from the built-in self-driving, and later run on a comma 3X. Compare it with the built-in driver and openpilot on the same drives.

| Machine | Job |
|---|---|
| RTX 5070, 12 GB | Training, and large batches of drives (CPU, RAM and disk still unknown) |
| Zenbook | Testing inference, and extra sims |
| comma 3X | Final target, and the limit on model size |

## Decisions and open questions

Agreed with Jonathan:

- Train on the 5070, test on the Zenbook, and deploy to the comma 3X.
- Use more of the wide camera than openpilot does, plus the long-range camera.
- Make a starting block of drives on the SSD, then run sims, inference and training in parallel.
- Aim for a mostly working model after about 4 hours of training.

Recommended, not yet confirmed:

- Keep openpilot's input and output format where possible, so one ONNX file runs in the sim, on the laptop and in an openpilot fork.
- Write our own PyTorch trainer, using openpilot's model shape and LEAD's training settings.
- Take pictures 10 times a second instead of 20.
- The picture layout, model sizes, loss weights and clip mix below.

## Order of work

1. Speed up the simulator.
2. Build the shared sim runner and the leaderboard.
3. Fix the expert's worst failures (see [The expert today](#the-expert-today)).
4. Compare picture layouts, and time an untrained model on the comma 3X.
5. Train option B as a cheap test of the whole pipeline.
6. Train option A: copy the expert, then learn recovery.
7. Add RL if the model levels off near the expert. Then the comma 3X.

## Options

| | Approach | For | Against |
|---|---|---|---|
| **A** | Our own model | Full control; can see 180° | Learns to see only from sim pictures |
| **B** | openpilot's vision part, frozen, plus our own small driving part | Quick to train; has seen real roads | Limited to openpilot's 59° wide view |
| **C** | Fine-tune all of openpilot's model | Strong start | No published training code; may forget real roads |

Do B first, then A. Skip C for now.

## Model A

About 24M parameters (guess). Scarab, openpilot's small 1.0 model, is the ceiling: 27.9M parameters in its first training stage, plus 6.4M trained in its RL stage (published). Its file is 70 MB, which fits about 34M at 16 bits each. Its vision part is a 7.1M FastViT-T12. Speed depends on picture size as well as parameters, so time an untrained model on the 3X first.

- **Vision:** one network for long range and one for wide, about 7M each, joined afterwards. Do not stack the two pictures as layers of one image: the same pixel points in a different direction in each.
- **Memory:** a 4-layer transformer over the last 2 seconds, about 8M. Also takes speed, the next turn and its distance, and blind spots.
- **Outputs, about 2M:** path, steering, acceleration, lanes, road edges, road users and lights.
- **Do not feed in its own past commands.** It tends to learn "keep doing what I was doing".
- Start vision from weights trained on ordinary photos. FastViT has Apple's own licence, not MIT: read it before releasing anything.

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

**First layout to try:** long range 512×192 with the horizon about two thirds of the way down, plus a 180° fisheye at 512×192. That is 25% fewer pixels than openpilot. Overhead lights stay in the long-range view until about 28 m; openpilot's long-range view loses them at about 75 m, and its wide view takes over.

**How to choose:** record one set of drives in large, sharp pictures. Make about six layouts from it, train the same small network on each, and compare red-light distance, people at the sides, lane accuracy and speed. Put the best two or three through the leaderboard.

**Needed before 180° works:**

- A fisheye camera in the sim. It draws flat pictures only, so draw two or three views and bend them together.
- `FairPlay.fov_deg` in `src/sim/truth.py` widened from 120 in the same change. The expert must never react to something the model cannot see.
- The same rule the other way for option B: its wide view is 59°, so its training drives need an expert narrowed to match.
- Real measurements of the 3X wide lens. openpilot uses a focal length of 567 px on a 1928 px picture, which fits about 195° if pixels are spread evenly. Its own comment says the number is "probably wrong".
- The car's pillars and roof, which will hide part of the sides.

## Training

| Stage | Method | Batch (guess, test on the 5070) |
|---|---|---|
| 1. See and drive | Copy the expert, whole model | 64 moments |
| 2. Timing | Copy the expert, vision frozen, features saved | 256 two-second clips |
| 3. Recovery | Model drives, expert corrects (DAgger) | Same, half new and half from the starting block |
| 4. Beat the expert | RL, as a small correction on the trained model | Set later |

- **Optimizer:** LEAD's defaults (read from its code): AdamW, learning rate 3e-4, weight decay 0.01, cosine schedule, batch 64, 31 epochs, bfloat16.
- **Shifted cameras:** LEAD uses a sideways and turned view for half its samples. Draw the car slightly off line with the correct path back, so recovery starts in stage 1.
- **Vary** camera noise, blur, exposure, mounting angle and steering delay.
- **Path labels in stage 3:** steering and acceleration labels can come from the expert watching. The path label is where the car really went, so it is only right where the expert was driving. Use the frames from the moment it takes over.

### Loss

| Part | Weight (guess) |
|---|---|
| Path over the next 10 s | 1.0 |
| Steering and acceleration, both in m/s² | 1.0 |
| Lanes, edges, road users and lights together | 0.5, lowered later |
| Jerk | Very small, so it never discourages an emergency stop |

- Use Laplace negative log likelihood for distances and accelerations: `abs(y - mu) / b + log(b)`, where the model predicts both `mu` and `b`. Leave out labels that are NaN.
- Steering in m/s² is `curvature * max(2.5, speed)**2`, the scaling `src/openpilot_bridge/worker.py` undoes.
- Predict one path. The openpilot checkout reads one (`parse_mdn('plan', in_N=0, out_N=0)`), though comma's 2025 paper used five.

### RL

- Reward: the leaderboard score, so progress and comfort minus penalties for people, property, animals and junk, in that order.
- comma's design (published): a TD3 variant, vision frozen, with a small bounded correction added to the trained policy. It used 50,000 one-minute segments for Scarab.
- One pass over that much driving takes about a day at 40x real time, and over a week at 4x.

## Clips

Save whole drives and tag the interesting moments. Pick clips at training time, so the mix can change without driving again.

| Use | Length |
|---|---|
| Starting block | 20 s clips from 1–2 minute drives: about 8 s before an event, 12 s after |
| Expert takeovers | From about 5 s before the mistake until settled, often 15–20 s |
| RL | 10–20 s from just before a hazard, plus some 60 s drives |
| Leaderboard | Whole routes, natural mix, never cropped |

Starting mix (guess): 50% events, 25% things that look like hazards but are not, 25% ordinary driving. If the model brakes for nothing, use more of the last two. If it reacts late, use more events.

The path label reaches 10 s ahead, so keep recording the car's position for 10 s after the last picture of each clip.

## Running it in parallel

Use the SSD as the link, so either side can crash and restart:

- **Sims** write each finished drive to a folder, and pick up the newest ONNX file at the start of a drive.
- **Trainer** reads that folder, mixes half new and half starting block, and saves an ONNX file about every 10 minutes.
- **Quick test** on fixed seeds about every 30 minutes. Keep the best model, not the latest.
- **Choose new drives** like the ones the model just failed.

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

All measured on the Zenbook, with both cameras:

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
- Loading a world takes 1–10 s, with towns slowest. Take several clips from each world.
- A 512×256 long-range and wide pair is about 43 KB as JPEG at quality 90. That is 3 GB per hour at 20 Hz, so 20 hours is about 60 GB.
- The Zenbook had 27 GB free. Keep no more than 4 sims on it.

## Implementation notes

**Simulator**

- Set `env.skip_render = True` to stop drawing the window while still taking camera pictures. On four test scenes the pictures differed by at most 1.3 levels out of 255 on average.
- Set `realtime: False`, or the sim is held to the clock.
- Get a GPU context as the game does: `SDL_VIDEODRIVER=offscreen`, then a hidden pygame OpenGL window. A standalone `moderngl` context fell back to slow software drawing (llvmpipe) most times. Check `env.render_ctx.ctx.info["GL_RENDERER"]` in each worker.
- Start each worker as a new process (`spawn`), with `OMP_NUM_THREADS=1`.
- `tools/record_drive.py` already writes pictures and labels, and `DriveLog` fills in the path afterwards.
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

32 random two-minute drives, seeds 9000–9031, random traffic, 28 km (measured):

- 30 had no crash and did not get stuck.
- **Seed 9018:** hit a wall at about 11 mph after a highway exit, about 1.8 m off its line. Cause not found.
- **Seed 9007:** moved out about 1.5 m, stopped at 29 m to give way, and never set off again.
- Two failures in 32 is about 6%, but the true rate could be anywhere from 2% to 20%.

Remove crashes and stuck drives from the training data.

openpilot 1.0 so far, too few drives to judge by (seed 2, 16 December):

- Model alone, country, 60 s: stayed on the road for 514 m.
- Model alone, town: left the road after 19 s and 83 m.
- Whole of openpilot, country: drove about 690 m, then ran off a bend with "Turn Exceeds Steering Limit" and hit a building.

## What others found

- **Copying alone drifts.** A copy-only comma model passed 5 of 24 lane-centring tests, against 24 of 24 after training in a simulator.
- **An expert that knows too much hurts.** LEAD raised its score on CARLA's Longest6 test from 22.5 to 34.1 by limiting the expert to what the model could see.
- **73 hours** of driving was enough for LEAD's final model, trained on four L40S cards for about a week.
- LEAD's best model also uses lidar and radar, and its authors list recovery as a weakness.

## Sources

- [openpilot 1.0](https://blog.comma.ai/1.0release/) and its [model card](https://blog.comma.ai/1.0release-model-card/)
- [openpilot 0.11.2](https://blog.comma.ai/0112release/)
- [Learning to Drive from a World Model](https://arxiv.org/html/2504.19077v1) (comma, 2025)
- [LEAD paper](https://arxiv.org/html/2512.20563v1) and [code](https://github.com/autonomousvision/lead) (MIT)
