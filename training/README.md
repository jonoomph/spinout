# Training

Everything for training a driving model in Spinout lives in this folder, with its own packages. The simulator does not need any of it: `pip install -r requirements.txt` in the folder above stays six packages.

The plan is in [docs/training-plan.md](../docs/training-plan.md).

## Install

Training has its own environment, which also holds the simulator's packages, so one process can drive and train. It needs Python 3.10 or newer and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 training/.venv
uv pip install --python training/.venv/bin/python -r training/requirements.txt
```

Run everything from the top of the repository, as `training/.venv/bin/python -m training.<script>`.

## Rules

- Code here may import `src`. Nothing in `src/`, `tools/` or `tests/` may import this folder, torch, lightning or onnx: `tests/test_dependencies.py` checks it.
- A trained model reaches the simulator as an ONNX file, never as Python code.
- Use the well-known packages as they are meant to be used: Lightning for the training loop, torchvision for the vision part. No hand-written training loops, optimizers or model zoos.
- Tests for this folder go in `training/tests/`, and run only in this environment.

## Compare live drives

From the repository root, run the same three scenes with each model. The expert drives once per scene. Training uses those examples in memory. Each exported ONNX model then controls a fresh simulator without assistance for up to 40 seconds.

```bash
training/.venv/bin/python -m training.compare --recoveries
```

- **base** shuffles individual frames. **feedback** adds measured steering angle and yaw rate.
- **group** shuffles 16-frame windows and still predicts one frame at a time. **gru** trains on the same windows with 256 units of memory. Each training window starts with zero state. Live inference carries state between decisions until the drive ends.
- **--recoveries** continues the base checkpoint three ways for ten more epochs. **extra** repeats expert frames. **lateral** adds expert takeovers after drifting 0.6 m or turning 6° off course. **recovery** also asks the expert to drive after four seconds below 0.25 m/s. Each arm gets the same number of updates. These branches train the single-frame model.

Use `--variants base --recoveries` for just the takeover comparison. The existing `training.memorize --rounds 1 --stalled-seconds 4` also supports the standstill trigger. It only calls the expert during assisted collection. The expert decides whether to stay stopped or move.

Check `training/runs/compare/summary.json` for each drive's termination, maximum route deviation, stop violations, time stationary at the end, and throttle and brake usage. A stationary finish can be legitimate. Compare it with expert progress and the scene before calling it a stall. Route metres are the final route coordinate, which starts around 15 m on these scenes and can jump when the car leaves the route.

### Test the pedals separately

```bash
training/.venv/bin/python -m training.compare --variants base speed --pedal-check --out training/runs/pedals
```

The **speed** variant predicts the expert's speed one second ahead. Each drive's last ten frames have no future speed target. The ONNX export converts the difference from current speed to an acceleration request between −4 and +2 m/s². The PyTorch checkpoint stores the raw speed predictor. Wrap it in `SpeedController` for inference. The `_pedals` results use expert steering, while the ordinary rows give the model both tasks. Set `--seed 42` to change the training initialization and shuffle while keeping the same scenes.

See the [measured results and demo](../docs/training-smoke.md) for comparisons and limitations.

### One policy for curves and intersections

The LSTM takes both cameras and vehicle and route inputs. One recurrent state feeds one joint output for steering, acceleration and brake hold. The simulator passes both hidden and cell state between control ticks using the existing ONNX memory input. Each training window starts with fresh state, and the live driver resets it when attaching or returning from an intervention. The takeover comparison still fine-tunes only the single-frame baseline.

To compare the LSTM and the single-frame model on a country route, a signalized right turn and left and right turns at stop signs, run

```bash
training/.venv/bin/python -m training.compare --seeds 1 --town-seeds 3,21,24 \
  --variants lstm base --seconds 32 --epochs 12 --workers 4 --out training/runs/turns
```

For a broader training set, use `--seeds 1 --town-seeds 1,3,18,21,24 --seconds 40`. Seed 1 with its default layout is country. Forcing town on seed 1 gives a left at a light. In town 18 the expert stops at a red light and then turns right. An agent arriving earlier or later can see a different phase. Use `--variants group gru lstm` to compare memory with the same 16-frame grouping.

Each drive's `turns` in `summary.json` describes mapped turns reached or within 30 m ahead. The report associates the closest sign or light within 12 m before turn entry. It checks speed and signal phase from 8 m before to 2 m after the stop line. The exit flag means the route projection got 3 m past the turn. Check violations, deviation and crashes as well. A car can leave the road and still project past the exit. These measurements are evaluation data only.

## Rewind and practise with one recurrent policy

Run from the repository root with the training environment above.

```bash
training/.venv/bin/python -m training.practice --rounds 1 --control --out training/runs/first-practice
```

This launches five independent live scenes. Country seed 1 has a curve. Town seeds 1 and 18 turn at lights. Town seeds 21 and 24 turn left and right after stop signs. The default 40-second horizon covers the first turn in each expert drive. Use `--seconds 90` for longer drives. The default camera weights come from ImageNet. To reuse the vision encoders from a single-frame comparison, supply `--encoder training/runs/compare/base/base.pt`.

1. The expert demonstrates each scene. Two frozen camera encoders produce features before each action. One 128-unit LSTM learns steering, acceleration and brake hold together. Training uses complete drives, right-padding shorter drives with masked targets. Camera features stay in memory for this run.
2. A fresh simulator runs each policy without help. The first deviation over 1.25 m, traffic violation, extended standstill or crash gives a place to rewind. An unsuccessful drive without a trigger uses the end. A standstill is a candidate for review, since waiting at a red light can be correct.
3. Each worker recreates the scene and plays back its earlier controls. It checks time, position, velocity, angular velocity and forward direction at the branch. A mismatch aborts the run. Replaying the observations also rebuilds the current model's recurrent state.
4. The expert takes over at the branch. Only recoveries meeting the driving checks enter the buffer. The prefix supplies context but has no action labels. `--buffer 20` retains the newest 20 recoveries alongside all original expert examples.
5. Each round trains, retries the original branches, and runs every scene again from reset. A retry includes forced earlier controls. Only the fresh drives count as autonomous results. With `--control`, an independent copy of the parent receives the same number of updates on repeated original expert drives from the same scenes.

Inspect `summary.json` in the output directory. Each `round-N.onnx` contains the complete driving policy and can be run through `training.memorize --drive`. The smaller `.pt` file contains the recurrent policy only. The trainer works in rounds. Workers share an immutable model within a round. They wait for training and publication before getting the next version.

For a concurrency check, add `--extra-scenes 5 --workers 10`. Each added seed selects a layout, car, terrain, hour and weather, with traffic and other actors disabled. Scenes are sampled once per run and reused for exact retries. The report lists any extra scenes excluded after the expert failed. Larger batches increase CPU, memory and rendering load. A short launch check does not establish sustained training throughput.

Use `--rewind 4 1.5` to branch four seconds before the first round's failures and 1.5 seconds before later rounds' failures. The last value repeats. The default is four seconds throughout.

Use `--holdout 10` to reserve ten additional scenes for a baseline and final comparison after training. They are separate from `--extra-scenes` and supply no training labels. See `holdout.json` for the scored scene indices and all raw reports. Use a fixed seed and scene counts when comparing runs. An encoder trained elsewhere may have seen these scenes, so check its training set too.

The whole-drive gate requires a normal finish, no reported violations, at most 1.25 m deviation, at least 80% of the expert's final route coordinate, at least as many cleared signs, the first required turn, and no excessive terminal standstill. Route coordinates start above zero. For a short process check, this gate can pass before the car encounters the target maneuver. Also inspect first-turn tracking, stationary finishes, crashes and violations separately. A higher turn count alone can hide a traffic violation.

### Comparing live corrections

Keep the seed, encoder, scene count, duration and update count fixed. Give each run its own output directory. The same lesson works on generated scenes with `--extra-scenes`. No map edits or recorded drives are needed.

```bash
training/.venv/bin/python -m training.practice --lesson disturb --rounds 1 --holdout 5 --out training/runs/disturb
```

- `--lesson rewind` keeps the original single rewind per failed drive.
- `--lesson correct` gives PID the wheel after 0.85 m of lateral error, 0.20 radians of heading error or five seconds stationary. A legal wait can also trigger this check. PID drives for at least two seconds and hands back after one second within 0.4 m and 0.08 radians of the route.
- `--lesson disturb` adds throttle or braking for 1–2 seconds or a steering bias for 0.4–0.9 seconds. Errors start only while moving and aligned. Drift interrupts the error immediately. Otherwise a seeded choice gives the model a chance to recover or calls the expert. Each scene and round has its own random stream.
- Add `--guard-stops` to either continuous lesson to give PID control near planned stops until the plan releases the stop and the car is aligned. This is an experimental teaching heuristic.

The LSTM sees every frame through handbacks. Its inputs are two camera views, speed, simulated blind-spot flags, posted limit and navigation intent with distance. The last two come from the simulator map. Planner errors, stop distance and the identity of the driver are unavailable to the network. Any future deployment needs equivalent inputs or retraining.

Only completed expert intervals with finite labels contribute to the loss. Crashes, violations and abnormal endings discard all labels in a lesson. This conservative rule can lose useful early examples. Alignment alone does not prove a recovery was optimal. Inspect `rounds[].lesson_metrics` and each assisted drive's `events` in `summary.json`. Events use zero-based 10 Hz ticks. The handback tick belongs to the model. Compare fresh autonomous drives and held-out results separately from assisted drives.

### Watch a checkpoint in the game

```bash
training/.venv/bin/python -m training.watch --seed 1
```

This prefers the local `training/runs/plan-28/round-0.onnx` forecast version of checkpoint 28 when present and otherwise uses `training/runs/overnight-1218/round-28.onnx`. Use `--checkpoint PATH.onnx` for another exported driving policy. Checkpoints are excluded from Git. Press Space at the loading screen to start with the model engaged. Press S to toggle model control, R for another scene or Esc to pause. The default uses empty roads in dry daylight. Add `--traffic` for normal game conditions. Custom controller sessions cannot be replayed with the built-in expert.

Watch mode polls for completed commands at 60 Hz. It captures both cameras on the game thread at 10 Hz and runs ONNX in one background worker. The car holds the previous command until a new prediction is ready. A slow prediction can delay capture, and inference latency can change the trajectory. Training and checkpoint scoring keep synchronous per-tick inference for reproducibility.

### Preview a future plan

With a planning checkpoint, the speed card shows the current maneuver. The **solid blue** forecast and **dashed green** planner reference use the same camera pose and timestamp. A **red bar** marks where predicted speed first drops to 0.5 m/s or below. This is a forecast of stopping, not a sign detector. Press **P** to cycle through comparison, forecast alone, forecast with white lane lines, forecast with gold pavement edges, and the original simulator guide. The onboard cameras exclude all overlays.

Fit a diagnostic output to the frozen checkpoint 28 LSTM with its matching encoder. This estimates the planner's future from the existing recurrent state. The separate steering and pedal outputs continue to drive. The predicted line can disagree with the path the car actually takes.

```bash
training/.venv/bin/python -m training.practice --plan-probe training/runs/overnight-1218/round-28.pt \
  --encoder training/runs/probe/turns/base/base.pt --steps 1200 --rounds 0 --out training/runs/plan-28
training/.venv/bin/python -m training.watch --seed 1
```

To train the control and forecast outputs together, use the following experiment. It adds steering angle and yaw rate to the existing camera, navigation and vehicle inputs. The map geometry and speed plan are expert targets only.

```bash
training/.venv/bin/python -m training.practice --plan --lesson disturb --holdout 5 \
  --encoder training/runs/probe/turns/base/base.pt --out training/runs/plan-preview
training/.venv/bin/python -m training.watch --checkpoint training/runs/plan-preview/round-1.onnx --seed 1
```

The ONNX `plan` output has 13 samples and 13 columns per sample. Columns 0–4 give forward and right displacement in metres, speed in m/s, acceleration in m/s² and heading in radians relative to the capture pose. These use the time grid in `training/plan.py` out to 4.73 seconds. Columns 5–8 give rightward offsets in metres for the left and right lane markings and pavement edges. Columns 9–12 estimate their availability. Boundaries use a spatial grid out to 31.7 metres so they remain visible when stopped. Missing geometry is masked individually. The forecast does not feed back into the controller.

### Fine-tune a forecast and test trajectory tracking

```bash
training/.venv/bin/python -m training.trajectory
training/.venv/bin/python -m training.score_trajectory training/runs/plan-28/round-0.onnx
training/.venv/bin/python -m training.score_trajectory training/runs/trajectory-test/step-500.onnx
training/.venv/bin/python -m training.watch --checkpoint training/runs/trajectory-test/step-500.onnx --tracking path --seed 1
```

The first command starts from the local checkpoint 28 forecast model and its matching encoder. It updates the forecast layer faster than the recurrent policy and adds extra lateral loss on near-term predictions. Each of 500 updates uses all accepted practice demonstrations. The five validation drives supply metrics only. The camera encoder stays frozen. See `errors.json` for absolute errors on the same expert states and `scenes.json` for scene selection.

The score command evaluates the five familiar and five validation drives from reset in each mode and writes a sibling `.scores.json` file. Use the same `--tracking` values in the viewer. The default `direct` uses the model's immediate controls. In `path` mode pure pursuit steers toward the predicted path roughly one second ahead, clamped to 5–22 m, retaining direct steering if the prediction ends short. The `both` mode also adjusts pedals toward predicted speed one second ahead. Neither tracking mode uses the green planner line as a control input.

### Lane centering and shoulder recoveries

```bash
training/.venv/bin/python -m training.recovery_fit
training/.venv/bin/python -m training.score_recovery
```

These commands build on the step-500 trajectory checkpoint, matching camera encoder and direct-control scores above. Each worker generates an empty country road. A seeded sequence alternates small offsets, larger lane errors, starts across the road and starts straddling the near pavement edge. The last two include heading toward and away from the target line. Placement resets recurrent state and the vehicle controls. The expert receives eight seconds to recover. A crash, violation, premature end or failure to stay moving within 40 cm and 5 degrees of the route throughout the last second rejects the demonstration. Only shoulder drills allow the placement helper's own-side paving check to fail.

The joint policy trains for 400 updates with equal loss weight on complete recoveries and original clean demonstrations. Validation compares the expert and both unassisted policies at matched placements on separate seeds, then runs ordinary 40-second drives. Inspect `training/runs/recovery` for the checkpoints, placement outcomes and fresh-drive scores. These drills use empty roads and modest heading errors. They do not evaluate traffic gaps, reversing or full turnarounds.

### Compare road geometry supervision and camera fine-tuning

Start with the step-500 trajectory checkpoint and matching camera weights from the trajectory experiment. Run from the repository root.

```bash
training/.venv/bin/python -m training.vision_trial
training/.venv/bin/python -m training.vision_check
training/.venv/bin/python -m training.score_vision
```

The simulator generates expert images in memory. The learner caches the frozen camera activations before each final residual block. Each trial starts from the same policy and samples one clean drive and five complete recovery episodes per update for 400 updates. The two groups contribute equally. The cameras use fixed batch normalization statistics.

| Export under `training/runs/vision-trial` | Objective | Camera weights |
|---|---|---|
| `control.onnx` | Actions and plan | Frozen |
| `geometry.onnx` | Actions, plan and signed road geometry | Frozen |
| `tuned.onnx` | Same as geometry | Last residual block of both cameras updated |

The extra `road_state` ONNX output predicts lateral offset in metres, heading error in radians and curvature in inverse metres at 5, 15 and 30 metres ahead. Its only input is the shared image representation. Labels follow the simulator's route line, which can differ from the nearest lane center when the car crosses into another lane. The geometry output supplies a training loss. Steering still comes from the joint policy. To reproduce the tuned export use `tuned-encoder.pt` with `tuned.pt`.

`errors.json` tracks validation error during training. `first-second.json` checks the actual ONNX outputs on the first ten frames of each reserved successful expert recovery, including steering direction when the expert requests at least 0.5 m/s² of lateral acceleration in magnitude. The score command compares autonomous recoveries and uninterrupted drives in separate JSON files for each model.

The last part of `vision_check` places the car 0.75 m right and 0.75 m left of the same reference on each of 12 fresh country seeds. Both images use the same station, speed, heading, time and zero recurrent state. A calibrated visual offset should increase by 1.5 m. See `paired.json` for the immediate lateral acceleration and estimated offset at both placements.

### Balanced wide-camera feedback

This experiment uses the step-500 driver and the placement list from the vision trial. Keep the original camera weights, the trajectory checkpoint and its scores, and the local tuned vision export for the paired camera check.

```bash
training/.venv/bin/python -m training.spatial
training/.venv/bin/python -m training.spatial_export pooled
training/.venv/bin/python -m training.spatial_export spatial
training/.venv/bin/python -m training.score_spatial
training/.venv/bin/python -m training.score_spatial --first-second --additional
training/.venv/bin/python -m training.watch --checkpoint training/runs/spatial/spatial.onnx --seed 1
```

Twelve times along each live expert drive the renderer makes ten wide-camera views from displaced and rotated poses. The car stays on its actual trajectory. The offset and yaw magnitudes span five ranges with independent signs. Only geometry is supervised at these poses. A perturbed view never inherits the original steering command. The learner trains on 36 generated country roads, checks eight separate roads, and measures sensitivity to a 1.5 m shift on twelve paired views. The renderer and network use the same wide-camera field of view.

Both models learn from the same images and labels. The pooled model averages the final feature map over space. The spatial model compresses its channels and keeps the 6 by 16 layout. The latter has more parameters. At export the learned visual estimate supplies a bounded steering correction proportional to estimated offset and sideways speed. The model runs in a single ONNX graph. The original recurrent controls, predicted plan and pedals remain intact except for the added steering correction. The blue overlay still shows the recurrent forecast and does not simulate the path after correction.

```bash
training/.venv/bin/python -m training.spatial_export spatial --gain 0.5
training/.venv/bin/python -m training.spatial_export spatial --heading-only
training/.venv/bin/python -m training.score_spatial spatial-gain0.5 spatial-heading
training/.venv/bin/python -m training.spatial --roads 96
training/.venv/bin/python -m training.spatial_export spatial96
training/.venv/bin/python -m training.score_spatial spatial96
training/.venv/bin/python -m training.score_spatial --first-second --additional spatial96
```

The 96-road run uses the same validation seeds and epoch count with more optimizer updates. All exports and scores are local to `training/runs/spatial`.

### Lane following from base image weights

Run these commands at the repository root. Only the optional baseline comparison needs an old driving checkpoint (trajectory-test/step-500.onnx).

```bash
training/.venv/bin/python -m training.pid_trial
training/.venv/bin/python -m training.score_pid expert oracle planner
training/.venv/bin/python -m training.score_pid baseline
training/.venv/bin/python -m training.score_pid --lights oracle baseline planner
training/.venv/bin/python -m training.watch --lane town --seed 1
```

Use `--lane country` for rural roads. P switches between the blue prediction alone and a comparison with the dashed green reference. The reference is drawn only in the viewer. Ordinary watch commands still support the earlier drivers.

The simulator's optional `stay_in_lane` setting follows the main lane through straight junctions, omits closures and ends the drive where continuing straight is impossible. Training uses empty, dry, daylight worlds. The simulator needs a route to teach and measure the task. The student's only inputs are road and wide images, forward speed, steering angle, yaw rate and its own memory. There are no route instructions, speed limits or planner targets in its input.

Each camera uses the same fixed ImageNet RegNetY-800MF weights. The training process caches spatial feature maps in memory and learns a spatial projection, a 128-unit LSTM and a single three-second plan. Each training example is a complete drive or recovery, padded within a batch with the padding excluded from loss. The default 500 updates start fresh. Rerunning replaces the local model in `training/runs/lane-pid`. The cache is sized for this small experiment.

The network predicts current lateral and heading errors, distance to a stop (100 m represents no near stop), and 31 samples of curvature, speed relative to current speed, acceleration and road bank compensation. The display integrates the same curvature and speed used for control. The model updates at 10 Hz and the existing PIDSteeringController and SpeedController track its latest plan at 60 Hz. There is no secondary steering correction or direct action output.

The expert score runs the full self-driving mode. The oracle passes the simulator plan through the student's plan format and the same two controllers. The learned driver builds fresh PID targets from its predictions. Evaluation uses fresh starts, including paired placements with reset memory after four seconds of expert driving. A legal stop can exceed the generic five-second standstill trigger, so inspect the separate stop and resume events in the 60-second light checks. These checks do not test yielding to traffic.

### Fixed-distance preview

```bash
training/.venv/bin/python -m training.pid_trial --distance
training/.venv/bin/python -m training.score_pid distance
training/.venv/bin/python -m training.check_distance
training/.venv/bin/python -m training.watch --lane country --seed 102
```

The lane viewer prefers `training/runs/lane-pid/distance.onnx` when available. Specify `--checkpoint training/runs/lane-pid/planner.onnx` to see the original three-second prediction. The dashed green guide samples up to 60 m of the driving line, ending at the route boundary. It is only read when drawing the comparison.

The distance model predicts curvature at 2 m intervals out to 60 m. Its blue curve shows the road path even at a standstill. Its speed, acceleration and road bank estimates still cover three seconds. The controller samples the same curvature at distances derived from predicted speed. A long blue line does not imply permission to proceed past a stop. The original model still draws only the path it predicted.

Run `training.check_distance` after training both variants for a paired comparison on three expert drives. It measures lateral error at equal distances along the curves in the vehicle frame. The older forecast often ends before the measurement point. The matched counts exclude those frames. For a separate diagnostic, `training.pid_trace` logs the original time-based driver's outputs and PID requests on three fresh drives to CSV.

### One-road smoke test

Country seed 102 in lane mode has bends and no junctions, lights, signs or traffic. The first three commands train independent models from ImageNet on the same road. The fourth checks delays for the final model. The last command previews it.

```bash
training/.venv/bin/python -m training.one_road
training/.venv/bin/python -m training.one_road --disturbances 6
training/.venv/bin/python -m training.one_road --disturbances 6 --absolute-speed
training/.venv/bin/python -m training.one_road --disturbances 6 --absolute-speed --verify
training/.venv/bin/python -m training.watch --lane country --seed 102 --checkpoint training/runs/one-road/noise-6/absolute/distance.onnx
```

Each run uses 500 updates on full drives. The disturbance count adds seeded expert drives with a new steering bias every 1.5 seconds above 3 m/s. Labels come from the expert before the disturbance. The absolute-speed model predicts speed directly and converts it back to the same controller interface inside the exported graph. To restore its PyTorch weights use `Planner(absolute_speed=True)`.

Outputs are under `training/runs/one-road`. The optional prior baseline is the multi-road distance checkpoint. The two assisted diagnostics replace only one part of the plan with teacher values. Only the joint trial uses both learned controls unaided. Use `--score-only` with the same model options to rescore a saved export. After scoring, `--verify` measures time to the expert's 40-second finish station with fixed inference delays of zero, one and two simulation frames.
