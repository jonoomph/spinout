# Live driving checks, 17 December 2026

Historical experiment notes. Use the [current training recipe](../training/README.md) for a new run. Earlier scripts and instructions are available at commit `2ed6a19`.

**Keep the saved round 4 checkpoint as the reference.** It drove the country scene and stayed near the route on both town scenes. It finished stationary for 21.78 seconds on seed 2 and ran a stop sign on seed 7. The expert finished moving on both. The saved model still had those two problems with expert steering. With expert pedals it cleared seed 2, but crashed on seed 7. The two control tasks need separate checks.

## What changed

- **Sample on controller updates.** At 60 Hz physics and 10 Hz control, commands started on ticks 1, 7 and 13. The old sampler used ticks 1, 6 and 12. After the first frame, it usually paired the camera with a command already held for five physics steps. Sampling immediately after each update leaves one physics step between the expert's decision and the captured state.
- **Keep the speed plan steady while the expert drives.** Feeding the live expert's steering and acceleration through the model's conversion code reached route coordinates 581.6, 201.9 and 330.3 m. Continuously rebuilding the speed plan from current speed, as the original takeover code did, gave 191.1, 99.1 and 97.6 m. The standalone expert reached 572.5, 200.7 and 327.4 m. Holding the plan during a takeover reduced interventions on seed 1 from six to three. All these figures describe assisted or expert drives.
- **Measure the failures.** Count crash terminations even when there is no collision object. Check violations and time stationary at the end alongside progress and deviation. The route coordinate starts near 15 m and can jump after leaving the road. A run with no violations may simply have stopped before reaching the sign.

## Results

Each row covers the same three empty, dry, noon scenes. The last column lists maximum absolute route deviation on seeds **1 / 2 / 7**, in order. The first five rows isolate the existing checkpoint and controls. Unless marked as assisted, the training variants drive without help during evaluation. Runs lasted up to 40 seconds. A crash can cut a drive short, leaving less time to incur other failures.

| Model or check | Crashes | Stop signs run | Stationary at finish ≥4 s | Worst deviation by seed (m) |
|---|---:|---:|---:|---|
| Saved round 4 | 0 | 1 | 1 | 0.77 / 0.64 / 0.50 |
| Saved model pedals, expert steering | 0 | 1 | 1 | 0.15 / 0.11 / 0.06 |
| Saved model steering, expert pedals | 1 | 0 | 0 | 5.52 / 0.60 / 1.97 |
| Expert requests, model conversion, held plan | 0 | 0 | 0 | 0.15 / 0.11 / 0.07 |
| Expert requests, model conversion, rebuilt plan | 0 | 0 | 1 | 0.20 / 0.10 / 0.07 |
| Original timing | 3 | 1 | 0 | 29.58 / 2.34 / 2.10 |
| Aligned timing | 1 | 0 | 2 | 12.69 / 0.13 / 1.30 |
| Aligned plus steering and yaw rate | 1 | 3 | 0 | 79.81 / 86.79 / 2.53 |
| Smooth L1 loss | 3 | 1 | 0 | 25.22 / 6.00 / 5.79 |
| Aligned pedals, expert steering | 0 | 0 | 2 | 0.15 / 0.12 / 0.06 |
| Speed target, expert steering | 0 | 0 | 0 | 0.15 / 0.10 / 0.07 |
| Speed target, full control | 3 | 0 | 0 | 31.30 / 2.15 / 3.31 |
| Saved steering with speed pedals | 0 | 1 | 0 | 8.71 / 0.63 / 2.20 |
| Aligned steering with speed pedals | 0 | 1 | 0 | 15.29 / 0.89 / 1.82 |
| Spatial pooling | 0 | 3 | 0 | 166.85 / 56.74 / 1.34 |
| Grouped frames | 3 | 1 | 0 | 27.67 / 6.78 / 5.05 |
| Grouped frames with GRU | 1 | 0 | 2 | 7.74 / 5.48 / 5.08 |
| Grouped, recalibrated batch norm | 3 | 1 | 0 | 14.28 / 6.73 / 5.06 |
| GRU, recalibrated batch norm | 2 | 0 | 1 | 32.39 / 6.51 / 4.37 |
| Frozen vision, new head | 2 | 0 | 1 | 59.54 / 2.69 / 5.50 |
| Frozen vision, new GRU head | 3 | 2 | 0 | 68.14 / 54.85 / 1.65 |
| Extra training | 1 | 1 | 2 | 15.23 / 0.90 / 1.04 |
| Original lateral takeovers | 1 | 3 | 0 | 33.75 / 21.41 / 1.63 |
| Original lateral and stall takeovers | 0 | 3 | 0 | 10.61 / 144.50 / 2.74 |
| Corrected lateral takeovers | 2 | 3 | 0 | 24.79 / 20.79 / 4.84 |
| Corrected lateral and stall takeovers | 2 | 3 | 0 | 10.22 / 20.43 / 1.65 |

## How to interpret the comparison

The saved model had ten seeds, randomized placements and four takeover rounds. It is the practical reference. The controlled baseline for the new models is **aligned timing**, with the same three seeds for training and evaluation, 400 frames per seed, training seed 41, 20 epochs, batch size 64 and learning rate 0.0003. The original timing arm dropped the last frame of each drive to match the count. The table shows one training run per variant. All three roads were in the training data. The speed comparison below also uses a second training seed.

- **Loss and observations.** Adding measured steering angle and yaw rate left the camera frames and labels identical. Smooth L1 with beta 0.1 replaced the two Laplace losses. It detected all 25 stopped frames in the training set with three false positives. The baseline missed all 25. The better classifier still crashed in every live scene.
- **Spatial pooling.** Retaining a 2 × 4 grid of 98 features per camera instead of averaging each of 784 channels across the frame avoided crashes but left the route on two seeds.
- **Speed prediction.** The speed model predicts expert speed one second ahead in units of 10 m/s. The last ten targets of each drive are masked. A one-second controller converts the speed error into acceleration limited to −4 through +2 m/s². Both the speed and instantaneous acceleration models were tested with and without expert steering.
- **Memory.** Compare the 256-unit GRU with the grouped control. Both trained on four 16-frame windows per batch. Each window started with fresh state. Inference carried state for the entire drive. Recomputing batch normalization on shuffled frames did not resolve the problem. A second pair froze the aligned model's vision networks and trained new heads on their features. These tests leave longer sequences, warm starts and recurrent takeover training open.
- **Interventions.** Extra training and each takeover branch started from the same aligned checkpoint. Each got ten more epochs at 0.0001, with 303 additional slots filled with takeovers and random expert examples. Lateral triggers used 0.6 m or 6° and handed control to the expert for three seconds. The stall trigger added four seconds below 0.25 m/s as another reason to call the expert. Correcting the speed plan changed the states reached and the number of examples. Lateral takeovers supplied 215 frames before and 123 after. Adding the stall trigger supplied 303 and 180 respectively.

See the training commands to repeat the main comparisons. The runner uses the corrected speed plan and matches the extra training count to the largest set of interventions in that run. Historical timing, controller diagnostics, speed prediction, spatial pooling, loss changes and the frozen and recalibrated models were separate checks.

## Was the speed target repeatable?

With expert steering and training seed 41 the speed model reached 174.7 m on scene 2, compared with 87.6 m for the instantaneous acceleration baseline. It stayed below 0.25 m/s for about 8.6 seconds before starting again and cleared one stop sign. On scene 7 it cleared the sign with no violation, though no 10 Hz sample after launch was below 0.25 m/s. The [stop judge](../src/sim/rules.py) accepts speeds up to 0.5 m/s near the line. Pairing this model's pedals with the saved steering improved scene 2 progress to 178.2 m, but it ran the sign on scene 7 and drifted 8.71 m off the route on scene 1.

Changing to training seed 42 exposed the problem. With expert steering, the speed model ran both signs on scene 2 and the sign on scene 7. It drove through the stops instead of getting stuck. In full control it crashed on scene 2. Across both training seeds with expert steering, the speed target reduced stationary finishes of four seconds or more from five of six to zero. The number of stop signs run increased from one to three. More progress also exposes the car to more signs. The one-second target has yet to show consistent braking.

| Training seed 42 | Crashes | Stop signs run | Stationary at finish ≥4 s | Worst deviation by seed (m) |
|---|---:|---:|---:|---|
| Aligned timing | 2 | 1 | 0 | 2.63 / 5.91 / 1.81 |
| Speed target | 1 | 2 | 0 | 12.67 / 6.64 / 3.38 |
| Aligned pedals, expert steering | 0 | 1 | 3 | 0.17 / 0.10 / 0.07 |
| Speed target, expert steering | 0 | 3 | 0 | 0.15 / 0.29 / 0.07 |

## Demonstration on this machine

The local checkpoint is in the ignored training runs directory. The following command runs the existing model and expert side by side in the report. The model controls all three actuators.

```bash
training/.venv/bin/python -m training.memorize --drive training/runs/memorize-3/model-4.onnx --seeds 1,8,9 --seconds 40 --workers 3
```

These were selected after reviewing the saved runs. All three were in the original training set. In a fresh replay each finished moving with no reported crash, red light or stop-sign violation. The maximum deviations were 0.77, 1.00 and 1.10 m. The model applied more than 2% brake on 51, 53 and 11 control ticks respectively. This is a demonstration of basic control. It does not establish stop-sign handling, lane safety or generalization.

## Next experiment

Keep the saved checkpoint for demonstrations and keep scenes 2 and 7 in the benchmark. First isolate the pedals with expert steering. Collect more examples of each approach, including different starting speeds and braking distances. Measure the minimum speed before each line and time to restart. Require both stopping and restarting across training seeds. A trigger that fires only after a stall arrives too late to teach the approach. Restore learned steering once this check passes and repeat on unseen roads. Defer increasing the recurrent model size until the grouped single-frame control can drive reliably.

## Joint LSTM and intersection follow-up

The optional 256-unit LSTM shares both cameras, vehicle and route inputs, memory, and a single readout for steering, acceleration and brake hold. The same policy operated all controls in these trials. On the original 20-epoch test it crashed on scene 1, reached only 65.0 and 49.9 m on scenes 2 and 7, and deviated by 15.05, 11.80 and 3.04 m. Neither town drive reached the first stop line. The GRU and grouped controls above used the same window length and training budget, though the exact shuffle order differed between experiments.

The intersection test trained both models for 12 epochs on four 32-second expert drives. The LSTM trained on 16-frame windows and the single-frame model shuffled individual frames. This compares the training approaches together, without isolating recurrence from batching.

| Scene | Single frame | LSTM |
|---|---|---|
| Country 1 | Crashed | Ended behind its starting position |
| Town 3, signalized right | Reached exit, 2.67 m deviation | Ran red and crashed |
| Town 21, stop then left | Stationary for final 22.2 s | Ran sign and crashed |
| Town 24, stop then right | Stationary for final 21.5 s | Ran sign and crashed |
| Town 1, signalized left, evaluation only | Crashed before turn | Crashed before turn |
| Town 18, red then right, evaluation only | Stationary for final 18.7 s | Ran red and crashed |

The two evaluation-only routes ran for up to 40 seconds. The expert completed the signalized left on green and stopped on red before completing the right. The signal was green during the training expert's first right on town 3. The LSTM arrived on red. The next joint training set should include multiple light phases on the same route, with sequences spanning approach, wait, restart and turn. Neither recurrent experiment established reliable intersection driving.

See the [whole-drive practice results](training-practice.md) for the follow-up with full episodes, expert recoveries and fresh-start evaluation.
