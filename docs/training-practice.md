# Whole-drive practice in SpinOut

**On five familiar scenes the first intervention trigger moved later. On five new scenes there was little change.** No autonomous drive met the full smoke criteria. This is a test of the training loop and a single model initialization. The current checkpoint is experimental.

## Fresh starts on the five practice scenes

| Training | Median seconds to first trigger | Crashes | Violations | Stationary finishes ≥4 s | Passes |
|---|---:|---:|---:|---:|---:|
| Initial expert imitation | 10.52 | 4 | 2 | 1 | 0 |
| Repeat original examples, 100 updates | 10.02 | 4 | 1 | 1 | 0 |
| Recovery round 1, 100 updates | 10.82 | 4 | 2 | 1 | 0 |
| Recovery round 2, 200 updates total | 13.52 | 4 | 1 | 1 | 0 |
| Recovery round 3, 300 updates total | 17.82 | 4 | 1 | 0 | 0 |

The trigger is a deviation over 1.25 m, a violation, a crash or the onset of a standstill lasting over five seconds. A drive with no trigger contributes its elapsed time. A wait at a red light can be legitimate. This measure helps locate problems but cannot establish safe driving. The equal-update control was run only for round 1. The later changes could also reflect more optimizer steps.

Both stop-sign approaches reached zero speed to two decimal places and restarted in round 3. Neither turn stayed within 1.25 m of the route. On the curve, the first trigger moved from 7.52 to 32.02 seconds. The final drive still went 32.1 m off route. The car ran the red light in town 18.

## What the retries showed

The simulator reproduced each branch by replaying controls from the scene seed. All 15 expert recoveries passed the gate. In round 1 the learned retry in town 21 stopped and turned left within 0.54 m of the route, then crashed. It stayed stopped when restarted from the beginning. In round 2, two of four first turns stayed within 1.25 m on retries. No round reproduced an in-tolerance first turn from reset. Earlier observations and the state reached by the updated policy matter.

## Unseen drives

The five randomized 40-second scenes used four vehicle models, wet and dry roads, different terrain and different lighting. They supplied no examples to these checkpoints. Both the initial policy and round 3 crashed five times. Median time to first deviation moved from 4.12 to 4.22 seconds. No expert finished a mapped turn in these five windows, so this sample does not measure generalization to unseen turns. Future evaluation should reserve unseen scenes for each maneuver and signal phase.

## Method and next run

One joint 128-unit LSTM consumed cached features from the frozen camera networks of the earlier single-frame intersection model. It trained on five 400-tick expert drives for 250 updates. Each round kept the original examples and added successful expert recoveries, with the earlier model-controlled ticks used only for context. The first rewind used four seconds. Later rounds used 1.5 seconds. Ten concurrently dispatched drives reproduced all ten reports from the five-worker recovery and fresh-drive batches after correcting the handling of mixed job arguments.

The [practice command](../training/README.md#rewind-and-practise-with-one-recurrent-policy) runs the loop. For similar settings on this machine use the following command. It runs the equal-update control in every round and evaluates the baseline and last checkpoint on held-out scenes.

```bash
training/.venv/bin/python -m training.practice --encoder training/runs/probe/turns/base/base.pt \
  --rounds 3 --rewind 4 1.5 --control --holdout 5 --out training/runs/practice-repeat
```

The local encoder checkpoint is ignored by Git. Omit the encoder argument for the ImageNet initialization, which changes the experiment. Results from the pilot are in `training/runs/practice/summary.json` and `holdout.json`. The next useful comparison would repeat the same update budget with more varied approaches to the same maneuvers. Track stop, restart, turn exit and intervention-free distance on unseen routes. Add training volume in stages while that curve improves.

## Continuous lessons compared with one rewind

One 40-second practice round used seed 41, the same frozen camera checkpoint as above, 250 initial updates and 100 additional updates per method. We compared fresh autonomous drives on the five familiar scenes and five previously reserved scenes. Times below are median seconds before the first trigger. The batches differed in supervised tick count and simulator time.

| Lesson | Familiar seconds | Familiar crashes | Violations | Held-out seconds |
|---|---:|---:|---:|---:|
| Initial imitation | 10.52 | 4 | 2 | 4.12 |
| Rewind | 10.82 | 4 | 2 | 4.42 |
| Repeated corrections | 13.02 | 5 | 2 | 3.72 |
| Corrections with disturbances | 10.02 | 4 | 1 | 4.72 |
| Corrections with planned stop guard | 10.62 | 4 | 2 | 3.92 |

No policy passed a whole scene. Every policy crashed on all five held-out drives. The disturbance policy stopped and completed the right turn in town 24 within 0.891 m of the route, then crashed. Only the country and town 21 assisted lessons supplied new targets for that policy. Town 24 was still in initial imitation. The held-out drives had no reference turns within the horizon.

Repeated corrections yielded 150 supervised ticks across two accepted drives. Disturbances yielded 281 across two. The guard increased that to 830 across five without improving held-out driving over initial imitation. Two independent workers reproduced identical events, features and labels for the seeded country disturbance drive.

Keep rewind as the default. Test disturbances across multiple initializations and more generated scenes with unseen turns before promoting them. Reserve fresh evaluation seeds after tuning on this set. See the [lesson options](../training/README.md#comparing-live-corrections).

## Eight-hour disturbance run

Started with the disturbance policy above. Six workers generated 60-second drives on new empty roads. Each round mixed successful demonstrations and completed recoveries with five reference drives and a rolling buffer of 96 episodes. The vision encoder stayed frozen. The joint LSTM received 100 updates per round at 0.0002.

In 215 rounds the run processed 1,290 generated scenes, accepted 1,150 expert drives and 813 disturbance drives, and used 263,716 recovery labels. The 56 checks reused six reserved 40-second scenes. No drive passed. Of 336 first triggers, 288 were route deviations, 46 were stop signs and two were standstills.

| Checkpoint | Crashes out of six | Violations | Median seconds before trigger |
|---|---:|---:|---:|
| Starting model | 4 | 0 | 7.67 |
| Round 28 | 3 | 1 | 6.17 |
| Round 172 | 4 | 1 | 10.87 |
| Round 215 | 6 | 1 | 8.02 |

Round 28 was selected for viewing by crash count. These results give no evidence of reliable lane following. The next experiment should expose predicted geometry and speeds to distinguish perception errors from control errors. Local reports and checkpoints are under `training/runs/overnight-1218`.

The watch app originally blocked the display on inference. On seed 1 at 4K the asynchronous version averaged 59.9 FPS versus 40.2 with synchronous inference, while predicting ten times per second. Use synchronous evaluation for checkpoint comparisons.

## Forecast experiment

With the same five practice scenes and update budget, the joint forecast and control model reached a first trigger at a median 2.92 seconds after imitation and 3.02 after one disturbance round. The earlier disturbance model reached 10.02 seconds. On the five reserved scenes the new model reached 3.62 seconds versus 4.72 for the earlier model, with three crashes versus five. Neither passed a scene. The experiment changed the loss, feedback inputs and initialization together, so the cause of the earlier deviations is unresolved.

For a diagnostic comparison we froze checkpoint 28 and fitted only a forecast layer for 1,200 updates on five demonstrations. Across 12 synthetic recurrent ticks the exported commands, camera features and memory were identical to the original. The forecast estimates the planner target from the LSTM state. It does not reconstruct an internal trajectory used by the original policy. See [preview controls and reproduction](../training/README.md#preview-a-future-plan).
