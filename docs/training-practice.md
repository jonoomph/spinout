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
