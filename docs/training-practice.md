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

## Trajectory fine-tuning from checkpoint 28

The [500-update comparison](../training/README.md#fine-tune-a-forecast-and-test-trajectory-tracking) used 11 accepted demonstrations from 12 requested scenes and five separate validation drives. On matching expert observations the two-second mean absolute lateral error fell from 1.117 to 0.746 m and speed error fell from 8.17 to 5.21 m/s. This measures forecasts along expert trajectories.

Median time to first trigger in seconds across five 40-second drives per group follows. Each column uses the same seeds. None of the 60 autonomous runs passed.

| Control method | Original practice | Updated practice | Original validation | Updated validation |
|---|---:|---:|---:|---:|
| Direct | 10.72 | 17.12 | 8.52 | 6.92 |
| Predicted path | 5.52 | 5.82 | 3.92 | 4.82 |
| Predicted path and speed | 5.72 | 6.12 | 3.72 | 6.82 |

With direct control on country seed 1 the first deviation moved from 10.72 to 20.32 seconds but the car still crashed. On town seed 21 it stopped and exited the left turn within 0.722 m before a later crash. Direct control crashed in all five validation drives for both checkpoints. Keep tracking optional. Better forecast accuracy on expert observations did not imply better autonomous driving on reserved scenes.

## Explicit centering and recovery practice

Starting from the 500-update trajectory model, we added 400 updates on five original drives and 58 accepted expert recoveries from 64 placements on 12 generated country roads. The accepted set had 22 small or lane-width corrections, 21 returns from across the road and 15 returns from the shoulder. Both inward and outward headings were included, up to about 18 degrees. LSTM memory reset at placement. The original camera encoder stayed frozen.

Of 18 requested placements on three separate roads, 16 could be set up. The expert held the final second within 40 cm and 5 degrees of the route while moving on 11 of them. Both learned policies passed zero of 16, including zero of those 11. Crashes rose from three to five. On ordinary drives the median first trigger moved from 17.12 to 11.42 seconds on the five familiar roads and 6.92 to 4.72 seconds on the five validation roads. No drive passed. Recovery imitation loss dropped from 0.379 at update 100 to 0.228 at update 400.

Keep the earlier checkpoint as the baseline. The next diagnostic should measure signed lateral and heading error predictions on held-out poses and whether the initial correction points the right way. These placements measure a fresh start, so also test natural drift with uninterrupted memory. See [drill commands](../training/README.md#lane-centering-and-shoulder-recoveries).

## Road geometry and camera fine-tuning

The [matched vision trial](../training/README.md#compare-road-geometry-supervision-and-camera-fine-tuning) reused the 58 successful recoveries and five anchors. Each update sampled one anchor and five recoveries. This differs from the earlier recovery run, which used every episode at every step. The matched control is the best comparison for the auxiliary loss.

The geometry head sees the image embedding before the LSTM. It predicts signed displacement and heading relative to the route and curvature at 5, 15 and 30 metres. Fine-tuning changed 26 parameter tensors across the two final residual blocks. No earlier camera weights changed.

| First second on 11 reserved expert recoveries | Offset MAE | Heading MAE | Curvature MAE (1/m) | Steering direction matches |
|---|---:|---:|---:|---:|
| Always centered and straight | 1.901 m | 7.48° | 0.00275 | — |
| Control | — | — | — | 20/33 |
| Geometry, frozen cameras | 1.810 m | 7.37° | 0.00407 | 19/33 |
| Geometry, tuned cameras | 1.812 m | 7.39° | 0.00436 | 20/33 |

Direction counts use the 33 frames with expert lateral acceleration magnitude at least 0.5 m/s². Adjacent frames are correlated. The mostly straight road sample makes zero curvature a strong baseline. The heading and offset predictions barely improve on constant zero.

On 12 additional roads we moved the car from 0.75 m right to 0.75 m left while holding speed and heading fixed. The frozen model estimated a median 0.067 m change and the tuned model estimated 0.070 m. The tuned model detected the sign in 10 of 12 pairs. These first-frame measurements do not depend on previous observations. A useful next test would retain the spatial layout of camera features when predicting lateral position and balance the loss across offset ranges.

| Autonomous result | Control | Geometry | Geometry + camera tuning |
|---|---:|---:|---:|
| Successful recoveries | 0/16 | 0/16 | 0/16 |
| Recovery crashes | 7 | 8 | 4 |
| Median absolute offset at two seconds | 0.64 m | 0.51 m | 0.50 m |
| Median seconds before trigger on five familiar drives | 7.92 | 7.12 | 6.02 |
| Median seconds before trigger on five validation drives | 4.52 | 4.92 | 4.52 |

None of the 30 uninterrupted drives passed. Fewer recovery crashes did not translate into sustained centering. Keep the earlier driving checkpoint for comparison.

### Balanced wide-camera views and steering feedback

We rendered ten poses at each of twelve points per expert drive, with offsets on both sides and independently varied headings. These are geometry labels only. The exported driver uses its own wide-camera estimates to correct step-500 steering. Its recurrent policy still controls the pedals and produces the original blue preview. See the training README for commands.

| Camera readout | Training roads | Held-out offset MAE | Heading MAE | Median response to a 1.5 m shift |
|---|---:|---:|---:|---:|
| Global average | 36 | 0.73 m | 3.70° | 1.35 m |
| Spatial | 36 | 0.61 m | 2.17° | 1.42 m |
| Spatial | 96 | 0.45 m | 1.77° | 1.10 m |

The first two used the same 4,320 images. The spatial network has more parameters. The larger run used 11,520 views and more optimizer steps over the same 40 epochs. All three used the same 960 validation views and 12 paired shift tests. Even the global average version improved on the prior tuned model's 0.07 m response, so retaining layout alone cannot explain the gain.

In the first second of 11 expert recoveries, both spatial variants matched the expert's steering direction on 31 of 33 strong frames, up from 13 for step 500. Across all first-second frames, lateral acceleration MAE increased from 0.45 to 1.10 and 0.88 m/s² respectively. The 96-road model still had 1.64 m offset MAE here. Relative movement is easier to detect than absolute lane position on these starts.

| Driver | Recoveries | Drill crashes | Familiar seconds to trigger | Validation seconds to trigger |
|---|---:|---:|---:|---:|
| Step 500 | 0/16 | 3 | 17.12 | 6.92 |
| Global average | 0/16 | 3 | 4.12 | 4.12 |
| Spatial | 4/16 | 0 | 4.32 | 2.92 |
| Half correction | 1/16 | 0 | 5.12 | 3.02 |
| Heading only | 0/16 | 1 | 8.82 | 5.82 |
| Spatial, 96 roads | 4/16 | 0 | 9.92 | 8.52 |

Times are medians of five 40-second drives per group. No driver passed a full drive. The 96-road version delayed the first trigger on three validation drives and triggered earlier on every familiar drive. Crashes across ten drives fell from eight to six. The snowy seed 1 reached 40 seconds but still drifted 5.72 m from the route.

Median absolute offset after two seconds on the same 16 starts was 0.56 m for step 500, 1.30 m for spatial and 0.47 m for spatial trained on 96 roads. The smaller run recovered four times on seed 201 alone. The larger run recovered three times there and once on seed 202. Only two of its successes were among the 11 expert successes.

We also tried one placement per road on seeds 601–618. Sixteen were valid and matched across policies. Step 500, spatial and spatial trained on 96 roads recovered 0, 1 and 0 times with 4, 1 and 1 crashes respectively. Keep step 500 as the comparison driver. Next test whether training without horizontal reflection preserves cues about the intended travel lane. Measure absolute bias on centered starts alongside recovery and full drives.

### Lane following with a fresh image planner

We replaced the independent action and display outputs with a single three-second plan shared by the existing steering and speed controllers. The learner started from the ImageNet RegNetY-800MF backbone with fresh projection, LSTM and output weights. It sees two images and three vehicle measurements. The simulator still generates a lane for supervision, evaluation and the optional green overlay. The learner receives no destination or turn instructions.

The first run used 11 accepted ordinary drives and 18 successful recoveries. The previous across-road sampler placed one evaluation start 7 m off center. The learned driver recovered 0/12, the step-500 baseline 0/12 and the teacher plan through the new interface 12/12. The learned driver had two stationary finishes on the five qualifying 40-second drives. Its median first problem at 8.83 s did not mean it made useful progress.

For the repeat, we restricted across-road starts to 1.9–2.3 m with 2–6° inward or outward yaw. The teacher also demonstrated smaller displacements from 0.15–1.25 m. The feasibility check and recovery gate left 13 recoveries and 11 ordinary drives for 500 fresh updates. Four training recoveries were across the line. This small sample tests whether the pieces work together.

We evaluated six unseen generated worlds, three town and three country. The standard self-driving expert exceeded 1.25 m deviation in town 101, leaving five qualifying full-drive comparisons. Eleven of twelve placements could be set up on three other roads. Each comparison used matching poses. The baseline retained its usual navigation inputs. Training histories differ, so the comparison cannot establish the independent effect of PID tracking.

| Driver | Full drives passed | Median seconds to first problem | Recoveries | Stationary finishes |
|---|---:|---:|---:|---:|
| Step 500 | 0/5 | 5.32 | 0/11 | 0 |
| Fresh lane planner | 0/5 | 8.50 | 1/11 | 2 |
| Expert plan through the new controllers | 5/5 | 40.00 | 11/11 | 0 |

The one learned recovery began 0.78 m off center. No across-line recovery succeeded. The new model finished stationary in all three towns including the excluded drive. It completed no stop-and-resume events. In a separate 60-second check on town seed 1, the expert plan stopped for red and resumed through the new controllers. The learner never demonstrated that behavior. Town seed 1 is also a training scene. These runs use empty roads and cannot establish gap selection in traffic.

Keep this as an experimental planner. Before scaling up, inspect predicted stop distance, speed and acceleration at standstill and measure premature stops separately from legitimate red-light waits. A longer time before deviation while sitting still is not a lane-keeping improvement.

### A 60 m path at any speed

The distance variant changes the curvature labels from 0–3 seconds to 0–60 m, sampled every 2 m. It uses the same 24 accepted demonstrations, initialization seed and 500 updates. The velocity targets are unchanged. The viewer shows both paths over 60 m when the route has enough road left. The three-second forecast remains available by explicitly selecting planner.onnx.

On 1,200 expert frames from country seeds 101–103, the new line averaged 1.56 m lateral error at 30 m versus 2.61 m for a straight line. Where the reference was over 2 m to either side at 30 m, the new model got the side right on 575/583 frames. These frames are correlated. On the 943 frames where the earlier model reached 30 m, error increased from 1.18 to 1.29 m. For the 934 consecutive matched pairs the 95th percentile absolute change in signed error at 30 m fell from 0.78 to 0.63 m per tick. At 60 m the new prediction averaged 6.23 m error across all frames.

Neither variant passed a qualifying drive. Median seconds before first problem changed from 8.50 to 8.20, stationary finishes from two to three and recoveries from 1/11 to 0/11. The longer view is useful for diagnosis. It does not establish improved driving. Next compare learned curvature with expert speed and expert curvature with learned speed on identical roads, scoring both as assisted diagnostics.

### Matching one uninterrupted road

Country seed 102, 40 seconds from rest, no junctions or traffic. All models used the same 60 m curve format and controllers. Each fresh fit used 500 updates and the same initialization. Six disturbed drives added to the original demonstration gave the model practice correcting small offsets. The final run changed only the speed parameterization on those same seven lessons.

| Unassisted driver | Progress | Worst offset | Speed MAE | Road-wheel angle MAE |
|---|---:|---:|---:|---:|
| Previous multi-road model | 16.5 m | 0.08 m | 6.06 m/s | 0.397° |
| One demonstration | 273.0 m, crash at 22.97 s | 9.35 m | 0.94 m/s | 0.209° |
| Plus six disturbed drives | 489.4 m | 0.12 m | 1.20 m/s | 0.138° |
| Same seven drives, absolute speed | 525.1 m | 0.22 m | 0.34 m/s | 0.125° |
| Expert plan through PID | 538.8 m | 0.15 m | — | — |

Errors compare vehicle measurements at matching road stations sampled at 10 Hz over the portion reached. Check progress before interpreting errors. The assisted steering-only test with expert speed reduced worst offset from 5.42 m to 0.23 m after adding disturbances. With expert steering the absolute speed model covered 524.8 m.

With both controls learned, the absolute speed model reached the expert finish station in 40.87 s. Fixed delays of one and two 60 Hz frames gave 40.88 and 40.95 s. This is a memorization test on one road. It establishes neither performance in a new scene nor stability under variable inference latency.
