# Whole-drive practice in SpinOut

Historical experiment notes. Use the [current training recipe](../training/README.md) for a new run. Earlier scripts and instructions are available at commit `2ed6a19`.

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

The practice command runs the loop. For similar settings on this machine use the following command. It runs the equal-update control in every round and evaluates the baseline and last checkpoint on held-out scenes.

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

Keep rewind as the default. Test disturbances across multiple initializations and more generated scenes with unseen turns before promoting them. Reserve fresh evaluation seeds after tuning on this set. See the lesson options.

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

For a diagnostic comparison we froze checkpoint 28 and fitted only a forecast layer for 1,200 updates on five demonstrations. Across 12 synthetic recurrent ticks the exported commands, camera features and memory were identical to the original. The forecast estimates the planner target from the LSTM state. It does not reconstruct an internal trajectory used by the original policy. See preview controls and reproduction.

## Trajectory fine-tuning from checkpoint 28

The 500-update comparison used 11 accepted demonstrations from 12 requested scenes and five separate validation drives. On matching expert observations the two-second mean absolute lateral error fell from 1.117 to 0.746 m and speed error fell from 8.17 to 5.21 m/s. This measures forecasts along expert trajectories.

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

Keep the earlier checkpoint as the baseline. The next diagnostic should measure signed lateral and heading error predictions on held-out poses and whether the initial correction points the right way. These placements measure a fresh start, so also test natural drift with uninterrupted memory. See drill commands.

## Road geometry and camera fine-tuning

The matched vision trial reused the 58 successful recoveries and five anchors. Each update sampled one anchor and five recoveries. This differs from the earlier recovery run, which used every episode at every step. The matched control is the best comparison for the auxiliary loss.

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

### Ten roads and generalization

We kept the one-road model's architecture, ImageNet backbone, absolute speed prediction and two controllers. Each road provided one clean and six disturbed expert drives. Seed 707 was excluded because its clean teaching drive exceeded 1.25 m deviation despite passing the simpler PID reference run. We substituted seed 711 based on teacher performance and left the reserved roads unchanged. Training used 69 accepted episodes on 102, 701–706, 708, 709 and 711. One disturbed drive on 706 was rejected at 1.261 m.

All three checkpoints drove the same ten reserved country seeds (801–810) without assistance. The expert passed all ten. The original one-road model passed 1/10 on the revised training set and the 5,000-update model passed 8/10 with no crashes on those same roads. One failure occurred at 38.25 seconds on seed 701. On 706 the worst offset reached 1.301 m.

| Training | Reserved passes | Crashes | Median progress relative to expert | Median seconds to lane departure |
|---|---:|---:|---:|---:|
| One road, 500 updates | 0/10 | 8 | 28% | 11.05 |
| Ten roads, 500 updates | 0/10 | 9 | 36% | 11.18 |
| Ten roads, 5,000 updates | 0/10 | 8 | 34% | 11.50 |

The middle row matches the update count. The last row roughly matches exposure per road. They are snapshots of a single run. Small differences on ten roads are inconclusive. Road projection after a crash or departure makes distance a rough indicator.

We also evaluated all models on the first 20 seconds of identical expert observations per road. At 30 m ahead the final model averaged 0.22 m error on training roads and 1.51 m on reserved roads. The one-road model averaged 2.05 m on reserved roads. At one second ahead the final model's mean absolute speed error was 0.18 m/s on training roads and 2.26 m/s on reserved roads. Simply maintaining speed gave 1.28 m/s on those same reserved frames. These are prediction errors on correlated observations, separate from autonomous driving scores.

At the same 500-update budget, the ten-road snapshot passed 0/10 training roads. More updates helped reproduce those drives, while performance on unfamiliar roads remained poor. With the final checkpoint, supplying expert steering and keeping learned speed passed 8/10 reserved drives with no crashes. The two misses reached 62% and 79% of reference distance. Supplying expert speed and keeping learned steering passed 0/10 with six crashes. These assisted tests isolate the primary problem in lateral planning. The speed result still allows overspeed and does not establish accurate speed matching.

On seed 102 the original model passed four of six condition checks. It crashed in rain and left its lane late after the left offset. The final ten-road model passed the normal and alternate-car drives. It left the lane in rain and at dusk. After the 45 cm offsets it reached 18 cm and 13 cm error within two seconds, then exceeded the 1.25 m limit after 38.73 and 39.17 seconds of model control. These two drives start after a five-second warmup, so those late departures occurred beyond the 40-second training window.

Keep the one-road model for demonstrating seed 102. Before scaling further, test whether the visual network can predict a lane centerline through unfamiliar bends. Keep the same joint model and use expert speed as a diagnostic. Reserve new evaluation roads after tuning on this split.

### Teaching lane geometry and tuning the camera

Starting from the same ten-road checkpoint, each variant got 345 further updates on the same 69 whole drives in the same order. The control measures the effect of extra training. The lane targets teach the visual features to locate the center and both edges before the LSTM. Only the training loss sees those labels. Camera tuning updates the last RegNet block. All variants retain the joint planner and existing controllers.

| Variant | Path error at 30 m on 801–810 | Path error at 30 m on 911–920 | Median seconds to departure or end on 801–810 | Crashes on 801–810 |
|---|---:|---:|---:|---:|
| Original | 1.51 m | 1.43 m | 11.50 | 8 |
| Extra training | 1.48 m | 1.39 m | 11.45 | 9 |
| Lane targets | 1.41 m | 1.31 m | 12.87 | 8 |
| Camera tuning | 1.48 m | 1.39 m | 12.48 | 9 |
| Both | 1.40 m | 1.28 m | 13.67 | 8 |

Path error measures mean absolute lateral error on matching expert observations over the first 20 seconds. On the second set, both changes together beat extra training on nine of ten roads at 30 m. Lane targets alone captured most of the gain. One-second speed errors remained around 2.3–2.4 m/s.

Each autonomous model passed zero of ten drives on 801–810. The combined model delayed departure on seven roads compared with the original, with a median paired improvement of 0.68 seconds. On 911–920 all ten expert references were valid. The original, control and combined models each passed zero drives and crashed seven, seven and eight times respectively. Median times to departure or end were 11.38, 11.46 and 11.54 seconds. The apparent gain on the first set did not hold up.

With expert speed on 801–810 all five models still passed zero drives. The combined model reached a median 12.43 seconds with seven crashes, compared with 11.81 seconds and six crashes for the original. Keep the preview unchanged. Next, compare a loss on the actual path followed by PID against the current curvature loss, then test expert corrections from model-induced drift on training roads. Use new seeds for confirmation.

### Testing individual steering signals

The ten-road baseline has 27,600 labeled frames. Only 59 target offsets reach 45 cm, none reach 1 m, and only 22 target headings reach 4°. These are errors relative to the expert's current driving line. When the planner draws a merge starting under a displaced car, it can put most of the correction into future curvature. The offset alone then says little about the distance back to lane center.

On four empty roads (102, 702, 801, 802) the existing controllers recovered from all 24 placements with the exact distance-indexed expert plan. They also recovered from all 24 when given the lane's actual offset, heading and curvature with the expert speed and bank. These privileged checks establish feasibility at 8 m/s. They do not establish that tracking the lane directly is comfortable at higher speeds.

#### What a single camera observation contributes

We rendered paired shifts and rotations at 20 moments per road. Speed, steering, yaw rate, lighting and prior history stayed fixed within a pair. The virtual camera moves with the vehicle's local axes and does not resettle the suspension. Each pair is a perception diagnostic. Scores from actual car placements are separate. On the five evaluation roads (801–805), integrated lane geometry from the teacher agreed with independently projected road points to 0.004 m mean absolute error at 30 m on the nine standard views per moment.

| History available to baseline at 10 Hz | 30 m path error on unchanged view | Response to ±1 m camera shifts |
|---|---:|---:|
| None | 2.76 m | 7.2% |
| Up to 0.5 s | 1.96 m | 5.5% |
| Up to 1 s | 1.68 m | 5.0% |
| Up to 3 s | 1.54 m | 4.6% |
| All available (1–20 s) | 1.50 m | 4.5% |
| All, with steering and yaw rate zeroed | 1.74 m | 4.6% |

Response is the mean difference in predicted offset divided by the 2 m separation. This measures immediate sensitivity to a sudden change. It says nothing about how many frames recovery takes. History helped anticipate bends. We zeroed two sensors at inference only. A retrained model could behave differently. Keep the joint recurrent model for now.

Linear readouts trained on the same nine views at 100 locations across 102 and 701–704 gave offset errors of 0.34 m for the narrow camera, 0.23 m for wide and 0.25 m for both at the penultimate RegNet stage. At the final stage the two cameras together gave 0.29 m. The trained planner's compressed 128 features gave 0.38 m. The baseline output with no history gave 0.52 m. A readout can recover more of the signal than the planner uses. No change to camera resolution is justified from these tests alone.

#### Small image-only lateral experiments

With 15 views per moment including ±3.25 m shifts, each small network trained on 1,500 images from 100 distinct moments for 500 updates. The standard nine views on the five evaluation roads determine offset error. All use the existing wide camera. Ground sampling projects the image onto an approximate flat road using nominal camera calibration. Contrast keeps positive horizontal brightness differences. The spatial model scores 32 lateral positions for the lane center and its tangent. The other models directly regress offset, heading and curvature.

| Input and loss | Offset error | Response to ±1 m |
|---|---:|---:|
| Wide crop | 0.42 m | 83% |
| Wide crop + path loss | 0.54 m | 94% |
| Wide crop + contrast | 0.35 m | 79% |
| Ground sampling | 0.38 m | 76% |
| Ground sampling + path loss | 0.50 m | 75% |
| Ground sampling + contrast | 0.24 m | 77% |
| Ground sampling + contrast + path loss | 0.30 m | 71% |
| Spatial, ground sampling | 0.31 m | 90% |
| Spatial, ground sampling + contrast | 0.18 m | 97% |
| Same spatial model, training views spread over 40 s | 0.17 m | 97% |

The added path loss penalized integrated lateral position at 4, 12, 20, 28, 36 and 44 m. It worsened immediate offset error in each matched pair. This is one weighting on a small single-frame network. It does not rule out directly predicting positions. The spread trial used the same sample count and training budget, moving from one-second to two-second spacing. Evaluation stayed fixed.

On the same 995 consecutive pairs of unshifted expert frames, the baseline's 95th percentile absolute change per 100 ms was 0.026 m in offset and 0.28° in heading. The direct ground model with contrast gave 0.31 m and 1.39°. Its spatial counterpart gave 0.29 m and 3.76°. Spreading the views gave 0.28 m and 3.01°. These changes include real movement. They flag a stability problem to investigate, especially when estimating heading from individual frames. A predictor that ignores motion can also look smooth.

#### Live driving

All exported candidates use the baseline recurrent plan, including speed, bank and curvature, with a new camera branch providing either lane offset or both offset and heading. The original PID controllers are unchanged. All use the same 10 Hz plan updates. No labels are supplied at inference.

The recovery test starts after 6 seconds of expert driving with controller memory reset, parallel to the lane at 8 m/s. Success requires all of the final second of an eight-second drive within 40 cm and 5°, forward speed over 1 m/s, no early exit and no violations. Small tests use ±45 cm and ±1 m. The full shifts use lane widths of 2.91–3.49 m. All four right shifts and the −1 m shift on 802 failed the paving clearance check and are included only as empty-road stress tests. No recovery scores here measure a continuous moving shove with retained memory.

Full drives are 40 seconds, unassisted from the normal start. Familiar roads are 102 and 702. Evaluation roads are 801–805. Two of those evaluation roads, 801 and 802, are also used in recovery tests. These repeated comparisons are exploratory.

| Image branch | Familiar passes | Evaluation passes | Evaluation crashes | Small recoveries | Full left | Full right |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2/2 | 0/5 | 4 | 12/16 | 0/4 | 0/4 |
| Direct offset and heading | 1/2 | 2/5 | 1 | 10/16 | 2/4 | 2/4 |
| Spatial offset | 0/2 | 1/5 | 1 | 8/16 | 0/4 | 0/4 |
| Spatial offset and heading | 0/2 | 0/5 | 0 | 9/16 | 2/4 | 1/4 |
| Spatial offset, spread | 2/2 | 1/5 | 2 | 11/16 | 0/4 | 1/4 |
| Spatial offset and heading, spread | 2/2 | 3/5 | 1 | 9/16 | 2/4 | 2/4 |

The last row passed every recovery on the two familiar roads (12/12, baseline 8/12) and only 1/12 on the two evaluation roads (baseline 4/12). All four full-width successes were on familiar roads. On 702 the baseline already held small recoveries within 7 cm over the last second. The candidate approached the 40 cm limit. On 801 it sometimes finished near center but exceeded that limit during the final second in all six tests. Both consistent centering and recovery need to be checked.

The direct model passed 801 and 804 but crashed on all three additional roads (951–953). The baseline crashed on 951 and 953 and left the terrain on 952. All three expert drives passed. The spread spatial model passed 801, 804 and 805 and reached 27.25 and 31.72 seconds before exceeding the limit on 802 and 803. The first five evaluation roads have been used repeatedly for selecting models.

#### Confirmation and training coverage

The five-road spatial model trained across 40 s passed none of 806–810 or 951–953. Its median time to departure on 951–953 fell to 4.28 s from the baseline's 9.10 s. On the original ten training roads it passed 4/10, down from 8/10. Both passed four of the first five. The replacement camera branch saw no examples from 705, 706, 708, 709 or 711, and failed all five despite the recurrent planner having previously seen them. Keep the original checkpoint for comparison.

A fixed-budget control gave the same branch 10 moments from each of the ten training roads instead of 20 moments from each of five roads. Each used 1,500 views and 500 optimizer updates. This trades within-road coverage for more roads. It cannot isolate diversity independently of spacing. On the original evaluation images, offset error increased from 0.166 m to 0.254 m and response to ±1 m fell from 97% to 89%.

| Joint model | Original train | Reserved 801–810 | Additional 951–953 | Recovery on 102, 702 | Recovery on 801, 802 |
|---|---:|---:|---:|---:|---:|
| Baseline | 8/10 | 0/10 | 0/3 | 8/12 | 4/12 |
| Spatial pose, five roads | 4/10 | 3/10 | 0/3 | 12/12 | 1/12 |
| Spatial pose, ten roads | 3/10 | 2/10 | 1/3 | 10/12 | 0/12 |

The ten-road variant passed 804, 805 and 952. It stayed within 0.56 m on 806 but made only 61% of reference progress. On 951 and 953 it exceeded the lane limit before five seconds and crashed. The two spatial variants each passed all four full-width shifts on familiar roads and none of the four on unfamiliar roads. The original baseline passed no full-width shifts. These tests share seeds across variants and represent one training initialization. The new camera branch is a separately trained experiment attached to an existing joint model. Changing it also changes the images and vehicle states the recurrent model sees once driving.

Keep the baseline. The next small comparison should train lane-relative pose on consecutive real recovery frames with the expert scoring the actual car state. Keep the recurrent speed and bend prediction and test a shared temporal pose readout against the single-frame branch. Measure the error in predicted frame-to-frame change against actual motion so that ignoring a displacement cannot earn a good score. Require familiar driving and small recovery to hold up, then check both directions of full-width recovery on new roads before increasing the run size.

### Learning from motion and expert returns

The strongest diagnostic was substituting **only true lane offset and heading** in the ten-road model. We left the model in charge of curvature, speed, bank, braking and all other plan outputs. On 801–810 it passed 7/10 with no crashes. Only 802 exceeded 1.25 m. Seeds 806 and 810 covered 62.5% and 78.2% of reference distance. The baseline passed 0/10 and crashed eight times. This is a privileged diagnostic. The student never gets those measurements.

All experiments below use the original ten training roads and the original joint LSTM planner. The camera branch starts at `ground-contrast-spatial-spread-ten`. We froze the baseline and varied only the predictions of offset and heading. Changes to steering still affect what the car sees next, so predicted speed and curvature can differ between runs.

- **Examples.** We kept ten clean 40 s expert drives and 37 complete 8 s expert returns. Each return starts with empty memory at ±0.32 or ±0.95 lane width, up to 3° heading error and 7–10 m/s. We included empty shoulder starts and rejected failed returns. Validation used five clean drives and 16 accepted returns on 801–805. No drive crosses a reset. There are fewer returns than planned because a crash also prevents later placements in that scene.
- **Pushes.** Ten extra 40 s expert drives each included seven steering biases lasting 0.7–1.2 s. They produced maximum offsets of 0.40–0.51 m. The steering bias was applied only to the simulator. Every training label was the lane-relative pose of the car at observation time.
- **Student visits.** An alternative ten drives used the first motion correction model. The expert took over above 65 cm or 4.5° for at least two seconds and drove the last three seconds. The student kept updating memory. The teacher controlled 874 of 4,000 decisions including the mandatory finish. All ten finished with assistance. This was one round of data aggregation. Its success criterion is separate from unassisted evaluation.

#### Fusion versus direct visual learning

The 16-unit GRU took the baseline's predicted pose, curvature at 0/8/16 m, the spatial camera's predicted pose, and measured speed, steering angle and yaw rate. We compared resetting this extra memory each frame with retaining it for the full drive. The original LSTM always kept its history. The motion objective adds the error in change between consecutive predictions versus the actual change. The bounded variant learns how to interpolate between the two pose estimates.

On the same 16 held-out expert returns, mean absolute offset error was 57 cm for the original planner, 28 cm for the camera, 27 cm for frame-wise fusion, 15 cm for recurrent fusion and 16 cm for recurrent fusion with motion supervision. All three fusion trials used 500 updates. The motion variant reduced heading change error to 0.13° per tick but passed only 2/24 unassisted recovery tests. Recurrent fusion without the motion loss passed 3/24. Low error on expert observations did not establish that the model could steer back.

We then trained the camera branch directly for 300 updates. Each update uses an entire return or drive, alternating lengths. We kept batch normalization statistics fixed. All three variants used the same initialization, shuffle seed, existing lane position distributions and direct pose loss. The last two also supervised changes over time. No new recurrent state is needed for this approach.

| Camera training | Clean offset MAE | Clean heading MAE | Offset change MAE per tick | Heading change MAE per tick | Recovery offset MAE |
|---|---:|---:|---:|---:|---:|
| Previous spatial camera | 19.4 cm | 1.55° | 17.0 cm | 1.30° | 27.9 cm |
| Expert pushes, pose | 11.0 cm | 0.82° | 8.4 cm | 0.52° | 17.8 cm |
| Expert pushes, pose and motion | 9.5 cm | 0.68° | 6.8 cm | 0.35° | 17.0 cm |
| Student visits, pose and motion | 9.6 cm | 0.67° | 6.7 cm | 0.34° | 17.3 cm |

Change errors here compare against actual motion. The earlier stability check measured raw changes. These numbers use correlated frames on five repeatedly evaluated roads and a single training seed.

#### Unassisted screening

Each model drove the same 40 s from a normal start. The five evaluation roads here are 801–805. They overlap the validation set and were used to choose which model to check more broadly.

| Model | Familiar passes (102, 702) | Evaluation passes | Evaluation crashes |
|---|---:|---:|---:|
| Original planner | 2/2 | 0/5 | 4 |
| Frame-wise fusion | 0/2 | 0/5 | 4 |
| Recurrent fusion | 1/2 | 0/5 | 4 |
| Recurrent fusion with motion loss | 0/2 | 0/5 | 4 |
| Same with pushes | 1/2 | 0/5 | 3 |
| Bounded fusion with pushes | 2/2 | 0/5 | 5 |
| Recurrent fusion with student visits | 2/2 | 0/5 | 4 |
| Bounded fusion with student visits | 2/2 | 0/5 | 4 |
| Camera trained on pushes, pose | 1/2 | 2/5 | 1 |
| Camera trained on pushes, pose and motion | 1/2 | 3/5 | 0 |
| Camera trained on student visits, pose and motion | 1/2 | 1/5 | 2 |

The camera trained on pushes and motion passed 11/12 placements on 102 and 702 and 5/12 on 801 and 802. The baseline passed 8/12 and 4/12 respectively. Full-width returns improved from 0/8 to 4/8. Three of those four successes were on familiar roads. One rightward shoulder start on 801 still crashed.

The separate moving test kept history while adding a one-second steering bias at six seconds. We used the same command bias in both directions on each of the four placement roads. Actual peak displacement varies with the controller. Both models finished within the final-second recovery limits on 5/8 drives. The baseline passed four familiar and one unfamiliar drive. The candidate passed three familiar and two unfamiliar drives. These pulses did not guarantee a full lane of displacement.

#### Broader comparison

| Model | Training roads | Reserved roads | Additional roads | Placements | Moving nudges |
|---|---:|---:|---:|---:|---:|
| Original planner | 8/10 | 0/10 | 0/3 | 12/24 | 5/8 |
| Prior ten-road spatial camera | 3/10 | 2/10 | 1/3 | 10/24 | Untested |
| Camera trained on pushes with motion loss | 6/10 | 3/10 | 1/3 | 16/24 | 5/8 |

The new camera passed 801, 802, 805 and 952. It passed none of 806–810. It ran out of terrain on 807 and 809, and crashed on 808, 810, 951 and 953. The additional roads have appeared in earlier comparisons. The result supports keeping the direct visual training experiment, with the original preview unchanged. Before expanding the training budget, measure pose error during unassisted approaches to the first failing bend and compare against the same locations on clean expert drives. Prioritize a stable return from developing drift and retain the moving test as a separate regression check.

### Two cameras predicting lane geometry directly

We kept the original narrow and wide images at 512 × 192. Both views share the existing frozen RegNet. A new readout uses its 12 × 32 spatial features from each view. There is no top-down sampling in the new model. It predicts the lane center and both boundaries in metres relative to the car at 11 distances along the road, plus current offset and heading. The fitted blue path uses the center, offset and heading to estimate a smooth curvature profile. The white boundaries provide visual checks and training targets. Speed, acceleration, bank and the controllers are unchanged.

Each of ten training roads supplied 400 paired frames at 10 Hz during an expert drive with steering biases, plus 200 independent displaced camera pairs. These shifts were up to 1.5 m and ±8° with a quarter of the shifts at ±3.25 m. Camera shifts never enter sequential training. Starting a full lane away remains ambiguous without a previous view or a target lane. All tests used empty country roads in daylight.

We compared single-frame lateral perception, a GRU trained on the ten whole drives and a GRU trained on alternating batches of those drives and 37 accepted expert returns. All models retain the original speed planner's LSTM. These comparisons include changes to the training data and the lateral fit, so improved driving cannot be attributed to the camera choice alone.

#### Prediction on matching observations

Average absolute errors on 400 consecutive expert frames per road with steering disturbances. The table measures the plan actually given to the PID after fitting. The previous checkpoint is `ground-contrast-spatial-motion-tuned-pose`. Inference gets camera pixels, measured vehicle motion and memory. The scorer alone uses the lane labels.

| Roads | Model | Offset | Heading | Center at 10 m | Center at 30 m |
|---|---|---:|---:|---:|---:|
| 801–805 | Previous | 10.0 cm | 0.83° | 0.20 m | 1.59 m |
| 801–805 | Frame | 13.3 cm | 1.37° | 0.15 m | 0.84 m |
| 801–805 | Returns | 11.2 cm | 0.75° | 0.15 m | 0.83 m |
| 806–810 | Previous | 51.7 cm | 1.53° | 0.58 m | 1.70 m |
| 806–810 | Frame | 19.9 cm | 1.31° | 0.21 m | 0.97 m |
| 806–810 | Returns | 19.0 cm | 0.71° | 0.21 m | 0.95 m |

On 806–810 the raw lane reader averaged 23 cm of boundary error at 10 m and 95 cm at 30 m. Its center error at 30 m rose from 0.95 m with both images synchronized to 1.70 m when the narrow view was shifted by 20 seconds and 2.40 m when the wide view was shifted. Both cameras influence the output. A fair comparison against one camera would require retraining. The predicted absolute errors are uncalibrated and unused by the controller.

#### Driving and recovery

Same road geometry and scoring as the previous motion experiment. Each unassisted drive lasts 40 seconds. Passing requires staying within 1.25 m, covering at least 80% of expert distance, no violations or premature termination, and less than four seconds stationary at the end. The first screen uses 102, 702 and 801–805. Only the frame and returns variants went on to the full 23 roads and reset placements.

| Model | First screen | Training roads | 801–810 | 951–953 | Crashes across 23 | Placements | Full-width subset | Moving nudges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 4/7 | 6/10 | 3/10 | 1/3 | 5 | 16/24 | 4/8 | 5/8 |
| Frame | 7/7 | 10/10 | 7/10 | 2/3 | 0 | 14/24 | 5/8 | 5/8 |
| History | 7/7 | — | — | — | — | — | — | 6/8 |
| Returns | 7/7 | 10/10 | 8/10 | 1/3 | 0 | 18/24 | 6/8 | 6/8 |

Keep `perception-returns.onnx` as the next experimental checkpoint. It passed 19/23 with two speed failures on 806 and 810 and excessive lateral error on 951 and 953. It passed all placements on 102, 702 and 802. On 801 every placement finished 0.40–0.49 m off center and missed the final-second criterion. The six full-width successes include three shoulder starts in empty scenes. All results are exploratory with one training initialization and previously seen evaluation seeds.

In a separate replay of steering input from road 801 at 51.4–52.58 seconds, the previous checkpoint crashed near 57 seconds. Frame and returns ran through 62 seconds. Their peak absolute offsets after the input began were 1.80 and 1.04 m and their final errors were 0.48 and 0.27 m. These runs used a one-physics-tick delay and started from scene reset, so the cars reached the disturbance with different states. Watch mode has variable inference latency.

The next evaluation should freeze the checkpoint and score fresh roads before more tuning. Measure persistent signed lane bias separately from jitter, compare opposite lateral placements at the same station, and track speed shortfalls independently.

### Temporal consistency of predicted lanes

The baseline is `perception-returns.onnx`. It has memory for pose, but predicts all 33 lane samples independently at each tick. We measured changes in the **error** of the actual blue path and the white lane boundaries at the same estimated road location. Each comparison uses the previous sample at distance plus estimated travel since capture. This accounts for the expected movement in the labels. There is no comparison across resets or independent camera shifts. The previous labels are interpolated, so the measurement is approximate on sharp bends.

Two reader continuations used the same 100 whole-scene updates with frozen normalization. One included an additional loss on changes in the lane errors. A separate experiment learned how to weight five observations at each station after projecting them into the current vehicle frame using speed and yaw. We compared this with equal weights, a plain average in car coordinates, and averaging shape after removing each observation's local tangent. The shape variant adds back the latest GRU offset and heading. The last variant uses the existing trained weights and fixed arithmetic. No new labels reach the controller.

#### Same observations, roads 806–810

Mean absolute errors in centimeters, averaged over five roads. Each road contains 400 paired frames from a continuous drive. The 95th percentile is computed per road before averaging.

| Method | Path error at 30 m | Jump at 10 m | Jump at 30 m | 95th percentile jump at 30 m | Edge jump at 30 m |
|---|---:|---:|---:|---:|---:|
| Recovery checkpoint | 95.3 | 10.5 | 36.6 | 95.4 | 37.3 |
| Extra training | 95.7 | 10.5 | 37.2 | 97.2 | 37.8 |
| Extra training with consistency loss | 93.0 | 10.1 | 35.7 | 94.4 | 36.3 |
| Plain average | 91.9 | 4.9 | 15.1 | 40.7 | 15.2 |
| Motion projection | 109.0 | 5.7 | 16.2 | 43.3 | 16.6 |
| Motion projection with learned weights | 106.0 | 5.6 | 15.3 | 41.1 | 15.4 |
| Average shape with latest pose | 91.2 | 5.7 | 15.6 | 41.7 | 15.6 |

The shape method reduced the mean path jump at 30 m from 33.4 to 14.1 cm on 801–805, with a small reduction in absolute path error from 82.9 to 81.5 cm. At 30 m the plain average was slightly steadier. Its peak displacement averaged 54 cm across eight moving nudges, compared with 47 cm for both the previous checkpoint and the shape method. The consistency loss alone changed little and the learned motion projection increased path error. Those results argue against scaling either training method yet.

#### Unassisted comparison

| Model | Initial seven roads | Fresh 1201–1208 | Moving nudges | Reset placements |
|---|---:|---:|---:|---:|
| Recovery checkpoint | 7/7 | 5/8 | 6/8 | 18/24 |
| Motion projection with learned weights | 6/7 | 3/8 | 5/8 | — |
| Plain average | 7/7 | 4/8 | 6/8 | — |
| Average shape with latest pose | 7/7 | 5/8 | 6/8 | 18/24 |

The shape checkpoint `perception-pose.onnx` and the previous checkpoint had identical passing cases. Both missed 1201 on lateral error, 1204 and 1205 on insufficient progress, and all six placements and both nudges on 801. Both passed six of eight full-width placements. The shape method reduced mean absolute offset on the seven-road screen from 19.5 to 18.3 cm and on the eight new roads from 32.3 to 31.9 cm. The experiments are small and share a single base model.

In the separate 801 steering replay with a one-tick delay the shape method peaked at 1.42 m after the shove and finished at 0.33 m, compared with 1.04 m and 0.27 m previously. Each drive began at scene reset and the cars arrived at the intervention in slightly different states. Keep the new model for comparing line stability and retain the previous checkpoint as the recovery baseline. Next, measure signed lane bias on approaches from both sides before scaling. A consistent error can persist even with very steady predictions.

### One-hour dual-camera run on procedural country roads

Run `training/runs/hour-01` continued the spatial reader from the ten-road frame checkpoint. The backbone, recovery GRU, five-frame shape average, speed LSTM and PIDs stayed fixed. Five simulators generated empty lane-following scenes. We accepted **444 new training roads**, held out 15 for checkpoint selection and reserved another 15 for the final test. All 474 accepted route hashes were distinct. One incomplete training drive was replaced.

Training included **266,400 pairs of camera images**. Each 40-second drive supplied 400 chronological observations with steering pushes and 200 independently displaced views. The latter provided supervised geometry labels, with no synthetic jumps in the GRU history. Lane widths ranged from 2.80 to 3.76 m. The training set included 80 rainy scenes and 124 with the second car, with varied daylight and terrain. This experiment measures lane following on a single road family. It does not assess intersections, traffic or stop decisions.

The loss combines robust offset, heading and distance-scaled lane center and edge errors. We ranked checkpoints by the mean across the same 15 validation roads. The training column uses ten fixed training roads. The driving score requires a clean finish, at most 1.25 m deviation, at least 80% of expert progress and no prolonged stall at the end.

| Checkpoint | New roads | Full replays | Train loss | Validation loss | Validation drives | Mean drift during those drives |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0.4241 | 0.4684 | 9/15 | 42.0 cm |
| 3 | 50 | 0 | 0.2206 | 0.3295 | 12/15 | 26.9 cm |
| 4 | 100 | 0 | 0.1740 | 0.2687 | 12/15 | 19.5 cm |
| 6 | 200 | 0 | 0.1653 | 0.1774 | 13/15 | 16.6 cm |
| 9 | 350 | 0 | 0.1455 | 0.1757 | 13/15 | 15.7 cm |
| 10 | 400 | 0 | 0.1490 | 0.1485 | 13/15 | 13.5 cm |
| 11 | 444 | 0 | 0.1434 | 0.1562 | — | — |
| 12 | 444 | 1 | 0.0978 | 0.1049 | 13/15 | 11.7 cm |
| 13 | 444 | 2 | 0.0860 | 0.1112 | — | — |
| 14 | 444 | 3 | 0.0841 | 0.1137 | — | — |
| **15** | 444 | 3 + partial | 0.0711 | **0.0959** | 13/15 | 10.7 cm |

The first complete replay at the lower learning rate improved validation loss. Validation loss rose on the next two replays while training loss continued to fall. Reducing the rate from 0.0001 to 0.000035 for a partial fourth replay produced the lowest validation loss at 25,728 optimizer steps. Learning rate and replay coverage changed together, so this run cannot isolate their effects.

**Recovery varies by road.** On 60 validation starts (both directions at one meter and one lane), the original passed 36, checkpoint 6 passed 48 and checkpoint 12 passed 57. The set includes 29 placements flagged by the simulator. On the 31 unflagged placements the scores were 22, 27 and 31 respectively. Each model crashed once after the full-lane shove to the right on 41007. On the four older roads, checkpoint 10 passed all 24 placements and all eight moving nudges. Checkpoint 12 passed 18 and seven. All six placement failures were on 801, where the worst offset during the last second was 40.5–44.8 cm against the 40 cm cutoff. Replaying the same steering input on 801 with a one-tick delay gave peaks of 1.42 m originally, 0.98 m at checkpoint 10 and 1.44 m at checkpoint 12.

**The remaining driving failures need a speed check.** Checkpoints 6, 9, 10, 12 and 15 all crashed on snowy 41006 and covered too little ground on rainy 41007. For checkpoints 6 and 12, expert speed with learned steering passed both roads. Expert steering with learned speed failed both. At checkpoint 12, the peak error on 41006 went from 2.26 m to 0.17 m with expert speed. These are assisted diagnostic runs only. Next, test a better speed plan on the same roads with lateral weights held fixed. Track speed overshoot and undershoot as well as progress, since driving far beyond the expert distance currently passes the progress gate.

#### Frozen checkpoint 15 on 15 separate test roads

We selected the checkpoint before opening test results. Each road contributes equally. The perception scores compare the same expert camera sequences. The unassisted scores come from fresh resets with the exported policy controlling the car.

| Metric | Original | Checkpoint 15 |
|---|---:|---:|
| Perception loss | 0.4817 | 0.1125 |
| Displaced view offset error | 54.2 cm | 12.9 cm |
| Path error at 10 m | 29.4 cm | 7.0 cm |
| Path error at 30 m | 117.2 cm | 41.4 cm |
| Edge error at 30 m | 117.5 cm | 40.4 cm |
| Path jitter at 10 m per 100 ms | 6.06 cm | 2.37 cm |
| Path jitter at 30 m per 100 ms | 16.67 cm | 8.28 cm |
| Autonomous mean absolute drift | 45.5 cm | 11.1 cm |
| Autonomous passes | 5/15 | 12/15 |
| Autonomous crashes | 1 | 0 |

The loss improved on every test road. The worst lateral excursion in the new test drives was 0.778 m. Failures on 51002, 51011 and 51012 covered 79.4%, 73.0% and 62.8% of expert distance respectively. Three passes covered over 140%, including 207.7% on 51003. The score does not establish good speed control. Treat all of these roads as previously evaluated in subsequent experiments.

Checkpoint 15 passed all 24 familiar placements and eight moving nudges. The separate 801 steering replay peaked at 1.14 m and finished at 0.36 m. See `training/runs/hour-01/report.html` for the loss curves and `gallery.html` for matching expert-driven frames. The gallery compares checkpoints 0, 4 and 15 at the same timestamps on validation roads 41006, 41007 and 41000. Each comparison checks the cumulative hash of the camera and sensor inputs. The exported file is `training/runs/signals/perception-hour-01-015.onnx`.

On the wider validation recovery test, checkpoint 15 passed **58/60**, including 29/30 full-lane starts and all 31 unflagged starts. Both failures were on 41007. The one-meter placement failed to recenter in time and the full-lane placement on the right crashed. In the separate speed diagnostic, checkpoint 15 passed both 41006 and 41007 with expert speed, with peak errors of 0.161 and 0.394 m respectively. Both failed with expert steering and learned speed.

## Speed and stopping from checkpoint 15

The first [speed experiment](../training/README.md#experiment-with-speed-and-stopping) froze checkpoint 15 and added one 64-unit GRU to the same ONNX driver. A replay of 12 consecutive town frames matched the original ONNX within 0.000016 across all outputs. The original camera pair, lane reader, recurrent lane state, curvature, bank and PID controllers stay in place. A different speed plan can still change steering because the controller samples the curve at distances calculated from predicted speed.

The expert drove 40 seconds on each country road and 60 seconds in each town. Country seeds were 61000–61015 and 61500–61503, town seeds 62000–62015 and 62500–62503. The first range of each is for training, the second for validation. Two expert runs ended off terrain (61008 and 61503), leaving **31 training and seven validation drives**. The expert supplied a three-second speed and acceleration preview, known sign or light state and distance to its intended stop. The driver saw no planner, speed limit, signal state or stop location. Its inputs were the two cameras and measured speed, steering angle and yaw rate. There were no other road users.

| Model | Speed error, m/s | Acceleration error, m/s² | Original country passes | Country crashes | Town passes | Town crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 15 | 4.65 | 0.99 | 13/15 | 1 | 0/4 | 4 |
| Joint GRU | 1.23 | 0.75 | 7/15 | 0 | 0/4 | 0 |
| Visual controls | 0.95 | 0.59 | 11/15 | 0 | 0/4 | 2 |
| Visual controls with speed variation | 1.52 | 0.68 | 13/15 | 0 | 0/4 | 3 |

Errors average absolute deviations over all 31 forecast samples on the seven **expert-driven** validation roads. Passes and crashes come from separate model-driven runs. For the original 15 country validation roads the historical score allows excessive speed. Three checkpoint 15 drives and one speed-variation drive exceeded 120% of expert distance. On 41008 the latter still covered 236%. On the three new country validation roads the models passed 3, 2, 2 and 3 respectively with an upper bound of 120%.

On the separate 15 country test roads (51000–51014), the speed-variation version passed **13/15** against checkpoint 15's **12/15**. Both had zero crashes. Counting progress above 120% as a failure too gives **10/15** against **9/15**. Mean absolute deviation from expert progress fell from 25.7% to 19.7%, but the fastest run still covered 176% of the expert distance. These roads have been evaluated before. The one additional pass is promising, with too little evidence to replace the reference.

The joint model learned all outputs from recurrent state. The visual version moved the control classifier and distance estimate to pooled camera features, added dropout and got more updates. That comparison changes several things together. The final version only added a speed bias per training drive, drawn with a standard deviation of 4 m/s. We adjusted the earlier model's relative speed feature to preserve its absolute forecast and left the expert target fixed. The bias is a sensitivity experiment. It does not simulate the changes in the pictures caused by actually driving faster.

- **Copying speed** was a plausible shortcut. With the same camera frames, increasing the speed input by 4 m/s shifted the mean three-second forecast by 2.46 m/s in the visual model and 0.18 m/s after varying training speeds.
- **Stopping** remained unreliable. The joint model reached only four signs, stopped near three and crossed after stopping only once. It also crossed a red after waiting. The speed-variation model ran seven signs and two red lights. Stops in this experiment were sampled at 10 Hz. The script now records the first stop and time below 0.5 m/s at physics rate. The simulator judges violations separately.
- **Recognition** needs a direct check. On the visual model's auxiliary classifier, only 38 of 359 expert-known red frames and zero of 109 green frames were classified correctly. These are correlated frames from four drives. A control the expert remembers may already be out of frame. The visual classifier had no memory, and the recurrent stop decision could still use speed.
- **Town steering** failed even with expert speed. All four drives exceeded 1.25 m of lateral error, with peaks of 3.59–5.39 m and two crashes. The fully expert drives stayed within 0.11 m. The frozen country reader needs separate intersection practice before town results can isolate speed control.

Keep checkpoint 15 as the reference. The next controlled comparison should use expert steering to score stopping, and pair the same approaches at different actual speeds and signal phases. Check visible control recognition separately from remembering a previously seen control. Train the lane reader through straight intersections and verify it with expert speed before combining the changes.

## Intersection perception

The [intersection recipe](../training/README.md#intersection-perception-and-repeatable-approaches) starts from the country driver. Run `junction-01` used checkpoint 15. We kept the image encoder, speed network and PID controller fixed. The lane reader trained on 28 empty, straight-through town routes and four country routes, with extra camera poses shifted up to 2 m and rotated up to 7°. Five other towns determined the training duration. On six separate towns, 508 original and shifted views within 10 m before to 35 m after a controlled crossing gave mean absolute lane centre error at 10 m of **0.60 m before and 0.10 m after** tuning.

We repeated the four town drives from the speed experiment (62500–62503). With expert speed, the car had to stay within 1.25 m of its lane centre. Country scores use the original 15 validation roads and original pass rule.

| Lane reader | Town steering passes | Peak town error | Country passes | Country mean drift |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 15 | 0/4 | 5.39 m | 13/15 | 0.107 m |
| Tuned | 4/4 | 0.38 m | 12/15 | 0.208 m |
| 60% tuned weights, 40% original | 4/4 | 0.36 m | 13/15 | 0.133 m |

The blend is a preview candidate chosen using these results. Each version crashed once on country validation. Four blended drives exceeded 120% of expert progress, up from three. With the original learned speed, checkpoint 15 crashed in all four towns. Both updated versions avoided crashes but each **ran nine stop signs and one red light** across the four drives. Keep checkpoint 15 as the reference.

### What the cameras see

We trained two detectors on matched images, including the same poses rendered under different light phases. Both got the wide camera. One also got the 96 rows above the usual narrow crop. We chose detection thresholds on validation roads. The game's jump feature supplied 556 views across 16 additional towns (74000–74015), with approaches at 60, 40, 25 and 12 m where space allowed. Views from one approach are correlated. A correct detection requires the right class and a location within 8 pixels in a camera that can see the target.

| Narrow view | Correct light colour and position (264) | Correct stop sign (127) | False detection (165 negatives) | Stop line recall | Distance error on located lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cropped | 11.4% | 77.2% | 5.5% | 36.8% | 10.88 m |
| Full | 68.2% | 69.3% | 10.9% | 36.6% | 10.71 m |

The added sky area helped with high lights. Sign recognition regressed and the line distance is too unreliable for braking. The HUD displays these estimates. The driver receives no object labels, light phases or jump targets as inputs.

Next, repeat each approach at several actual speeds with the same light phase. Check the distance labels against the visible paint and score distance by range. Measure missed stops, early stops, red crossings and successful restarts separately before connecting the detector to speed control.
