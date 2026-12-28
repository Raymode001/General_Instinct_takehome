# Stage 1 decisions

Each entry: what was decided, and why. "User" marks decisions made or approved by the project owner.

| # | Decision | Reason |
|---|---|---|
| 1 | (User) Single Franka Panda, no hand; a flat suction-style tool on the wrist | The PDF allows a single arm. The Panda's fingers cannot grip the face of a 0.6 m panel. |
| 2 | (User) Panel 0.6 x 0.4 x 0.01 m, 1 kg, mass configurable | Inside the PDF's 1-3 kg range. Real drywall this size is about 1.5-1.9 kg, so mass must be easy to change. |
| 3 | (User) "No collision" in test 3: robot and tool never touch rack or wall. Panel may touch the rack only until lift-off, and the wall only in the final approach, within 20 mm / 5 deg of the target and below 20 N | The panel starts on the rack and ends flush on the wall, so "no contact at all" is impossible. The PDF asks for controlled contact. |
| 4 | (User) Start randomization: +/-5 cm sideways, 8-15 deg lean, +/-10 deg turn, with the rack turning with the panel | A leaning panel must sit on its bottom edge and flat against the rack, or it slides or falls. |
| 5 | (User) Reach is checked at the extremes of the start range before anything else is built; if it fails, propose a new layout and stop | A bad layout would invalidate all later work. |
| 6 | (User) Final approach is slow and aims for under 10 N wall force. 20 N is the failure limit. If the weld breaks on contact, fix the approach, never the weld limit | Raising the limit would hide a bad approach. |
| 7 | (User) Fixture may switch on only if the panel is within 20 mm / 5 deg AND touching the wall AND no part of its back face is more than 3 mm from the wall | Stops the fixture from "catching" a panel in mid-air. |
| 8 | (User) The commanded tool pose may lead the actual tool pose only by a configurable cap | When the tool is blocked, a growing command means growing force. |
| 9 | Weld limits: 60 N and 5 Nm, checked every 2 ms, immediate break | Estimates for one suction cup, not measured data. |
| 10 | Test 1 thresholds: overlap = more than 0.5 mm penetration; still = under 1 mm and 0.5 deg over 2 s | MuJoCo resting contacts always sink in slightly. |
| 11 | Layout kept as planned; the arm's rest posture has the elbow swung out sideways | The first reach check failed 0/9: with the elbow straight up, joint 6 sat at its limit. The arm could reach every pose in another posture, so the posture changed, not the layout. Now 39/39 starts pass (8 corners, centre, 30 random). |
| 12 | (User, approved after stage 1) Arm motors softened to 13.3 % of Menagerie's stiffness and damping (about 600 Nm/rad at the shoulder) | At full stiffness a blocked tool pushed at about 185 N even with a 2 mm lead cap. The softer values are close to libfranka's example gains. |
| 13 | **Lead cap: 3 mm and 2 deg** (`max_lead_pos`, `max_lead_rot`) | Upper bound: a blocked bare tool must level off below the 60 N weld limit (measured 45 N in stage 1, 42 N in the final simulator). Lower bound: normal motion must not be slowed (the script needs at most 1 mm, abrupt full-speed reversals 2 mm). The cap applies to the command the motors receive; when it acts, the unexecuted part is forgotten. |
| 14 | Commands are smoothed, with speed and acceleration feed-forward | Without it the arm lagged up to 15 mm in free motion, so any useful cap would have throttled it. |
| 15 | (User, approved after stage 1) Change to the original plan: the controller compensates for the panel's estimated weight while attached (`payload_estimate`) | The plan compensated the arm only. Holding 1 kg then used 9 mm of lead, so no cap could both carry the panel and keep blocked force under 60 N. Real Frankas offer this (`setLoad`). The panel keeps its full weight in the physics and on the weld. |
| 16 | The fixture is tested, and switches on, at the moment of release | If it fired on first touch, it would lock in a poor placement before it could be corrected. If the conditions fail, the panel falls. |
| 17 | After the weld breaks or is released, grip must be switched off and on again to re-attach | Otherwise a broken weld would silently re-attach 0.1 s later. |
| 18 | Final approach at 3 mm/s from 6 mm away; stop when the wall pushes back 2 N and the panel is within 1 mm of flush | Gives 4.8 N peak. The same script at 50 mm/s breaks the weld. |

## Known limitations

- **The payload is assumed known.** While attached, the arm controller compensates for `payload_estimate` (1 kg),
  which currently equals the true panel mass. A real robot only has an estimate. With the estimate left at 1 kg,
  the fixed-start script succeeded with 0.7 and 1.3 kg panels and failed with a 2 kg panel: the arm sags, and the
  lead cap then holds back almost every step. If panel mass is changed or randomized, decide explicitly whether
  `payload_estimate` follows it.
- **The lead cap limits steady pushing, not impact.** The bare tool driven into the wall at 30 mm/s peaked at 92 N
  before levelling off at about 45 N (369 N peak without the cap). In the final simulator: 85 N, then 42 N (385 N without the cap). That is above both the 60 N weld limit and the
  20 N wall-force limit. The script avoids this only by approaching at 3 mm/s (4.8 N peak); nothing in `step()`
  enforces a slow approach, so a learned policy could still hit the wall hard.

# Stage 2 decisions

| # | Decision | Reason |
|---|---|---|
| 19 | (User) Wall force is checked every 2 ms; above 20 N the episode ends as a failure. The script also stops advancing above 10 N | Stage 1 only scored the force afterwards. The stop ends the episode after the limit is passed; it cannot prevent the impact itself (a full-speed hit still peaks near 100 N). |
| 20 | (User) The policy controls 6 numbers, each in [-1, 1] (full scale: 25 mm, 6 deg, in the tool's axes). Fixed rules attach and release | Attach and release timing is easy to write as a rule and hard to learn. The deltas map onto a Cartesian pose controller. |
| 21 | (User) Attach rule: within 5 mm and 5 deg, in `config.py`. The weld's own limit stays 10 mm / 10 deg | Attaching at the first allowed moment would otherwise leave a 10 mm gap. |
| 22 | (User) Release rule: within 20 mm / 5 deg, touching, and no more than 3 mm from the wall anywhere, for 0.3 s in a row | Otherwise it would let go at the first valid touch, however poorly placed. |
| 23 | Observation: 31 numbers; the previous action is included. Wall force and exact gaps are only in `info` | The jerk penalty depends on the previous action, so the policy must see it. Wall force is only roughly measurable on a real arm. |
| 24 | (User) Endings: success, `timeout` (30 s, reported as truncated, not as a failure), and four failures: `wall_force`, `weld_broken`, `robot_hit` (rack, wall, floor or itself), `dropped` | The release rule only lets go into the fixture, so a carried panel can only fall by breaking the weld. `dropped` therefore means knocked off the rack: on the floor, 5 cm lower, or tipped 30 deg. |
| 25 | (User) Panel brushing the rack after lift-off, or touching the wall off target, does not end the episode. It makes a success "not clean"; both rates are reported | Keeps the ending rules simple without hiding sloppy runs. |
| 26 | (User) Reward numbers in `RewardWeights` | See the measured scores in `outputs/report.txt`. |
| 27 | Progress pays "0.995 x new score - old score", and a failure resets the score to 0 | Over an episode this adds up to the final score only, so moving back and forth cannot farm reward. |
| 28 | (User) Every reward part is returned separately, weighted (`reward_parts`) and raw (`reward_raw`) | Saving the raw values is enough to re-score old data with new weights, including the discount (`reward.score`). It cannot change the endings, which are fixed when the data is collected. |
| 29 | The script comes to rest 4 mm from the panel instead of driving to 1.5 mm | The rule attaches as soon as the tool is within 5 mm. At 20 mm/s the leftover motion pressed the panel into the rack and broke the weld every time. The approach was fixed, not the weld limit. |

## Known limitations (stage 2)

- **Attaching while moving is punishing.** A learned policy can break the weld just by not slowing down in the last
  5 mm (item 29). This is realistic for a rigid tool; a real suction cup is softer.
- **The script always attaches about 4.3 mm from the panel**, because the rule fires before the tool gets closer. A
  real suction cup would have to touch.
- **The rules use exact simulator values.** On a real robot, "touching" and "flush" would come from estimates.
- **The script is a teacher, not a baseline.** It reads exact poses and wall force; its 100/100 says the task is
  solvable from every start, not that a policy will manage it.
- **Trying is only worth it above roughly a 25 % chance of success**, compared with doing nothing, if failures look
  like hitting the wall or losing the panel.

# Stage 3: scripted expert

| # | Decision | Reason |
|---|---|---|
| 30 | (User) Stage 3 is the scripted expert, `TaskScript`, and is already complete; nothing new was built | It succeeded from 100/100 random starts in stage 2 (`outputs/report.txt`). |

# Stage 4: synthetic UMI recordings

## Step A: human movement, measured before use

Source: 200 random recordings (seed 0) of `cup_in_the_wild` (Chi et al., arXiv 2402.10329; data listed as MIT).
53 were skipped for tracking jumps, 147 used. Only tool path and grip width were read. Nothing is trained on it.
Fixed on 2026-12-26, before the first synthetic recording was made. Not to be tuned.

| Effect | Value used | Status |
|---|---|---|
| Fast tremor 6-10 Hz, RMS | 0.7 mm (0.4 to 1.4), 0.065 deg (0.05 to 0.09) | Partly measured: upper limit, probably mostly tracking noise |
| Slow sway under 1 Hz, RMS | 1.5 mm, 0.4 deg | Estimated: only 3 of 147 recordings had a still spell of 2 s |
| Speed | 0.65x to 1.5x | Partly measured: mixes people, places and path lengths |
| Pauses | 0 to 3, each 0.3 to 1 s | Measured |
| Attach signal delay | 50 to 150 ms | Estimated |
| Short tracking losses | 1 to 3, each up to 0.25 s | Estimated |
| Marker and panel reading error | 1 mm, 0.2 deg | Estimated, optimistic: the UMI paper reports 6.1 mm and 3.5 deg mean tracking error |

The measured task is light cup handling, not carrying a 1 kg panel.

## Step B: recording, conversion, replay

| # | Decision | Reason |
|---|---|---|
| 31 | (User) A recording reaches the robot's frame through a marker beside the target. The converter gets three readings, each 1 mm / 0.2 deg off: marker seen by the device, marker seen by the robot, panel start pose | A path in its own starting frame cannot otherwise be linked to the robot. |
| 32 | (User) Contact correction: at the attach signal the cup was at the grab point (aim 3.5 mm away, the middle of what the 5 mm rule accepts); at release the panel was flush (aim 0.7 mm into the wall, the middle of the 0-1.4 mm that stays below 20 N) | At the wall only distance and tilt are corrected, because flush contact says nothing about where on the wall the panel sits. |
| 33 | (User) Rejection: tracking lost for over 0.5 s, or a jump above 2 m/s (`tracking_lost`); arm over 2 mm / 1 deg short, or a joint above top speed (`out_of_reach`) | Reasons are logged with the measured value. |
| 34 | (User) A move above 25 mm / 6 deg per step is split into several steps, never cut short | Cutting would change where the path ends. |
| 35 | Smoother: a weighted average that keeps corners (6 Hz down to 10 %, 8 Hz to 1 %) | A plain average bent the clean path by up to 1.6 mm. Chosen on clean test recordings only. |
| 36 | The converter knows the average signal delay (0.1 s) **because we chose it**. On a real device it would have to be measured | Recorded as a limitation, as requested. |
| 37 | Simulator fix: IK in `step()` now settles to 0.0001 mm, and its pull towards the rest posture acts only in the first rounds | Leftover errors added up to 3 mm over 180 relative moves. The self-correcting script hid it; blind replay exposed it. All stage 1 and 2 tests were repeated and pass. |
| 38 | (User) High-error recordings never enter BC data (`umi_data.load_bc_runs`) | They are a report-only check at the tracking error the UMI paper reports. |

### Replay: from 35 to 78 of 100

First version: 35 of 100 replays succeeded, below the required 50, so work stopped. The same 100 recordings were then
replayed with each fix added in turn. Effect sizes, limits and seeds are unchanged.

| Method (`umi_data.METHODS`) | Success | Weld broken | Never released | Wall over 20 N | Never attached |
|---|---|---|---|---|---|
| `blind`: relative moves played as they are | 35 | 30 | 18 | 16 | 1 |
| `recover`: lost movement recovered (decision 39) | 39 | 33 | 14 | 13 | 1 |
| `recover_steady`: plus steady contacts (decision 40) | **78** | 2 | 10 | 10 | 0 |

`blind` without contact correction: 8.

| # | Decision | Reason |
|---|---|---|
| 39 | (User) Each replay action goes from the robot's own commanded pose to the next planned pose, inside the same action limits and lead cap | The lead cap discarded movement and a blind replay never got it back. Uses joint commands only. |
| 40 | (User, "option A") The converter holds still while attaching, moves in a straight line at constant speed over the last 20 mm to the wall, and rests there for 0.5 s before the release | Slow sway looks like intended motion. Uses only the recording. 0.5 s = the 0.3 s release rule + 0.2 s to come to rest. Debugged on test seeds 9000-9009, then run once on the 100. |
| 41 | BC trains on `recover_steady` only, and on the actions actually sent | One method, so no recording appears twice. |
| 42 | (User) All replays of every method are kept with per-step rewards for stage 6 (`umi_data.load_all_runs`); BC cannot load failures | The same seed appears once per method: split by seed. |

**What the gap check found** (`outputs/stage4_gap_check_*.txt`)

- In replay 10000 the commanded tool ended 45 mm away from the plan, 42 mm of it downwards. Sway pressed the panel onto
  the rack (about 27 N), it stuck, and for 0.7 s the lead cap discarded 6-7 mm of lift per step. When the cap acts, it
  resets the command to the smoothed one, which trails behind, so the movement still waiting in the smoothing is lost.
- Nothing else discarded movement: joint speed limits and IK lost 0.00 mm.
- It was not the main cause: 12 of 100 runs had a gap over 1 mm before the wall. 2 of those 12 succeeded, against 33 of
  the other 88. A large gap mostly means failure, but 55 of the 65 failures had none.
- With the final method the largest gap is 5 mm, in one run, and it is gone before the wall.

**What still fails (22)**

- 20 at the wall. Mostly the 1 mm marker reading error, which steadiness cannot fix: it shifts where the converter believes
  the wall is. All 10 "over 20 N" runs aimed 1.4 mm or more into the wall; the "never released" runs typically aimed 0.8 mm
  short of it. Usable is 0 to 1.4 mm. (Compared with the true wall for diagnosis only.) "Never released" runs then pull the
  panel off again when the recorded retreat begins.
- 2 on the rack, within one step of attaching. In 10000 the weld saw 65 N in the step it attached.

**The last 20 mm before the wall come from the converter, not the human.** The straight line, its constant speed and the
0.5 s rest are computed; the recording only supplies where the line starts, where it ends and how long it may take. A policy
trained on this data learns that part from our code, not from a demonstration. (User) Approved with stage 4.

**Cost of steady contacts:** the timing of the last 20 mm no longer follows the person. A clean path is up to 10.5 mm away
from the original at the same moment, but within 0.96 mm when timing is ignored. The 1 mm test still checks the conversion
without steady contacts and is unchanged; steady contacts have their own test.

`outputs/stage4_diagnosis.txt` (removing one error source at a time) was made with the first version, `blind`.

### Known limitations (stage 4)

- The policy receives exact tool, panel and target positions, which a real robot would not have.
- Commanded-minus-actual tool pose, exact panel and target poses, forces, gaps and joint angles cannot come from a real
  UMI recording. Here they come from the replay.
- At the UMI paper's tracking error (6.1 mm, 3.5 deg) 3 of 20 replays succeed.
- In the pictures the drawn tool follows the script while the camera shakes, so they differ by 1-2 mm. Pictures of
  out-of-reach recordings show the normal scene.
- The recordings inherit the script's stop before attaching. Real UMI users were still moving at about 5 cm/s.

## Converter check on new recordings

(User) 50 new panel recordings, seeds 50000-50049 (`converter_check`, never for training, validation or final test),
converter unchanged, run once: 50 accepted, **43 placed (86 %)**, against 78 of 100 before. `outputs/converter_check.txt`.

# Stage 5: behavioural cloning

**Result: far below the target. The main version carries the panel to the wall in 11 of 100 starts on average (10, 17, 7),
target 80, and never places it.** Work stopped here, as agreed. No data was added and no reward changed.

| # | Decision | Reason |
|---|---|---|
| 43 | (User) Data: the 78 successful replays, split by whole run with seed 0 into 66 for training and 12 for stopping (`policies/bc/split.json`). Scaling from the 66 only | |
| 44 | Network: 2 layers of 256, ReLU, mean squared error on scaled actions, Adam 0.001, batches of 256, stop after 40 rounds without improvement on the 12. Same for all versions, set before the first run, never tuned | Small enough for a CPU; a round is one pass through the data. |
| 45 | Inputs are never scaled by less than 0.001 (1 mm, 0.06 deg) | Some inputs vary by under 0.1 mm; normal scaling would blow up tiny deviations. |
| 46 | "Touched the wall" counts only while the panel is held | This is the "carried to the wall" of the target. |
| 47 | Main version: 1 action, **with** the previous action. Success tied at 0; the agreed tie-break, reaching the wall, was 10 against 5 | (User) One action, so stage 7 is a fair comparison. Weak evidence: without it, more runs attached (77 against 21). |
| 48 | Best 8-action version: also with the previous action (3 successes against 2) | One run apart is noise. |
| 49 | Evaluation returns results only, never trajectories | Validation starts must not become training data. |

| 100 validation starts, average of 3 training seeds (spread) | Attached | Lifted | To the wall | Released | Success |
|---|---|---|---|---|---|
| Main: 1 action, previous action | 36.3 (15.5) | 16.7 (10.8) | 11.3 (5.1) | 0 | 0 |
| 8 actions, previous action | 30.0 (14.5) | 21.7 (4.9) | 16.7 (4.0) | 1.3 (1.5) | 1.3 (1.5) |

### Why (`outputs/bc/diagnosis.txt`)

- **Not the pipeline:** the recorded actions, played through the same code, succeed 10 of 10.
- **Not only new starts:** from 10 of its own training starts the policy succeeds 0 times. Given a perfect run up to 4 s
  before the release it still succeeds 0 of 10.
- **It freezes by copying itself.** 59 % of the main version's runs never attach. In a frozen state (median 17 mm short) it
  asks for -0.02 mm per step. With only the previous action input changed to "moved 2 mm forward" it asks for +0.92 mm.
- **Leaving that input out does not solve it:** 77 attached, but 43 then broke the weld at the rack and 29 never lifted.
- **Likely root cause: the data shows no corrections.** Every replay follows its plan and never reacts to the panel or the
  wall, so the data has no example of being slightly off and coming back. Small errors grow. This is an inference from how
  the data was made, not tested. Only 3.4 % of the steps are 5-25 mm before the grab point.
- **At the wall** the weld nearly always breaks by torque (over 5 Nm), after touching off target or slightly tilted.

### Corrections set

(User) 264 disturbed, successful copies of the 66 training recordings, in `data/corrections`, made by
`scripts/make_corrections.py`; counts in `outputs/bc/corrections.txt`.

| # | Decision | Reason |
|---|---|---|
| 50 | (User) Five cases: small pushes; large pushes in open air (20-50 mm, up to 5 deg); pushes 5-40 mm from the panel (short, sideways, tilted); forced stops of 0.3-1 s; pushes while carrying, also in the last 50 mm before the wall | They cover the places where the first policies froze or drifted. |
| 51 | Each run gets four copies in four of the five cases. A copy that fails 10 times is replaced by the same case from a training run that had skipped it | Happened once: 10005 near the panel (it failed 10 of 10 forced stops too). It presses the wall so lightly that attaching 0.08 mm closer is enough to miss. So 10005 has three copies and one other run five. |
| 52 | Sizes not given by the user: small pushes 3-15 mm, up to 2 deg; near the panel 3-15 mm back, 3-10 mm sideways or 1-3 deg; in the last 50 mm 2-8 mm, with the tilt limited by the room left | |
| 53 | After a disturbance the robot returns at up to 8 mm and 2 deg per step, or 3 mm and 1 deg near the panel or wall. The plan waits until it is back | At full speed (25 mm per step) it would jab the panel. |
| 54 | Pushed and stopped steps are saved with `use=False` and must not be learned. "Previous action" is what the controller last asked for, never the push; after a stop it is zero | The policy will never see its own previous action being a push. |
| 55 | Stops happen only where the plan is moving, not where the person paused | Otherwise they would teach waiting. |
| 56 | Kept only if the run succeeds cleanly and no disturbance makes the tool touch the panel or the panel touch the wall | |

### Second and last BC round: more runs, or runs with corrections?

**Final BC policy: `policies/bc_final.pt`** = CORRECTIONS, 1 action, without the previous action, training seed 2.
It places 10 of 100 validation starts. The three seeds of that version placed 0, 4 and 10, so 10 is the lucky end: expect about 5.

| Set | Runs | Steps | Learnable steps (1 action) | Examples (8 actions) |
|---|---|---|---|---|
| Original | 66 | 12,635 | 12,635 | 12,635 |
| MORE: 66 + 264 new ordinary recordings (seeds from 60000) | 330 | 60,348 | 60,348 | 60,348 |
| CORRECTIONS: 66 + 264 disturbed copies | 330 | 67,253 | 64,288 | 58,172 |

MORE needed 333 recordings for 264 successes (79 %).

Average per 100 validation starts, 1 action (number of training seeds):

| | Attached | Lifted | Reached the wall | Placed |
|---|---|---|---|---|
| Original, sees previous action (3) | 36.3 | 16.7 | 11.3 | 0 |
| Original, does not (1) | 77 | 6 | 5 | 0 |
| MORE, sees it (3) | 77.0 | 58.3 | 29.3 | 1.0 |
| MORE, does not (3) | 63.7 | 54.0 | 45.3 | 0 |
| CORRECTIONS, sees it (3) | 48.3 | 26.7 | 18.7 | 0.3 |
| **CORRECTIONS, does not (3)** | 60.0 | 51.3 | **50.7** | **4.7** |

8 actions, one seed each, placed: original 3 / 2 (with / without previous action; seed 0), MORE 1 / 0, CORRECTIONS 0 / 9.

| # | Decision | Reason |
|---|---|---|
| 57 | (User) Two sets of equal size, same network and settings, same 12 stopping runs; steps marked "don't learn" are dropped, and any group of 8 containing one | |
| 58 | Ran beyond the request, inside the time limit: 3 seeds for both 1-action inputs and one 8-action run for the other input | By the rule, one seed would have chosen "sees previous action" for CORRECTIONS on 1 placement against 0, although it reached the wall 25 times against 60. With three seeds the order reversed: 0.3 against 4.7. |
| 59 | Final policy chosen by validation success over all policies of both rounds | (User) It predicts one action, as stage 7 needs. |
| 60 | (User) All runs kept with rewards for stage 6: `data/more` with its 69 failures, and the 14 failed corrections tries in `data/corrections_failed` | BC loads neither. |

**What it shows**

- 66 runs were too few: with five times the data, the 1-action policies reach the wall 1.7 to 10 times as often, whichever kind is added.
- Corrections add something ordinary runs do not: a similar number reach the wall (51 against 45), but they arrive straighter
  (median end angle 0.8 deg against 6.2) and only they place more than the odd panel. With 0, 4 and 10 this is suggestive, not proven.
- The freeze is weaker, not gone (`outputs/bc2/freeze.txt`): with the previous action as input, 20 of 60 runs froze before,
  8 (CORRECTIONS) and 12 (MORE) now. Policies that do not see it can also stop short (17 and 8 of 60), so copying is not the only cause.
- What stops it now is the wall. One step before touching, the final policy is 5.6 mm off sideways and 0.5 deg tilted (median; other
  seed 1.6 deg), the training runs 1.4 mm and 0.2 deg (`outputs/bc2/wall.txt`). A 0.6 m panel that lands tilted twists the weld past 5 Nm,
  typically 2 to 3 steps after touching. The policy does not see wall force, and no training run shows how to correct after touching.
- Training seeds matter a lot (0, 4, 10). Differences of a few placements between versions mean little.

| # | Decision | Reason |
|---|---|---|
| 61 | (User) From stage 6 on: every start runs in one of 6 separate processes (8 logical cores, 2 left free), PyTorch uses 1 thread each, and all randomness comes from the run's own seed | Already so in this round. Checked on 10 validation starts against one process: `outputs/bc2/parallel_check.txt`. |

(User) This was the last BC round.

(User) Stage 5 accepted. Later comparisons use **all three training seeds** of the final BC version
(`policies/bc2/corrections_a1_noprev_s0`, `s1`, `s2`: 0, 4 and 10 of 100), not only the luckiest one.

# Stage 6: offline dataset

**Locked:** `data/offline`, 1,828 runs, 359,002 steps. Checksums in `LOCK.json`; `offline_data.load_offline` refuses changed files.
Numbers: `outputs/offline/report.txt`.

**The BC policy's swing is not in the training data** (`outputs/offline/swing.txt`, `swing.png`). While carrying, the commanded move swings by
2.7 mm in the training replays and 4.0 mm in the corrections, but by 12-13 mm in BC runs, about once a second. Only reading recorded
observations, without driving, BC swings by 5.5 mm. So most of it arises when the policy reacts to its own movement. Not fixed, as asked.

| # | Decision | Reason |
|---|---|---|
| 62 | (User) A: stage 4 replays of the final method, MORE and CORRECTIONS, failures included. High-error and bad recordings are not in it | All 699 were played again: rewards and observations identical to the saved ones. |
| 63 | (User) B: 200 runs, the three final BC policies in turn, noise of 0.25-1 mm and 0.06-0.24 deg per step. The noisy action is the one saved | Noise size chosen by us; one size per run. |
| 64 | (User) C: 300 script runs with wrong aims on purpose: depth -2 to 3 mm, tilt to 1.5 deg, sideways to 10 mm, final speed 2-20 mm/s; first lift 3 mm towards to 30 mm away from the rack, 10-60 mm up, 20 mm to either side, 30-120 mm/s. It does not stop when it feels the wall | |
| 65 | (User) D: BC drives until trouble, then the script. Trouble: under 0.3 mm per step for 1 s or not attached after 10 s; attached for 1 s without lifting; or within a random 5-50 mm of the wall. The first two get a random delay of 0-2 s | |
| 66 | At most 120 of the first 200 rescues are "stuck before attaching"; 106 more of that kind were made and dropped. 129 runs that ended before any takeover are kept, marked | Otherwise the rack and the wall would get few rescues. |
| 67 | (User) 300 extra runs where good examples were fewest: the wall (273 placed in B, C and D). 150 C with depth 0-1.4 mm and tilt to 0.5 deg, 150 D taking over at the wall only | In the first C runs, 47 of 83 with under 0.5 deg tilt were placed, 2 of 114 with over 1 deg. For D, 1,477 starts were tried; those that did not get a takeover at the wall are not in the dataset. |
| 68 | (User) Mass 0.8-1.2 kg and friction +/-20 % per run in B, C and D, in `runs.json`, not in the observation. The arm's controller still assumes 1 kg. A runs have 1 kg and normal friction | |
| 69 | Pushed and stopped steps are removed. The jerk part of the reward compares with the previous action in the observation; right after a push it had been compared with the push | Otherwise the reward would depend on something the policy cannot see. |
| 70 | `terminal` = success or failure; `timeout` = the clock ran out. Never both | After a time-out the task would have gone on, so learning must not treat it as an end. |
| 71 | Split by starting seed, one tenth of the starts of each kind to `check` (193 runs), the rest to `train` | All copies of a recording stay together. |

**Limits of the dataset**

- Good and bad examples exist at both places, but bad ones at the rack come almost only from BC policies (B and D), hardly from the script.
- 63 % of all runs are successes, mostly made with the script's or the converter's help. The BC policies alone place 1 of 200 here.
- Rescues are driven by the script, which reads exact poses and wall force. The policy sees no force.

# Stage 7: offline RL with IQL

IQL in short: V guesses how many points a situation is worth, Q how many a move in that situation is worth. Moves that Q rates above V
get more weight when the policy copies the dataset. The policy never tries a move of its own during training.

**Result: IQL is clearly better than unchanged BC, but not better than continuing BC on the successful runs.** Placed per 100 new starts (`validation_2`):

| | seed 1 | seed 2 | seed 3 | average | spread |
|---|---|---|---|---|---|
| 1. BC unchanged | 0 | 7 | 12 | 6.3 | 6.0 |
| 2. BC continued, all data | 24 | 7 | 16 | 15.7 | 8.5 |
| 3. BC continued, successful runs only | 26 | 35 | 17 | 26.0 | 9.0 |
| 4. IQL, expectile 0.7, beta 10 | 46 | 21 | 15 | 27.3 | 16.4 |

Seed 1 chose the settings, so it is optimistic. On seeds 2 and 3 alone: 9.5 / 11.5 / 26 / 18. Full table: `outputs/iql/report.md`.

**Checks before driving** (`outputs/iql/checks_s1.txt` to `s3`), expectile 0.7, beta 10:

- Range: 0.05-0.07 % of the values are outside what is possible (-45 to 110), at worst -75 and 132. Runs that fail are rated too high: 32 on average, really -12.
- Tilt near the wall: seed 1 gives the flattest moves the largest weight (1.24, over 1 degree 1.18). **Seeds 2 and 3 fail this check** (1.05 against 1.27; 0.99 against 1.09). Among panels already tilted, straightening moves do get more weight than tilting further, for all seeds (1.29/0.96, 1.15/0.91, 1.19/0.74).
- Spread: as if 52-59 % of the moves counted equally, about 0.1 % at the cap. With beta 3 the weights are nearly all equal (96 %), so that setting is close to BC on all data.

**Limits**

- Results change a lot between checkpoints of the same run (IQL seed 1, share placed: 42, 2, 46, 4 %). Three seeds are too few to rank policies 3 and 4.
- No policy is near a usable level. Main failure: the weld still breaks at the wall. The movement swing did not improve (13-15 mm).

| # | Decision | Reason |
|---|---|---|
| 72 | (User) Four policies, same network and input scaling: BC unchanged; BC continued on all data; BC continued on successful runs; IQL on all data. Training seeds 1, 2, 3 start from BC checkpoints s0, s1, s2 | Continued BC shows what more data alone gives, without learned values. |
| 73 | Trained policies: 40,000 steps, learning rate 0.0003, batch 256, Adam, checkpoints at 10, 20, 30 and 40 thousand | Same for all three. |
| 74 | (User) IQL policy loss = BC loss of each move x its weight, nothing else. V and Q start from random numbers, two Q networks, lower value used, discount 0.995 | Tested. |
| 75 | Rewards x 1/40; weights exp(beta x advantage) capped at 20; critics 100,000 steps; slow copy of Q follows by 0.005 per step. V and Q see all 31 observation numbers, the policy its usual 25 | 40 is the spread of the points collected in the dataset. All set before training. |
| 76 | Time-outs keep their estimated future value; only real endings cut it off | (User) Tested. |
| 77 | **Expectile 0.9 was trained but not driven.** Its V averaged 314 points at the end; at most 110 is possible | Decided before any IQL driving result. No bug found: data checked, and the critics find the exact answer of a tiny known problem. Likely reason: always leaning to the optimistic guess adds a small error per step, and runs that end by time-out have no real ending to correct it. Values were not capped, because that would only hide it. |
| 78 | Checkpoint and setting chosen on training seed 1: most placed, then most reaching the wall, then the earlier one. Used unchanged for seeds 2 and 3 | Rule fixed before the runs. Six of the eight IQL candidates got only the first 50 starts: they had placed at most 12, the two leaders 24 and 27. Cut for lack of time. |

# Stage 8: final test

**Run once on 2026-12-27, unlocked 17:30:34 (UTC-5) at commit `d229f46923835a22fe3aae9bf3c9e14539f62161`.** 1,300 runs in 14 minutes, one session, no crash.
Everything: `outputs/final/report.md`, chart `results.png`, single runs `runs.jsonl`.

| Placed of 100 | seed 1 | seed 2 | seed 3 | average | 95 % interval |
|---|---|---|---|---|---|
| BC checkpoint | 0 | 3 | 9 | 4.0 | 0 to 15 |
| BC all data | 17 | 4 | 22 | 14.3 | 0 to 36 |
| BC successes | 33 | 46 | 11 | 30.0 | 0 to 74 |
| IQL | 31 | 24 | 14 | 23.0 | 2 to 44 |
| Scripted expert, exact information | | | | 100 | 96 to 100 |

| Difference in points | average | 95 % interval |
|---|---|---|
| IQL minus BC checkpoint | +19 | -12 to +50 |
| IQL minus BC all data | +9 | -28 to +45 |
| IQL minus BC successes | -7 | -40 to +26 |

**What this shows**

- **No pair can be told apart.** All three intervals include 0. IQL placed more than its BC checkpoint for all three seeds (+31, +21, +5), which
  points to an improvement but does not prove it with three seeds.
- **No sign that IQL helps beyond cloning the successful runs.** That simpler method had the higher average.
- The seed matters as much as the method: BC successes gives 33, 46 and 11. More training seeds would narrow the intervals; more starts would not.
- The task itself is solvable from every start (expert 100 of 100). The policies fail mostly at the wall, where the weld breaks. IQL breaks it less
  often (20 against 33 for BC successes) but runs out of time at the wall more often (13 against 4).
- Every placement was clean. The arm or tool never hit anything; all force and touch violations are by the panel.
- Averages moved from stage 7's validation starts to here: BC checkpoint 6 to 4, all data 16 to 14, successes 26 to 30, IQL 27 to 23.

**Rules fixed before the first run**

| # | Decision | Reason |
|---|---|---|
| 79 | (User) All 12 frozen policies (four kinds, three training seeds) and the scripted expert, once each on the same 100 starts. A crash repeats only the missing runs | |
| 80 | The expert is measured by the same code as the policies. It reads exact poses and wall force, so it shows what the task allows, not what a robot could do | Rehearsed on 6 `validation_2` starts: all 72 policy runs repeated stage 7 exactly. |
| 81 | "Forbidden collision" = arm or tool hits rack, wall, floor or itself (ends the run), or the panel touches the rack again after lifting, or the wall outside the target zone (these make a placement not clean) | Same rules as the task since stage 2. |
| 82 | 95 % intervals count both the spread between the 3 training seeds and between the 100 starts (two-way random effects, t distribution with Satterthwaite degrees of freedom); differences are taken start by start and seed by seed. Expert: exact binomial interval | Tried on simulated results with a known answer: covers the truth 90-100 % of the time. The usual bootstrap covered only 79-90 % when seeds differ. |
| 83 | Two policies count as told apart only if the interval of their difference leaves out 0 | |
| 84 | Videos: first clean success and first run with the most common failure, in order of training seed and start. Filming repeats counted runs and must give the same result | The films are not extra tests. |

# Data leakage rules (standing)

| Rule | Where it is enforced |
|---|---|
| Every seed has exactly one purpose; seeds used in stages 1-4 are listed and never reused for validation or final test | `drywall_sim/seeds.py`, `tests/test_8_leakage.py` |
| Final test seeds raise an error everywhere except in `scripts/final_evaluation.py` (stage 8) | `seeds.check_seed`, called by every reset. It stops mistakes, not someone who edits the code |
| Splits are by whole run; every version of a run stays in its group | One file per run, in the folder of its seed's group |
| Normalization uses training data only | Tested for all 8 policy files: equal to the scaling of the 66 runs, not of the 78 |
| Models and settings are chosen on validation starts only | Tested: every evaluation file holds exactly the 100 validation starts. **The same 100 starts have now been used repeatedly: 24 policies in two BC rounds, and for diagnosis.** The final policy is the best of 24 on them, so its 10 is optimistic. Only the stage 8 final test gives a clean number |
| The converter sees readings with errors, never a true pose | Tested with all true-pose functions disabled and the scene moved, with and without steady contacts |
| Replay actions use only the plan, the robot's commanded pose and the step limits | Tested by moving the true panel and target: same actions |
| Disturbed copies stay in their original run's group | Tested: `data/corrections` holds copies of the 66 training runs only, none of the 12 stopping runs |
| Several replays of one recording never end up on both sides of a split | BC loads one method only. The offline dataset is split by starting seed; tested |
| The offline dataset holds no stopping, validation, final test or converter-check starts | Tested for every run; new runs have their own seeds (`offline`) |
| Stage 7 policies are chosen on their own 100 new starts (`validation_2`), and those runs are never saved for training | `tests/test_14_iql.py`: no overlap with any group or the dataset; every evaluation file holds only these starts; training reads only the locked `train` part. IQL had 8 candidates driven (4 settings trained), each continued BC 4, so IQL had more chances to look good. Seed 1 numbers are the ones chosen on and therefore optimistic |
| The final starts were used once, after everything was frozen | `tests/test_15_final.py`: they appear in no other data or result file; each policy ran exactly once per start; policy checksums before, after and in the stage 7 lock are equal. Nothing was trained, tuned or changed afterwards. Before the test, the lock itself was tested with final seeds, but no run was started. The four videos repeat runs already counted, with the same result |
