# Drywall placement: simulator, synthetic UMI recordings, cloning, offline RL and final test

**[Technical report (PDF)](report.pdf)** | **[Demo video](outputs/demo/demo.mp4)** (2:56)

A Franka Panda picks a 0.6 x 0.4 m panel off a rack and places it flush on a wall, in MuJoCo.

![Panels placed in the final test](outputs/final/results.png)

On 100 new starts, cloning the successful runs placed 30 on average, IQL 23, cloning all data 14 and the first cloned policy 4.
With three training seeds each, the 95 % intervals are too wide to tell IQL apart from any of the others.
All numbers: [outputs/final/report.md](outputs/final/report.md). Where things stand: [STATUS.md](STATUS.md).
Reasons for the choices: [DECISIONS.md](DECISIONS.md).

## Install (Windows, developed on Python 3.11.3, no GPU needed)

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pytest -n 6             # all tests, a few minutes
```

Scripts that drive the robot use 6 processes. On a laptop, plug it in and keep it awake: on battery it ran at half speed.

## Reproduce each stage

All data, policies and results are already in the repository, so every stage can also be run on its own. To remake a saved
set from nothing, first delete it (`data/corrections`, `LOCK.json` in `data/offline` or `policies/stage7`); scripts refuse
to overwrite locked files. Driving a saved policy repeats exactly on the same computer. Retraining on another processor may
give slightly different policies, so use the saved ones to check the reported numbers.

**Stages 1-3, simulator, task and scripted expert**

```
.venv\Scripts\python scripts\reach_check.py     # can the arm do the whole path?
.venv\Scripts\python -m pytest -n 6 tests\test_1_resets.py tests\test_2_reach.py tests\test_3_script.py tests\test_4_weld.py tests\test_5_ranking.py tests\test_6_task_script.py tests\test_7_endings.py
.venv\Scripts\python scripts\report.py          # the numbers from that test run
.venv\Scripts\python scripts\make_video.py      # outputs\test3_scripted_placement.mp4
```

**Stage 4, synthetic hand-held recordings** (about 15 minutes)

```
.venv\Scripts\python scripts\make_umi_dataset.py recordings_bad recordings_high_error recordings
.venv\Scripts\python scripts\replay_dataset.py                 # four methods, 100 recordings each
.venv\Scripts\python scripts\stage4_gap_check.py blind         # lost movement
.venv\Scripts\python scripts\stage4_gap_check.py recover_steady
.venv\Scripts\python scripts\stage4_report.py
.venv\Scripts\python scripts\stage4_figures.py
.venv\Scripts\python scripts\converter_check.py                # 50 new recordings
```

The size of the hand movement was measured once in real recordings (see "External" below). Only needed to repeat that:
`scripts\measure_umi.py FOLDER`.

**Stage 5, behavioural cloning.** Names are VERSION:TRAINING SEED, then SET:VERSION:TRAINING SEED.

```
.venv\Scripts\python scripts\train_bc.py a1_prev:0 a1_prev:1 a1_prev:2 a8_prev:0 a8_prev:1 a8_prev:2 a1_noprev:0 a8_noprev:0
.venv\Scripts\python scripts\evaluate_bc.py a1_prev_s0 a1_prev_s1 a1_prev_s2 a8_prev_s0 a8_prev_s1 a8_prev_s2 a1_noprev_s0 a8_noprev_s0
.venv\Scripts\python scripts\stage5_report.py

.venv\Scripts\python scripts\make_corrections.py
.venv\Scripts\python scripts\make_more.py
.venv\Scripts\python scripts\train_bc2.py corrections:a1_noprev:0 corrections:a1_noprev:1 corrections:a1_noprev:2
.venv\Scripts\python scripts\evaluate_bc.py --round2 corrections_a1_noprev_s0 corrections_a1_noprev_s1 corrections_a1_noprev_s2
.venv\Scripts\python scripts\stage5_round2_report.py
```

The second round also compared the versions `a1_prev` (seeds 0-2), `a8_prev` and `a8_noprev` (seed 0), and the set `more`
in all the same versions; use the same two commands with those names.

**Stage 6, offline dataset**

```
.venv\Scripts\python scripts\save_failed_corrections.py
.venv\Scripts\python scripts\make_offline.py B                 # then the same with C, D, C2 and D2
.venv\Scripts\python scripts\build_offline.py
.venv\Scripts\python scripts\offline_report.py
```

**Stage 7, offline RL and continued cloning.** Critics take about 20 minutes, the rest a few minutes per command.

```
.venv\Scripts\python scripts\train_offline.py critic:0.7:1 critic:0.9:1 critic:0.7:2 critic:0.7:3
.venv\Scripts\python scripts\iql_checks.py 1                   # also 2 and 3
.venv\Scripts\python scripts\train_offline.py all:1 all:2 all:3 success:1 success:2 success:3
.venv\Scripts\python scripts\train_offline.py iql:0.7:3:1 iql:0.7:10:1 iql:0.9:3:1 iql:0.9:10:1 iql:0.7:10:2 iql:0.7:10:3
.venv\Scripts\python scripts\evaluate_iql.py bc2/corrections_a1_noprev_s0 bc2/corrections_a1_noprev_s1 bc2/corrections_a1_noprev_s2
.venv\Scripts\python scripts\evaluate_iql.py iql/all_s1_c1 iql/all_s1_c2 iql/all_s1_c3 iql/all_s1_c4 iql/success_s1_c1 iql/success_s1_c2 iql/success_s1_c3 iql/success_s1_c4
.venv\Scripts\python scripts\evaluate_iql.py iql/iql_t0.7_b10_s1_c1 iql/iql_t0.7_b10_s1_c3      # and the other iql_t0.7 files of seed 1
.venv\Scripts\python scripts\stage7_report.py select
.venv\Scripts\python scripts\evaluate_iql.py iql/all_s2_c3 iql/all_s3_c3 iql/success_s2_c3 iql/success_s3_c3 iql/iql_t0.7_b10_s2_c3 iql/iql_t0.7_b10_s3_c3
.venv\Scripts\python scripts\stage7_report.py report
.venv\Scripts\python scripts\stage7_freeze.py
```

**Stage 8, final test.** It was run once, on 2026-12-27. `run` does nothing more while the results are there; the report
reads the saved results.

```
.venv\Scripts\python scripts\final_evaluation.py rehearse 6    # validation starts, must repeat stage 7
.venv\Scripts\python scripts\final_evaluation.py run
.venv\Scripts\python scripts\final_report.py
.venv\Scripts\python scripts\final_evaluation.py videos FOLDER_FOR_STILLS
.venv\Scripts\python scripts\make_demo.py                       # the demo video before editing, cut from the saved clips
```

`make_demo.py` makes the video without its final pauses and result labels, and overwrites `outputs/demo/demo.mp4` and
`outputs/demo/stills.png`.

## Random seeds

| Used for | Seeds |
|---|---|
| Training, first cloning round | 0, 1, 2 |
| Training, corrections round (the starting checkpoints) | 0, 1, 2 |
| Training, stage 7 (IQL and continued cloning) | 1, 2, 3 |
| Recordings for cloning | 10000-10099 |
| 20 deliberately faulty recordings, all rejected by the converter | 10100-10119 |
| 50 new recordings to check the finished converter | 50000-50049 |
| Extra ordinary recordings | from 60000 |
| Offline dataset, new runs | within 70000-73699 |
| Validation, stage 5 / stage 7 | 30000-30099 / 31000-31099 |
| Final test, used once | 40000-40099 |

Stage 7 seed 1 continued from starting checkpoint seed 0, seed 2 from checkpoint seed 1, and seed 3 from checkpoint seed 2.

The full list is in `drywall_sim/seeds.py`. The code refuses to use the final test seeds outside the final test script.

## Files

| File | What it does |
|---|---|
| `drywall_sim/config.py` | Every tunable number: sizes, mass, layout, limits, caps |
| `drywall_sim/scene.py` | Builds the world: robot, tool, panel, rack, wall, and the two (initially off) welds |
| `drywall_sim/geometry.py` | Small helpers for positions and rotations |
| `drywall_sim/home.py` | The arm's rest posture |
| `drywall_sim/ik.py` | Turns a wanted tool pose into joint angles |
| `drywall_sim/weld.py` | The breakable attachment, also used for the wall fixture |
| `drywall_sim/env.py` | `reset(seed)` and `step(action)`, motor commands, lead cap, attach and fixture rules |
| `drywall_sim/waypoints.py` | The fixed path from rack to wall, pure geometry |
| `drywall_sim/script.py` | Drives that path: `ScriptRun` for stage 1, `TaskScript` for the stage 2 task |
| `drywall_sim/task.py` | The learning task: observation, 6-number action, attach/release rules, endings |
| `drywall_sim/reward.py` | Turns raw measurements into reward parts and a total; re-scores saved data |
| `drywall_sim/behaviours.py` | Good and bad behaviours used to check the reward |
| `drywall_sim/seeds.py` | Which random starts may be used for what; blocks the final test starts |
| `drywall_sim/umi_layout.py` | How the camera and marker are mounted |
| `drywall_sim/umi_record.py` | Fakes a hand-held recording from a script run |
| `drywall_sim/umi_convert.py` | Turns a recording into robot actions, or rejects it with a reason |
| `drywall_sim/umi_replay.py`, `umi_data.py` | Replay; loading the data BC and stage 6 may use |
| `drywall_sim/bc.py`, `evaluate.py` | Cloning: data split, scaling, training, policy files; running a policy and noting how far it got |
| `drywall_sim/corrections.py` | Disturbed replays that show how to return to the path |
| `drywall_sim/offline.py`, `offline_data.py` | How the offline runs are driven and recorded; loading the locked dataset |
| `drywall_sim/iql.py` | Values, weights and policy training for stage 7 |
| `scripts/final_evaluation.py`, `final_report.py` | The final test, and its table, intervals and chart |
| `scripts/` | Reach check, videos, stage 4 dataset, diagnosis, reports |
| `tests/` | Tests 1-4: stage 1. Tests 5-7: reward ranking, 100 script runs, endings and rules. Test 8: data leakage. Test 9: conversion. Test 10: cloning. Test 11: corrections set. Test 12: second round. Test 13: offline dataset. Test 14: IQL and the stage 7 comparison. Test 15: final test |

## Simulator actions (stage 1)

`step([dx, dy, dz, rx, ry, rz, grip])` runs 0.1 s (50 physics steps of 2 ms). Movements are in the
tool's own axes, relative to the last commanded pose, and capped at 25 mm and 6 deg. `grip > 0.5` asks
to attach; anything else releases.
Policies do not use this directly; they use `DrywallTask` below.

## The task (stage 2)

`obs, reward, terminated, truncated, info = DrywallTask().step(action)`, 6 numbers in [-1, 1], 10 times a second.

**What the simulator provides (31 numbers)**

The final policies read the first 25; they do not see the previous action. IQL's value networks see all 31, during training
only.

| Value | Size | How a real robot gets it |
|---|---|---|
| Tool pose relative to target | 9 | Joint sensors for the tool, a calibrated camera for the target |
| Panel pose relative to tool | 9 | Camera before attaching; nearly constant afterwards |
| Attached or not | 1 | Vacuum pressure sensor |
| Commanded minus actual tool pose | 6 | The controller knows both |
| Previous action | 6 | Known |

Each pose is 3 position numbers (metres) and 6 rotation numbers (two columns of the rotation matrix).
In the simulator these values are exact; on a robot the camera-based ones would be noisy.

**What is only in `info`**

| Value | On a real robot |
|---|---|
| Wall force, weld force and torque | Rough estimate from joint torques, or a wrist force sensor |
| Touching the wall | Inferred from a jump in that force |
| Largest gap to the wall | Rough estimate from a depth camera |
| Which objects touch, exact contact forces, `clean` | Simulator only |

**Endings** (`info["ending"]`): `success`, `timeout`, or a failure: `wall_force`, `weld_broken`, `robot_hit`, `dropped`.

**Re-scoring saved data:** store `info["reward_raw"]` for every step, then call `reward.score(raw, RewardWeights(...))`.

## How the inverse kinematics (IK) works

You say where the tool should be; the arm only understands seven joint angles. IK finds the angles.

1. Compute where the tool is for the current angles, and how far that is from the goal.
2. Compute the Jacobian: a 6x7 table saying how the tool moves when each joint turns a little.
3. Solve for the small joint change that best removes the error. "Damping" makes it prefer a slightly
   imperfect answer over a huge joint swing, which matters when the arm is nearly stretched out.
4. Seven joints but only six pose numbers leaves one spare freedom. Use it to drift towards the rest posture.
5. Clip to the joint limits and repeat until within 0.1 mm.

It works like gradient-based optimization (a Gauss-Newton step) on pose error, started from the last
solution so that the arm moves smoothly. It runs on a private copy of the robot. It knows nothing about obstacles.

## How the weld works

- **Attach:** allowed only within 10 mm and 10 deg of the panel's grab point. It stores the current offset
  between tool and panel and tells MuJoCo to keep it. Since that offset is already true, nothing jumps.
- **Measure:** every 2 ms, MuJoCo works out the force needed to keep the offset. The code converts this into
  one force and one torque at the tool tip. At rest it reads 9.81 N, the panel's weight.
- **Break:** if either is over its limit (60 N, 5 Nm), the weld switches off at once and the panel falls.
- **Fixture:** the same weld between panel and world, with no limit. At release it switches on only if the panel
  is within 20 mm / 5 deg of the target, touching the wall, and nowhere more than 3 mm from it.

## Known limits

- A weld never slips, peels or leaks like a real suction cup. The 60 N and 5 Nm limits are estimates.
- The panel is perfectly rigid, and lighter than real drywall.
- The controller must know the panel's mass roughly. With the controller assuming 1 kg, 0.7 and 1.3 kg panels
  were placed but a 2 kg panel was not. Update `payload_estimate` when changing `panel_mass`.
- The lead cap limits steady pushing, not impact: a bare tool hitting the wall at 30 mm/s still peaks near 85 N.
- Under a steady downward pull of about 45 N the arm gives way before the weld's static load reaches 60 N; the
  resulting jerk then breaks the weld.
- The waypoint script reads the exact panel pose and wall force from the simulator.

## External code, models and data

| What | Used for | Licence |
|---|---|---|
| [MuJoCo](https://mujoco.org/) 4.2.0 | Physics and pictures | Apache 2.0 |
| Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), commit `0b8773ab17a2472e819ac366cd9f73d4df352435`, an unmodified subset in `third_party/franka_emika_panda` | The robot arm | Apache 2.0, see its LICENSE |
| [PyTorch](https://pytorch.org/) 2.16.0, CPU version | Training the networks | See its package |
| NumPy, SciPy, Matplotlib, Pillow, ImageIO with FFmpeg, pytest, pytest-xdist; exact versions in `requirements.txt` | Numbers, charts, videos, tests | See each package |
| "Cup Arrangement in the Wild", 200 randomly drawn recordings, from [umi-data.github.io](https://umi-data.github.io/) ([file](https://real.stanford.edu/umi/data/zarr_datasets/cup_in_the_wild.zarr.zip)) | Only to measure how people move their hands (tool path and grip width). **Nothing was trained on it and it is not included here.** Numbers: `outputs/umi_human_movement.json` | Listed as MIT |

No pretrained model was used: all networks here start from random numbers and learn only from data made in this simulator.

**Methods from papers, written here from scratch**

- Chi, Xu, Pan, Cousineau, Burchfiel, Feng, Tedrake, Song: *Universal Manipulation Interface: In-The-Wild Robot
  Teaching Without In-The-Wild Robots*, RSS 2024, [arXiv:2402.10329](https://arxiv.org/abs/2402.10329)
- Kostrikov, Nair, Levine: *Offline Reinforcement Learning with Implicit Q-Learning*, 2021,
  [arXiv:2110.06169](https://arxiv.org/abs/2110.06169)

No outside IQL or UMI code was used. The IQL implementation is in `drywall_sim/iql.py` and follows the paper.
