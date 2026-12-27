# Drywall placement: simulator, task, synthetic UMI recordings cloning, offline data and offline RL (stages 1-7)

A Franka Panda picks a 0.6 x 0.4 m panel off a rack and places it flush on a wall, in MuJoCo.
Where things stand: [STATUS.md](STATUS.md). Reasons for the choices: [DECISIONS.md](DECISIONS.md).

## Run it (Windows, developed on Python 3.11.3)

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python scripts\reach_check.py     # can the arm do the whole path?
.venv\Scripts\python -m pytest -n 6             # all tests, a few minutes
.venv\Scripts\python scripts\report.py          # the numbers from that test run
.venv\Scripts\python scripts\make_video.py      # outputs\test3_scripted_placement.mp4
```

Stage 4 (about 15 minutes):

```
.venv\Scripts\python scripts\make_umi_dataset.py recordings_bad recordings_high_error recordings
.venv\Scripts\python scripts\replay_dataset.py                 # four methods, 100 recordings each
.venv\Scripts\python scripts\stage4_gap_check.py blind         # lost movement; also recover_steady
.venv\Scripts\python scripts\stage4_report.py
.venv\Scripts\python scripts\stage4_figures.py
```

Stage 5, behavioural cloning (policy files are in `policies/bc`):

```
.venv\Scripts\python scripts\train_bc.py a1_prev:0 a1_noprev:0 a8_prev:0 a8_noprev:0    # VERSION:TRAINING SEED
.venv\Scripts\python scripts\evaluate_bc.py a1_prev_s0                                 # 100 validation starts
.venv\Scripts\python scripts\stage5_report.py
```

Second round (the sets are saved; `make_corrections.py` and `make_more.py` remake them):

```
.venv\Scripts\python scripts\train_bc2.py corrections:a1_noprev:2                      # SET:VERSION:TRAINING SEED
.venv\Scripts\python scripts\evaluate_bc.py --round2 corrections_a1_noprev_s2
.venv\Scripts\python scripts\stage5_round2_report.py
```

Stage 6, offline dataset (locked in `data/offline`; to rebuild it, delete `LOCK.json` first):

```
.venv\Scripts\python scripts\make_offline.py B      # also C, D, and the extra runs C2, D2
.venv\Scripts\python scripts\build_offline.py
.venv\Scripts\python scripts\offline_report.py
.venv\Scripts\python scripts\train_offline.py critic:0.7:1          # stage 7; then checks, policies, driving, report
.venv\Scripts\python scripts\iql_checks.py 1
.venv\Scripts\python scripts\train_offline.py all:1 success:1 iql:0.7:10:1
.venv\Scripts\python scripts\evaluate_iql.py iql/iql_t0.7_b10_s1_c3
.venv\Scripts\python scripts\stage7_report.py report
```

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
| `scripts/` | Reach check, videos, stage 4 dataset, diagnosis, reports |
| `tests/` | Tests 1-4: stage 1. Tests 5-7: reward ranking, 100 script runs, endings and rules. Test 8: data leakage. Test 9: conversion. Test 10: cloning. Test 11: corrections set. Test 12: second round. Test 13: offline dataset. Test 14: IQL and the stage 7 comparison |

## Simulator actions (stage 1)

`step([dx, dy, dz, rx, ry, rz, grip])` runs 0.1 s (50 physics steps of 2 ms). Movements are in the
tool's own axes, relative to the last commanded pose, and capped at 25 mm and 6 deg. `grip > 0.5` asks
to attach; anything else releases.
Policies do not use this directly; they use `DrywallTask` below.

## The task (stage 2)

`obs, reward, terminated, truncated, info = DrywallTask().step(action)`, 6 numbers in [-1, 1], 10 times a second.

**What the policy sees (31 numbers)**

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
- The lead cap limits steady pushing, not impact: a bare tool hitting the wall at 30 mm/s still peaks near 92 N.
- Under a steady downward pull of about 45 N the arm gives way before the weld's static load reaches 60 N; the
  resulting jerk then breaks the weld.
- The waypoint script reads the exact panel pose and wall force from the simulator.

## External code

Robot model: `third_party/franka_emika_panda`, an unmodified subset of
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at commit
`0b8773ab17a2472e819ac366cd9f73d4df352435` (see its LICENSE). Written with an AI coding assistant.

Hand movement was measured on 200 randomly drawn recordings of "Cup Arrangement in the Wild" (only tool path and grip
width; nothing was trained on it and it is not included here):

- Chi, Xu, Pan, Cousineau, Burchfiel, Feng, Tedrake, Song: *Universal Manipulation Interface: In-The-Wild Robot
  Teaching Without In-The-Wild Robots*, RSS 2024, [arXiv:2402.10329](https://arxiv.org/abs/2402.10329)
- Data: [cup_in_the_wild.zarr.zip](https://real.stanford.edu/umi/data/zarr_datasets/cup_in_the_wild.zarr.zip),
  listed as MIT at [umi-data.github.io](https://umi-data.github.io/)
- Script: `scripts/measure_umi.py`; numbers: `outputs/umi_human_movement.json`
