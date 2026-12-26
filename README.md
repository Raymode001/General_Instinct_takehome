# Drywall placement, stage 1: the simulator

A Franka Panda picks a 0.6 x 0.4 m panel off a rack and places it flush on a wall, in MuJoCo.
No reward, expert or learning code yet. Reasons for the choices: [DECISIONS.md](DECISIONS.md).

## Run it (Windows, Python 3.11)

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\reach_check.py     # can the arm do the whole path?
.venv\Scripts\python -m pytest -n 4             # all tests
.venv\Scripts\python scripts\report.py          # the numbers from that test run
.venv\Scripts\python scripts\make_video.py      # outputs\test3_scripted_placement.mp4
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
| `drywall_sim/script.py` | Drives that path through `step()` and checks for collisions |
| `scripts/` | Reach check, video, results summary |
| `tests/` | The four stage 1 tests, plus checks of the attach, fixture and cap rules |

## Action and observation

`step([dx, dy, dz, rx, ry, rz, grip])` runs 0.1 s (50 physics steps of 2 ms). Movements are in the
tool's own axes, relative to the last commanded pose, and capped at 25 mm and 6 deg. `grip > 0.5` asks
to attach; anything else releases. In the observation, `panel_*` and `target_*` are exact values that
a real robot would have to estimate from cameras.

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
