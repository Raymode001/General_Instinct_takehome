"""How far does the commanded tool pose drift from the planned one in the replays, and what discards the movement?

stage4_gap_check.py [METHOD]   Measurement only (default: blind). Writes outputs/stage4_gap_check_METHOD.json, prints a summary.
Every step's loss = requested move minus the move that remained in the robot's command. It is split into:
  speed  the joint speed limit scaled the step down, or IK fell short (known before the step runs)
  cap    the rest: the lead cap pulled the command back during the step
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.env import JOINT_SPEED
from drywall_sim.geometry import angle, compose, rotvec_to_mat
from drywall_sim.home import HOME_Q
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import convert
from drywall_sim.umi_data import METHODS, load_recording
from drywall_sim.umi_replay import RobotSheet, next_action, replay

PLACES = ("before attach", "on rack", "carrying", "at wall")


def one(job):
    method, seed = job
    how, task = METHODS[method], DrywallTask()
    s, robot = task.sim, RobotSheet(task.sim)
    c = convert(load_recording(ROOT / "data/umi/recordings" / str(seed)), robot, **how["convert"])
    rows, prev = [], dict(q=HOME_Q.copy(), off_rack=False)

    def note(k, info):
        before, sim = s.ik.fk(prev["q"]), info["sim"]
        if how["recover"]:
            a = next_action(before, c.poses[min(k, len(c.poses) - 1)], task.scale) * task.scale
        else:
            a = c.actions[k - 1] if k <= len(c.actions) else np.zeros(6)
        goal = compose(before, (a[:3], rotvec_to_mat(a[3:])))
        q, _, _ = s.ik.solve(goal, prev["q"], tol_pos=1e-7, tol_rot=1e-7)
        frac = min(1.0, float(np.min(JOINT_SPEED * s.cfg.control_dt / np.maximum(np.abs(q - prev["q"]), 1e-12))))
        allowed, now = s.ik.fk(prev["q"] + frac * (q - prev["q"])), s.command_pose()
        touch = sim["contacts"]
        wall, rack = ("panel", "wall") in touch, ("panel", "rack") in touch
        held = info["attach_error"] is not None
        prev["off_rack"] |= held and not rack
        place = 0 if not held else 3 if wall else 2 if prev["off_rack"] else 1
        plan = c.poses[min(k, len(c.poses) - 1)]
        panel, target = s.panel_pose()[0], s.target[0]
        rows.append([k, place, sim["lead_capped"],
                     *(now[0] - plan[0]) * 1e3, np.rad2deg(angle(now[1], plan[1])),
                     np.linalg.norm(allowed[0] - goal[0]) * 1e3, np.rad2deg(angle(allowed[1], goal[1])),
                     np.linalg.norm(now[0] - allowed[0]) * 1e3, np.rad2deg(angle(now[1], allowed[1])),
                     *(panel - target) * 1e3, sim["weld_torque"], info["wall_force_peak"], info["fixture_on"]])
        prev["q"] = s.q_cmd.copy()

    r = replay(task, seed, c, how["recover"], note)
    return dict(seed=seed, ending=r["ending"], attach_step=r["attach_step"], rows=[[round(float(x), 4) for x in y] for y in rows])


COLS = "k place capped gx gy gz gdeg speed_mm speed_deg cap_mm cap_deg px py pz torque wall fixed".split()


def auc(x, bad):
    """Chance that a random failure has a larger x than a random success. 0.5 = no information."""
    a, b = np.array(x)[bad], np.array(x)[~bad]
    return float(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))


def main(method):
    with ProcessPoolExecutor(6) as ex:
        runs = list(ex.map(one, [(method, s) for s in GROUPS["recordings"]]))
    (ROOT / f"outputs/stage4_gap_check_{method}.json").write_text(json.dumps(dict(columns=COLS, runs=runs)))
    old = {r["seed"]: r["ending"] for r in json.loads((ROOT / f"outputs/stage4_replay_{method}.json").read_text())["recordings"]}
    print("endings equal to the saved run:", sum(old[r["seed"]] == r["ending"] for r in runs), "of", len(runs))
    A = [np.array(r["rows"]) for r in runs]
    ix = {n: i for i, n in enumerate(COLS)}
    bad = np.array([r["ending"] != "success" for r in runs])
    print("\nMovement discarded per run: median / largest. Sum over steps of the lost length, mm and deg")
    for p, name in enumerate(PLACES):
        v = lambda c: np.array([a[(a[:, ix["place"]] == p) & (a[:, ix["fixed"]] == 0), ix[c]].sum() for a in A])
        capped = sum(int(a[a[:, ix["place"]] == p, ix["capped"]].sum()) for a in A)
        n = sum(int((a[:, ix["place"]] == p).sum()) for a in A)
        print(f"  {name:14s} cap {np.median(v('cap_mm')):6.1f} / {v('cap_mm').max():6.1f} mm, {np.median(v('cap_deg')):5.2f} / {v('cap_deg').max():5.2f} deg"
              f" | speed limit/IK {v('speed_mm').max():.2f} mm, {v('speed_deg').max():.2f} deg | steps capped {capped}/{n}")

    def gap_at(a, i):
        return np.r_[np.linalg.norm(a[i, ix["gx"]:ix["gz"] + 1]), a[i, ix["gdeg"]], a[i, ix["gz"]]]
    moments = {}
    moments["just before attach"] = [gap_at(a, max(0, int((a[:, 1] == 0).sum()) - 1)) for a in A]
    left = [np.flatnonzero(a[:, 1] >= 2) for a in A]
    moments["on leaving the rack"] = [gap_at(a, f[0]) if len(f) else None for a, f in zip(A, left)]
    hit = [np.flatnonzero(a[:, 1] == 3) for a in A]
    moments["step before wall contact"] = [gap_at(a, f[0] - 1) if len(f) else None for a, f in zip(A, hit)]
    print("\nGap commanded minus planned pose, and whether it predicts failure (0.5 = no, 1 = perfectly)")
    for name, g in moments.items():
        ok = np.array([x is not None for x in g])
        G, b = np.array([x for x in g if x is not None]), bad[ok]
        print(f"  {name:25s} n={len(G):3d}  all {np.median(G[:,0]):5.1f} mm median, {G[:,0].max():5.1f} max, {np.median(G[:,1]):.2f} deg, height {np.median(G[:,2]):+.1f} mm"
              f" | success {np.median(G[~b,0]):5.1f} mm {np.median(G[~b,1]):.2f} deg | failure {np.median(G[b,0]):5.1f} mm {np.median(G[b,1]):.2f} deg"
              f" | predicts: mm {auc(G[:,0], b):.2f}, deg {auc(G[:,1], b):.2f}")
    # The last step of a failed run is cut short by the ending itself, so its gap says nothing.
    away = [np.linalg.norm(a[:-1, ix["gx"]:ix["gz"] + 1], axis=1)[a[:-1, 1] < 3] for a in A]
    gap = np.array([g.max() for g in away])
    print("\nLargest gap before the wall, and how those runs ended")
    for lo, hi in ((0, 1), (1, 20), (20, 1000)):
        sel = (gap >= lo) & (gap < hi)
        print(f"  {lo:3d} to {hi:4d} mm: {sel.sum():3d} runs, {(~bad[sel]).sum()} succeeded")
    print("  runs over 1 mm:", ", ".join(f"{r['seed']} ({g:.0f} mm, {r['ending']})" for r, g in zip(runs, gap) if g >= 1))
    print("\nEnding by where it happened, runs:")
    for e in sorted(set(r["ending"] for r in runs)):
        sel = [i for i, r in enumerate(runs) if r["ending"] == e]
        print(f"  {e:12s}", {PLACES[int(p)]: sum(int(A[i][-1, 1]) == p for i in sel) for p in range(4) if any(int(A[i][-1, 1]) == p for i in sel)})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "blind")
