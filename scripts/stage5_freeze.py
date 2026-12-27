"""Is the policy stuck because it copies its previous action? Diagnosis only, 20 validation starts per policy.

stage5_freeze.py [bc2/NAME ...]   Default: the main version of round 1, 3 training seeds, plus numbers on its data.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.bc import Policy
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_data import load_bc_runs


def one(job):
    """Run until the policy has asked for under 0.2 mm per step for 2 s before attaching, then change one input."""
    name, seed = job
    task, p, still = DrywallTask(), Policy(ROOT / f"policies/{name}.pt"), 0
    obs = task.reset(seed)
    p.reset()
    while task.ending is None and task.steps < 200:
        a = p.act(obs)
        obs, _, _, _, info = task.step(a)
        still = still + 1 if np.linalg.norm(a[:3]) * 25 < 0.2 and info["attach_error"] is None else 0
        if still == 20:
            gap = task.sim.grab_error()[0] * 1e3
            fake = obs.copy()
            fake[25:31] = [0, 0, 0.08, 0, 0, 0]        # "you just moved 2 mm forward", all else unchanged
            now, moved = p.act(obs), p.act(fake)
            return name, seed, gap, now[2] * 25, moved[2] * 25
    return name, seed, None, None, None


if __name__ == "__main__":
    names = sys.argv[1:] or [f"bc/a1_prev_s{k}" for k in range(3)]
    jobs = [(n, s) for n in names for s in GROUPS["validation"][:20]]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    for group in dict.fromkeys(re.sub(r"_s\d$", "", n) for n in names):
        mine = [r for r in rows if re.sub(r"_s\d$", "", r[0]) == group]
        f = np.array([r[2:] for r in mine if r[2] is not None], float).reshape(-1, 3)
        print(f"{group}: frozen before attaching in {len(f)} of {len(mine)} runs", end="")
        if len(f):
            print(f", {np.median(f[:,0]):.0f} mm from the grab point (median; {f[:,0].min():.0f} to {f[:,0].max():.0f})")
            print(f"    forward move asked for {np.median(f[:,1]):+.2f} mm per step; told that it just moved 2 mm forward: {np.median(f[:,2]):+.2f}"
                  + ("" if "noprev" not in group else "  (this version does not see it)"), end="")
        print()
    if sys.argv[1:]:
        sys.exit()
    near = slow = steps = 0
    for r in load_bc_runs():
        o, a = r["obs"][:-1], r["actions"]
        d = np.linalg.norm(o[:, 9:12] - [0, 0, 0.005], axis=1)
        m = (o[:, 18] < .5) & (d < 0.025) & (d > 0.005) & (np.arange(len(a)) < 90)
        near += m.sum(); slow += (np.linalg.norm(a[m, :3], axis=1) * 25 < 0.5).sum(); steps += len(a)
    print(f"training data 5-25 mm before the grab point: {near} of {steps} steps ({near/steps:.1%}), {slow/near:.0%} of them nearly still (under 0.5 mm)")
