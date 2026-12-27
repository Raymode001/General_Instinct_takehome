"""Why does cloning fall short? Diagnosis only: nothing here is used for training or for choosing a version."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.bc import Policy, split_runs
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_data import load_bc_runs


def trace(job):
    """Positions of the tool relative to the grab point along one run. `script`: actions to play instead of a policy."""
    name, seed, handover = job
    task, run = DrywallTask(), None
    if handover is not None:
        run = next(r for r in load_bc_runs() if int(r["seed"]) == seed)
    policy = Policy(ROOT / f"policies/bc/{name}.pt")
    obs, D, A = task.reset(seed), [], []
    policy.reset()
    while task.ending is None:
        k = task.steps
        if run is not None and k < handover:
            a = run["actions"][k]
        else:
            a = policy.act(obs)
        obs, _, _, _, info = task.step(a)
        D.append(np.r_[task.sim.grab_error()[0] * 1e3, info["attach_error"] is not None, task.lifted, info["wall_force_peak"] > 0])
        A.append(np.linalg.norm(a[:3]) * 25)
    return seed, handover, task.ending, np.array(D), np.array(A)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "a1_prev_s0"
    runs, _stop = split_runs(load_bc_runs())
    pick = runs[:10]
    jobs = []
    for r in pick:
        lifted = int(np.flatnonzero((r["obs"][:, 18] > .5))[0])
        released = len(r["actions"]) - 25
        jobs += [(name, int(r["seed"]), h) for h in (10**6, 0, lifted + 15, released - 40)]
    with ProcessPoolExecutor(2) as ex:
        got = list(ex.map(trace, jobs))
        val = list(ex.map(trace, [(name, s, None) for s in GROUPS["validation"][:20]]))
    for i, label in enumerate(("recorded actions only (must succeed)", "policy from the start", "recorded until 1.5 s after attaching, then policy",
                               "recorded until 4 s before the release, then policy")):
        g = got[i::4]
        print(f"{label}: success {sum(x[2] == 'success' for x in g)}/{len(g)}, endings {[x[2] for x in g]}, touched wall {sum(bool(x[3][:,3].any()) for x in g)}")
    print("validation starts: closest to the grab point (mm), and there the commanded move per step (mm), seconds")
    for s, _, e, D, A in val:
        i = int(np.argmin(np.where(D[:, 1] > 0, 1e9, D[:, 0]))) if (D[:, 1] == 0).any() else 0
        print(f"  {s} {e:12s} closest {D[i,0]:6.1f} mm at {i/10:4.1f} s, move {A[i]:.2f} mm; last 5 s mean move {A[-50:].mean():.2f} mm, end distance {D[-1,0]:.0f} mm")
