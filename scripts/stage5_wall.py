"""What is different when a policy touches the wall? Diagnosis only. stage5_wall.py [bc2/NAME ...]  Also shows the training runs."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask


def one(job):
    """State at the first touch, and what follows. For "data" the recorded actions are played."""
    import torch
    from drywall_sim.bc import Policy
    from drywall_sim.umi_data import load_bc_runs
    torch.set_num_threads(1)
    name, seed = job
    task = DrywallTask()
    obs, k, first = task.reset(seed), 0, None
    if name == "data":
        acts = next(r for r in load_bc_runs() if int(r["seed"]) == seed)["actions"]
        act = lambda o: acts[k]
    else:
        act = Policy(ROOT / f"policies/{name}.pt").act
    s, before, speed = task.sim, s_err(task), 0.0
    while task.ending is None:
        a = act(obs)
        held = s.weld.active
        obs, _, _, _, info = task.step(a)
        k += 1
        if first is None and held and ("panel", "wall") in info["sim"]["contacts"]:
            first = [*before, speed, k]
        speed, before = float(np.linalg.norm(a[:3]) * 25), s_err(task)
    return name, first and [*first, task.steps - first[-1], task.ending == "success"]


def s_err(task):
    p, R = task.sim.panel_pose()
    T = task.sim.target
    side = float(np.linalg.norm((p - T[0])[1:]) * 1e3)
    return side, float(np.rad2deg(np.arccos(np.clip(R[:, 2] @ T[1][:, 2], -1, 1))))


if __name__ == "__main__":
    import json
    names = sys.argv[1:]
    jobs = [("data", s) for s in json.loads((ROOT / "policies/bc/split.json").read_text())["train"][:20]]
    jobs += [(n, s) for n in names for s in GROUPS["validation"][:40]]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    print("One step before the first touch, median (largest)")
    for n in ["data"] + names:
        x = np.array([r[1] for r in rows if r[0] == n and r[1]], float)
        f = lambda i: f"{np.median(x[:, i]):.1f} ({x[:, i].max():.1f})"
        print(f"  {n:32s} touched {len(x)}: off target along the wall {f(0)} mm | tilted against the wall {f(1)} deg | asked move {f(2)} mm per step | "
              f"steps until the end {f(4)}" if len(x) else f"  {n}: never touched")
