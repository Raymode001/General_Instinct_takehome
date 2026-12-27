"""Stage 7 training, on the locked dataset only. Seeds 1, 2, 3 belong to BC checkpoints s0, s1, s2.

train_offline.py critic:TAU:SEED ...      -> policies/iql/critic_tTAU_sSEED.pt
train_offline.py all:SEED success:SEED iql:TAU:BETA:SEED ...  -> policies/iql/NAME_sSEED_c1..4.pt
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim import iql
from drywall_sim.offline_data import load_offline, load_runs

OUT = ROOT / "policies/iql"


def bc_checkpoint(seed):
    return torch.load(ROOT / f"policies/bc2/corrections_a1_noprev_s{seed - 1}.pt", weights_only=True)


def one(job):
    torch.set_num_threads(1)
    t0, (kind, *x) = time.time(), job.split(":")
    seed = int(x[-1])
    bc, data = bc_checkpoint(seed), load_offline("train")
    if kind == "critic":
        t = iql.prepare(data, bc["scale"])
        c, log = iql.train_critic(t, float(x[0]), seed)
        v, q = iql.judge(c, t)
        torch.save(c.state() | dict(tau=float(x[0]), seed=seed, log=log), OUT / f"critic_t{x[0]}_s{seed}.pt")
        np.savez(OUT / f"judged_t{x[0]}_s{seed}.npz", v=v, q=q)
        return f"{job}: {time.time()-t0:.0f} s, log (step, V loss, Q loss, mean V in points) " + " ".join(f"({a//1000}k {b:.4f} {d:.4f} {e:.1f})" for a, b, d, e in log[::3])
    if kind == "success":
        good = np.array([r["ending"] == "success" for r in load_runs()])[data["run"]]
        data = {k: a[good] for k, a in data.items()}
    t = iql.prepare(data, bc["scale"])
    w, name = np.ones(len(data["reward"]), np.float32), kind
    if kind == "iql":
        z = np.load(OUT / f"judged_t{x[0]}_s{seed}.npz")
        w, name = iql.weights(z["v"], z["q"], float(x[1])), f"iql_t{x[0]}_b{x[1]}"
    for k, f in enumerate(iql.continue_policy(bc, t, w, seed), 1):
        torch.save(f | dict(method=name), OUT / f"{name}_s{seed}_c{k}.pt")
    return f"{job}: {len(w)} moves, {time.time()-t0:.0f} s"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(6)) as ex:
        for line in ex.map(one, sys.argv[1:]):
            print(line, flush=True)
