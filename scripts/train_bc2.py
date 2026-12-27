"""Second and last BC round. train_bc2.py SET:VERSION:SEED...  SET is corrections or more. Writes policies/bc2/*.pt"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.bc import VERSIONS, samples, scaling, split_runs, train
from drywall_sim.umi_data import load_bc_runs, load_corrections, load_more

OUT = ROOT / "policies/bc2"
EXTRA = dict(corrections=load_corrections, more=load_more)


def data(which):
    """The 66 training runs plus the extra set, and the same 12 stopping runs as before."""
    base, stop = split_runs(load_bc_runs())
    return base + EXTRA[which](), stop


def one(job):
    which, name, seed = job.split(":")
    torch.set_num_threads(1)
    t0 = time.time()
    runs, stop = data(which)
    f = train(next(v for v in VERSIONS if v.name == name), int(seed), runs, stop) | dict(data=which)
    n = len(samples(runs, scaling(runs), f["chunk"])[0])
    torch.save(f, OUT / f"{which}_{name}_s{seed}.pt")
    e = f["best_epoch"]
    return (f"{which} {name} seed {seed}: {len(runs)} runs, {n} training examples, {len(f['log'])} rounds, best {e}, "
            f"error train {f['log'][e][0]:.4f} / 12 runs {f['log'][e][1]:.4f}, {time.time()-t0:.0f} s")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for line in ex.map(one, sys.argv[1:]):
            print(line, flush=True)
