"""Stage 5: train policies. train_bc.py VERSION:SEED...   e.g. a1_prev:0 a8_noprev:2. Writes policies/bc/*.pt"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.bc import VERSIONS, split_runs, train
from drywall_sim.umi_data import load_bc_runs

OUT = ROOT / "policies/bc"


def one(job):
    name, seed = job.split(":")
    torch.set_num_threads(1)
    t0 = time.time()
    f = train(next(v for v in VERSIONS if v.name == name), int(seed), *split_runs(load_bc_runs()))
    torch.save(f, OUT / f"{name}_s{seed}.pt")
    e = f["best_epoch"]
    return f"{name} seed {seed}: stopped after {len(f['log'])} rounds, best {e}, error train {f['log'][e][0]:.4f} / 12 runs {f['log'][e][1]:.4f}, {time.time()-t0:.0f} s"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = split_runs(load_bc_runs())
    (OUT / "split.json").write_text(json.dumps(dict(train=[int(r["seed"]) for r in a], stop=[int(r["seed"]) for r in b])))
    with ProcessPoolExecutor(4) as ex:
        for line in ex.map(one, sys.argv[1:]):
            print(line, flush=True)
