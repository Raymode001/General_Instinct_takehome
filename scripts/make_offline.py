"""Stage 6: makes the new runs. make_offline.py B|C|D|C2|D2 [N]   With N: a trial of N runs, nothing is saved.
C2 and D2 are the extra runs at the wall: workable approaches, and rescues at the wall only.
Writes data/offline/build/KIND.npz (all runs end to end) and KIND.json (one row per run)."""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim import offline as off
from drywall_sim.seeds import GROUPS

BUILD = ROOT / "data/offline/build"
FINAL = [f"bc2/corrections_a1_noprev_s{k}" for k in range(3)]     # all three training seeds of the final version
FIRST, COUNT = dict(B=0, C=200, D=500, C2=2000, D2=2200), dict(B=200, C=300, D=200, C2=150, D2=150)
WORKERS = 6
MOST_BEFORE_ATTACHING = 120      # D: of the 200 rescues, so that the rack and the wall get their share


def one(job):
    import torch
    from drywall_sim.bc import Policy
    torch.set_num_threads(1)
    kind, seed = job
    rng = np.random.default_rng([seed, 6])
    task, hidden = off.varied_task(rng)
    rec = off.Recorder(task, seed)
    name = FINAL[seed % 3] if kind[0] != "C" else None
    if kind[0] == "C":
        how = off.varied_script(rec, rng, good=kind == "C2")
    elif kind == "D2":
        how = off.rescue(rec, Policy(ROOT / f"policies/{name}.pt"), rng, wall_only=True)
        if how["trouble"] is None:
            return dict(how=how), None
    else:
        how = (off.noisy_bc if kind == "B" else off.rescue)(rec, Policy(ROOT / f"policies/{name}.pt"), rng)
    r, data = rec.result()
    return dict(kind=kind[0], extra=len(kind) > 1, seed=seed, policy=name, steps=len(data["reward"]), **hidden, **r, how=how), data


def main(kind, n=None):
    t0, rows, runs, tried = time.time(), [], [], 0
    need = n or COUNT[kind]
    seeds = GROUPS["offline"][FIRST[kind]:FIRST[kind] + (1500 if kind[0] == "D" else need)]
    ex = ProcessPoolExecutor(WORKERS)
    for row, data in ex.map(one, [(kind, s) for s in seeds]):
        tried += 1
        if data is None:
            continue
        if row["how"].get("trouble") == "stuck before attaching" and len([r for r in rows if r["how"]["trouble"] == "stuck before attaching"]) == MOST_BEFORE_ATTACHING * need // COUNT[kind]:
            continue
        rows.append(row)
        runs.append(data)
        # D: runs that ended before the takeover are kept, but do not count as rescues
        if sum(kind[0] != "D" or r["how"]["trouble"] is not None for r in rows) == need:
            break
    ex.shutdown(cancel_futures=True)
    print(f"{kind}: {len(rows)} runs of {tried} made, {sum(r['steps'] for r in rows)} steps, {time.time()-t0:.0f} s", dict(Counter(r["cause"] for r in rows).most_common()))
    if kind[0] == "D":
        for tr in dict.fromkeys(r["how"]["trouble"] for r in rows):
            print("   ", tr, dict(Counter(r["cause"] for r in rows if r["how"]["trouble"] == tr).most_common()))
    if n is None:
        BUILD.mkdir(parents=True, exist_ok=True)
        np.savez(BUILD / f"{kind}.npz", **{k: np.concatenate([d[k] for d in runs]) for k in runs[0]})
        (BUILD / f"{kind}.json").write_text(json.dumps(rows, default=lambda x: x.item()))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
