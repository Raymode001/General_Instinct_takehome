"""Makes the corrections set: 264 disturbed, successful replays of the 66 training recordings.

Each run gets four copies, in four of the five cases. Only clean successes are kept; a failed copy is
tried again with new random numbers, up to 10 times. Writes data/corrections/SEED_CASE.npz and outputs/bc/corrections.json.
make_corrections.py [N]   N: only the first N copies, nothing saved (a trial)
"""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.corrections import CASES, disturbed_replay
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import convert
from drywall_sim.umi_data import BC_METHOD, METHODS, load_recording
from drywall_sim.umi_replay import RobotSheet

OUT, TRIES = ROOT / "data/corrections", 10


def one(job):
    seed, case, save = job
    task = DrywallTask()
    conv = convert(load_recording(ROOT / f"data/umi/recordings/{seed}"), RobotSheet(task.sim), **METHODS[BC_METHOD]["convert"])
    tried = []
    for attempt in range(TRIES):
        r = disturbed_replay(task, seed, conv, case, attempt)
        tried.append(r["why"])
        if r["ok"]:
            if save:
                np.savez_compressed(OUT / f"{seed}_{case}.npz", seed=seed, group="recordings", case=case, attempt=attempt, **r["data"])
            break
    return dict(seed=seed, case=case, kept=r["ok"], tried=tried, events=r["events"], steps=r["steps"], unused=int((~r["data"]["use"]).sum()))


def main(n=None):
    t0, runs = time.time(), json.loads((ROOT / "policies/bc/split.json").read_text())["train"]
    jobs = [(s, c, n is None) for i, s in enumerate(runs) for c in CASES if c != i % 5 + 1]
    if n is None:
        OUT.mkdir(parents=True, exist_ok=True)
        assert not list(OUT.glob("*.npz")), "remove the old set first"
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs[:n]))
        # A copy that never succeeds is replaced by the same case from a training run that had skipped it.
        spare = {c: [s for i, s in enumerate(runs) if i % 5 + 1 == c] for c in CASES}
        rows += list(ex.map(one, [(spare[r["case"]].pop(0), r["case"], n is None) for r in rows if not r["kept"]]))
    if n is None:
        (ROOT / "outputs/bc/corrections.json").write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
    for c, name in CASES.items():
        mine = [r for r in rows if r["case"] == c]
        why = Counter(w for r in mine for w in r["tried"])
        first = sum(r["tried"][0] == "kept" for r in mine)
        print(f"{c} {name:25s} kept {why.pop('kept', 0)}/{len(mine)}, first try {first}, attempts {sum(len(r['tried']) for r in mine)}, failed attempts {dict(why)}")
    print(f"total kept {sum(r['kept'] for r in rows)}, steps {sum(r['steps'] for r in rows if r['kept'])}, "
          f"of which not to be learned {sum(r['unused'] for r in rows if r['kept'])}, {time.time()-t0:.0f} s")
    print("given up:", [(r["seed"], r["case"], dict(Counter(r["tried"]))) for r in rows if not r["kept"]])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
