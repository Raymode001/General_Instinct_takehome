"""Stage 7: run policies on the 100 validation_2 starts. evaluate_iql.py POLICY...   e.g. iql/all_s1_c2 bc2/corrections_a1_noprev_s0
Writes outputs/iql/NAME.json. Only results are saved, never the runs."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.evaluate import POINTS, rollout
from drywall_sim.seeds import GROUPS

OUT = ROOT / "outputs/iql"


def one(job):
    import torch
    from drywall_sim.bc import Policy
    from drywall_sim.task import DrywallTask
    torch.set_num_threads(1)
    name, seed = job
    return rollout(DrywallTask(), Policy(ROOT / f"policies/{name}.pt"), seed)


if __name__ == "__main__":
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    t0, starts, names = time.time(), GROUPS["validation_2"], sys.argv[1:]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        first = {n: json.loads(p.read_text()) for n in names if (p := OUT / f"parts/{n.split('/')[1]}_first50.json").exists()}
        # first 50 starts of every policy, then the other 50: if time runs out, all have had the same starts
        jobs = [(n, h, [ex.submit(one, (n, s)) for s in starts[h * 50:h * 50 + 50]]) for h in (0, 1) for n in names if h or n not in first]
        for name, half, futures in jobs:
            rows, short = first.pop(name, []) + [f.result() for f in futures], name.split("/")[1]
            out = OUT / (f"{short}.json" if half else f"parts/{short}_first50.json")
            out.write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
            if not half:
                first[name] = rows
            print(name, f"{len(rows)} starts, placed", sum(r["ending"] == "success" for r in rows),
                  {p: sum(r["reached"][p] is not None for r in rows) for p in POINTS}, f"{time.time()-t0:.0f} s", flush=True)
