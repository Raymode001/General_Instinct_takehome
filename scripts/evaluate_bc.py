"""Run policies on the 100 validation starts. evaluate_bc.py [--round2] a1_prev_s0 ...  Writes outputs/bc/NAME.json (or bc2)"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.evaluate import POINTS, rollout
from drywall_sim.seeds import GROUPS

ROUND = "bc2" if "--round2" in sys.argv else "bc"
OUT = ROOT / "outputs" / ROUND


def one(job):
    import torch
    from drywall_sim.bc import Policy
    from drywall_sim.task import DrywallTask
    torch.set_num_threads(1)
    round_, name, seed = job
    return rollout(DrywallTask(), Policy(ROOT / f"policies/{round_}/{name}.pt"), seed)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seeds, t0 = GROUPS["validation"], time.time()
    with ProcessPoolExecutor(6) as ex:
        for name in [x for x in sys.argv[1:] if x != "--round2"]:
            rows = list(ex.map(one, [(ROUND, name, s) for s in seeds], chunksize=4))
            (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
            print(name, "success", sum(r["ending"] == "success" for r in rows),
                  {p: sum(r["reached"][p] is not None for r in rows) for p in POINTS}, f"{time.time()-t0:.0f} s", flush=True)
