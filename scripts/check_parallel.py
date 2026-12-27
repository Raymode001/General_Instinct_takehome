"""Do several processes give exactly the one-process results? 10 validation starts, final BC policy. Also times both."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from drywall_sim.seeds import GROUPS
from evaluate_bc import one

NAME, WORKERS = "corrections_a1_noprev_s2", os.cpu_count() - 2

if __name__ == "__main__":
    jobs = [("bc2", NAME, s) for s in GROUPS["validation"][:10]]
    out, seconds = [], []
    for n, order in ((1, jobs), (WORKERS, jobs[::-1])):       # reversed: the order must not matter either
        t0 = time.time()
        with ProcessPoolExecutor(n) as ex:
            rows = list(ex.map(one, order))
        seconds.append(time.time() - t0)
        out.append(json.loads(json.dumps(sorted(rows, key=lambda r: r["seed"]), default=lambda x: x.item())))
    saved = json.loads((ROOT / f"outputs/bc2/{NAME}.json").read_text())[:10]
    print(f"{os.cpu_count()} logical cores, {WORKERS} processes")
    print("same as one process, every number:", out[0] == out[1], "| same as the saved evaluation:", out[0] == saved)
    print(f"one process {seconds[0]:.0f} s, {WORKERS} processes {seconds[1]:.0f} s: {seconds[0]/seconds[1]:.1f} times faster")
