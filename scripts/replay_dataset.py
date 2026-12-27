"""Stage 4: convert the saved recordings and replay them, one method at a time.

replay_dataset.py METHOD...   Writes data/replays/METHOD/GROUP/SEED.npz (successes AND failures, with
rewards) and outputs/stage4_replay_METHOD.json. No effect size, limit or seed differs between methods.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import Rejected, convert
from drywall_sim.umi_data import METHODS, load_recording
from drywall_sim.umi_replay import RobotSheet, replay

WORKERS = 6


def one(job):
    method, group, seed = job
    how, task = METHODS[method], DrywallTask()
    rec = load_recording(ROOT / "data/umi" / group / str(seed))
    row = dict(seed=seed)
    try:
        c = convert(rec, RobotSheet(task.sim), **how["convert"])
    except Rejected as e:
        return row | dict(status="rejected", reason=e.reason, detail=e.detail)
    r = replay(task, seed, c, how["recover"])
    out = ROOT / "data/replays" / method / group
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{seed}.npz", obs=r["obs"], actions=r["actions"], reward=r["reward"], ending=r["ending"],
                        clean=r["clean"], success=r["ending"] == "success", seed=seed, group=group, method=method,
                        instruction=rec.instruction, human_grip=c.grip, **{f"raw_{k}": v for k, v in r["raw"].items()})
    human = [int(x[0]) if len(x) else None for x in (np.flatnonzero(c.grip > 0), np.flatnonzero(np.diff(c.grip) < 0) + 1)]
    return row | dict(status="replayed", stats=c.stats, human_attach_step=human[0], human_release_step=human[1],
                      **{k: v for k, v in r.items() if k not in ("obs", "actions", "raw", "reward")})


def main(methods):
    with ProcessPoolExecutor(WORKERS) as ex:
        for method in methods:
            t0, results = time.time(), {}
            for group in ("recordings", "recordings_bad", "recordings_high_error"):
                rows = results[group] = list(ex.map(one, [(method, group, s) for s in GROUPS[group]]))
                print(f"{method}, {group}: accepted {sum(r['status'] == 'replayed' for r in rows)}/{len(rows)}, "
                      f"success {sum(r.get('ending') == 'success' for r in rows)}, {time.time()-t0:.0f} s", flush=True)
            (ROOT / f"outputs/stage4_replay_{method}.json").write_text(json.dumps(results, indent=1, default=lambda x: x.item()))


if __name__ == "__main__":
    main(sys.argv[1:] or list(METHODS))
