"""The MORE set: new ordinary recordings, made, converted and replayed exactly like the first 100.

Goes through the seeds in order until 264 have succeeded. Failures on the way are kept too, for stage 6.
Writes data/more/SEED.npz and outputs/bc2/more.json.
"""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import Rejected, convert
from drywall_sim.umi_data import BC_METHOD, METHODS
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet, replay
from stage4_report import cause

NEEDED, OUT = 264, ROOT / "data/more"


def one(seed):
    truth, task, how = capture(seed), DrywallTask(), METHODS[BC_METHOD]
    if truth is None:
        return dict(seed=seed, status="script_failed"), None
    rec, _, _ = make_recording(truth, task.sim.cfg, HumanEffects())
    try:
        c = convert(rec, RobotSheet(task.sim), **how["convert"])
    except Rejected as e:
        return dict(seed=seed, status="rejected", reason=e.reason, detail=e.detail), None
    r = replay(task, seed, c, how["recover"])
    data = dict(obs=r["obs"], actions=r["actions"], reward=r["reward"], ending=r["ending"], clean=r["clean"], success=r["ending"] == "success",
                seed=seed, group="recordings_more", method=BC_METHOD, **{f"raw_{k}": v for k, v in r["raw"].items()})
    return dict(seed=seed, status="replayed", ending=r["ending"], clean=bool(r["clean"]), steps=r["steps"], cause=cause(r)), data


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    assert not list(OUT.glob("*.npz")), "the set exists already"
    t0, rows, ok = time.time(), [], 0
    ex = ProcessPoolExecutor(6)
    for row, data in ex.map(one, GROUPS["recordings_more"]):
        rows.append(row)
        if data:
            np.savez_compressed(OUT / f"{row['seed']}.npz", **data)
            ok += bool(data["success"])
        if ok == NEEDED:
            break
    ex.shutdown(cancel_futures=True)
    (ROOT / "outputs/bc2").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/bc2/more.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} recordings, accepted {sum(r['status'] == 'replayed' for r in rows)}, succeeded {ok}, "
          f"{dict(Counter(r.get('cause', r['status']) for r in rows))}, {time.time()-t0:.0f} s")
