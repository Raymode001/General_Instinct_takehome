"""Remakes the failed tries of the corrections set, for stage 6 only. The kept set is not touched.

Every try is fixed by its seed, case and number, so it comes out as it did the first time (checked).
Writes data/corrections_failed/SEED_CASE_TRY.npz. BC never loads this folder.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.corrections import disturbed_replay
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import convert
from drywall_sim.umi_data import BC_METHOD, METHODS, load_recording
from drywall_sim.umi_replay import RobotSheet

OUT = ROOT / "data/corrections_failed"


def one(job):
    seed, case, k, why = job
    task = DrywallTask()
    conv = convert(load_recording(ROOT / f"data/umi/recordings/{seed}"), RobotSheet(task.sim), **METHODS[BC_METHOD]["convert"])
    r = disturbed_replay(task, seed, conv, case, k)
    assert r["why"] == why, (job, r["why"])
    np.savez_compressed(OUT / f"{seed}_{case}_{k}.npz", seed=seed, group="recordings", case=case, attempt=k, ending=why, **r["data"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((ROOT / "outputs/bc/corrections.json").read_text())
    jobs = [(r["seed"], r["case"], k, w) for r in rows for k, w in enumerate(r["tried"]) if w != "kept"]
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(one, jobs))
    print("saved", len(jobs), "failed tries")
