"""Stage 2, check 2: the script succeeds on at least 90 of 100 random starts.

The 100 starts are split into parts that run in parallel; each part records its results and
fails on more than 10 failures. scripts/report.py adds the parts up and checks the 90.
"""
import numpy as np
import pytest

from drywall_sim.script import TaskScript
from drywall_sim.task import DrywallTask


@pytest.mark.parametrize("first", range(0, 100, 10))
def test_script_on_random_starts(first, record):
    task, rows = DrywallTask(), []
    for seed in range(3000 + first, 3010 + first):
        task.reset(seed)
        side, lean, yaw = task.sim.start
        log = []
        TaskScript(task, on_step=lambda out: log.append(out[4])).run()
        last, att = log[-1], task.attach_error
        rel = [i["sim"]["release_error"] for i in log if "release_error" in i["sim"]]
        rows.append(dict(seed=seed, side_cm=side * 100, lean_deg=np.rad2deg(lean), yaw_deg=np.rad2deg(yaw),
                         ending=last["ending"], clean=last["clean"], rack_touch=last["rack_touch"],
                         off_target_touch=last["off_target_touch"], arm_touched_panel=last["arm_touched_panel"],
                         steps=len(log), peak_wall=max(i["wall_force_peak"] for i in log),
                         peak_weld=max(i["sim"]["weld_force"] for i in log),
                         attach_mm=att and att[0] * 1e3, attach_deg=att and np.rad2deg(att[1]),
                         release_mm=rel[0][0] * 1e3 if rel else None, final_mm=last["target_dist"] * 1e3))
    record(f"script100_{first:02d}", rows)
    assert sum(r["ending"] != "success" for r in rows) <= 10
