"""Why do replays of the final method fail? stage4_diagnose.py START END. Diagnosis only: nothing here feeds back into the data or the converter."""
import dataclasses
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import Rejected, convert
from drywall_sim.umi_data import BC_METHOD, METHODS
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet, replay

FX = HumanEffects()
CASES = dict(
    all_effects=FX,
    no_sway=dataclasses.replace(FX, sway_mm=0.0, sway_deg=0.0),
    no_reading_error=dataclasses.replace(FX, reading_mm=0.0, reading_deg=0.0),
    no_sway_no_reading_error=dataclasses.replace(FX, sway_mm=0.0, sway_deg=0.0, reading_mm=0.0, reading_deg=0.0),
)


def one(seed):
    truth, task, out = capture(seed), DrywallTask(), {}
    robot = RobotSheet(task.sim)
    for name, fx in CASES.items():
        rec, _, _ = make_recording(truth, task.sim.cfg, fx)   # same random numbers, one source set to zero
        try:
            c = convert(rec, robot, **METHODS[BC_METHOD]["convert"])
        except Rejected as e:
            out[name] = "rejected " + e.reason
            continue
        last = {}

        def note(k, info):
            s = task.sim
            c2 = info["sim"]["contacts"]
            last.update(rack=c2.get(("panel", "rack"), 0.0), wall=c2.get(("panel", "wall"), 0.0), dist=info["target_dist"],
                        force=info["sim"]["weld_force"], torque=info["sim"]["weld_torque"])
        r = replay(task, seed, c, METHODS[BC_METHOD]["recover"], note)
        where = "rack" if last["rack"] > 0 else "wall" if last["wall"] > 0 else "air"
        limit = "force" if last["force"] > 60 else "torque" if last["torque"] > 5 else ""
        out[name] = r["ending"] if r["ending"] == "success" else f"{r['ending']} at {where} {limit}".strip() \
            if r["attach_step"] is not None and r["ending"] != "timeout" else f"{r['ending']}, " + \
            ("never attached" if r["attach_step"] is None else f"never released")
    return out


if __name__ == "__main__":
    seeds = GROUPS["recordings"][int(sys.argv[1]):int(sys.argv[2])]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, seeds))
    for name in CASES:
        print(f"{name:26s}", dict(Counter(r[name] for r in rows).most_common()))
    (ROOT / "outputs/stage4_diagnosis.json").write_text(json.dumps(dict(zip(map(str, seeds), rows)), indent=1))
