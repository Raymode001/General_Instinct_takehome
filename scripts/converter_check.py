"""The finished converter on 50 recordings it has never seen. Writes outputs/converter_check.json/.txt.

The recordings are not saved to data/, so no loader can pick them up. They can be remade from their seeds.
"""
import json
import sys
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


def one(seed):
    truth, task, how = capture(seed), DrywallTask(), METHODS[BC_METHOD]
    if truth is None:
        return dict(seed=seed, status="script_failed")
    rec, _, _ = make_recording(truth, task.sim.cfg, HumanEffects())
    try:
        c = convert(rec, RobotSheet(task.sim), **how["convert"])
    except Rejected as e:
        return dict(seed=seed, status="rejected", reason=e.reason, detail=e.detail)
    r = replay(task, seed, c, how["recover"])
    return dict(seed=seed, status="replayed", stats=c.stats,
                **{k: v for k, v in r.items() if k not in ("obs", "actions", "raw", "reward")})


def show(name, rows, out):
    got = [r for r in rows if r["status"] == "replayed"]
    ok = [r for r in got if r["ending"] == "success"]
    n, p = len(rows), len(ok) / len(rows)
    mid, half = (p + 1.92 / n) / (1 + 3.84 / n), 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n**2) / (1 + 3.84 / n)
    print(f"{name}: accepted {len(got)}/{n}, placed {len(ok)}/{n} = {p:.0%} (95 % range {mid-half:.0%} to {mid+half:.0%}), "
          f"clean {sum(r['clean'] for r in ok)}", file=out)
    print("   ", dict(Counter(cause(r) for r in got).most_common()), [r for r in rows if r["status"] != "replayed"] or "", file=out)
    print(f"    placed runs: position error median {np.median([r['final_mm'] for r in ok]):.2f}, largest {max(r['final_mm'] for r in ok):.2f} mm;"
          f" wall force median {np.median([r['peak_wall'] for r in ok]):.1f}, largest {max(r['peak_wall'] for r in ok):.1f} N", file=out)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, GROUPS["converter_check"]))
    (ROOT / "outputs/converter_check.json").write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
    with open(ROOT / "outputs/converter_check.txt", "w") as f:
        show("new, 50 recordings  ", rows, f)
        show("stage 4, 100 recordings", json.loads((ROOT / f"outputs/stage4_replay_{BC_METHOD}.json").read_text())["recordings"], f)
    print((ROOT / "outputs/converter_check.txt").read_text())
