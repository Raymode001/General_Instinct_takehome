"""Stage 4: fake UMI recordings, convert them, replay them, save data and results.

make_umi_dataset.py GROUP...   with GROUP one of recordings, recordings_bad, recordings_high_error
Writes data/umi/GROUP/SEED (recording and views), data/replays/GROUP/SEED.npz, outputs/stage4_GROUP.json.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.seeds import GROUPS
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import Rejected, convert
from drywall_sim.umi_record import HIGH_ERROR, HumanEffects, capture, make_recording, render_views
from drywall_sim.umi_replay import RobotSheet, replay

WORKERS = 5


def spoil_of(group, seed):
    """Half of the bad recordings are spoiled one way, half the other."""
    return (None if group != "recordings_bad" else "tracking_lost" if seed % 2 == 0 else "out_of_reach")


def save_recording(folder, rec, truth, st, hand):
    folder.mkdir(parents=True, exist_ok=True)
    pose = lambda x: np.r_[x[0], x[1].ravel()]
    np.savez_compressed(folder / "recording.npz", t=rec.t, camera_pos=rec.pos, camera_quat=rec.quat,
                        attach_signal=rec.attach_signal, release_signal=rec.release_signal,
                        marker_in_recording=pose(rec.marker_in_recording), marker_in_robot=pose(rec.marker_in_robot),
                        panel_in_robot=pose(rec.panel_in_robot), instruction=rec.instruction)
    views = render_views(truth, st[::6], hand[::6])     # 10 Hz
    for name, frames in zip(("wrist", "fixed"), views):
        imageio.mimwrite(folder / f"{name}.mp4", frames, fps=10, quality=6, macro_block_size=8)


def one(job):
    group, seed, views = job
    row = dict(seed=seed, group=group, spoil=spoil_of(group, seed), status=None)
    truth = capture(seed)
    if truth is None:
        return row | dict(status="script_failed")
    task = DrywallTask()
    rec, st, hand = make_recording(truth, task.sim.cfg, HIGH_ERROR if "high_error" in group else HumanEffects(), row["spoil"])
    row |= dict(seconds=float(rec.t[-1]))
    if views:
        save_recording(ROOT / "data/umi" / group / str(seed), rec, truth, st, hand)
    robot = RobotSheet(task.sim)
    for name, correct in (("corrected", True), ("uncorrected", False)):
        try:
            c = convert(rec, robot, correct)
        except Rejected as e:
            row[name] = dict(status="rejected", reason=e.reason, detail=e.detail)
            continue
        r = replay(task, seed, c.actions)
        human = [int(x[0]) if len(x) else None for x in (np.flatnonzero(c.grip > 0), np.flatnonzero(np.diff(c.grip) < 0) + 1)]
        row[name] = dict(status="replayed", stats=c.stats, human_attach_step=human[0], human_release_step=human[1],
                         **{k: v for k, v in r.items() if k not in ("obs", "actions", "raw")})
        if correct and views:
            out = ROOT / "data/replays" / group
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{seed}.npz", obs=r["obs"], actions=r["actions"], ending=r["ending"], clean=r["clean"],
                                success=r["ending"] == "success", seed=seed, group=group, instruction=rec.instruction,
                                human_grip=c.grip, **{f"raw_{k}": v for k, v in r["raw"].items()})
    row["status"] = row["corrected"]["status"]
    return row


def main(groups):
    for group in groups:
        t0 = time.time()
        seeds = GROUPS[group][:4] if group == "used_stage_4_tests" else GROUPS[group]
        with ProcessPoolExecutor(WORKERS) as ex:
            rows = []
            for r in ex.map(one, [(group, s, group != "used_stage_4_tests") for s in seeds]):
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(group, len(rows), f"{time.time()-t0:.0f} s", flush=True)
        if group == "used_stage_4_tests":
            print("smoke test: ran", [r["status"] for r in rows], f"{time.time()-t0:.0f} s")
            continue
        (ROOT / f"outputs/stage4_{group}.json").write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
        ok = lambda n: sum(r.get(n, {}).get("ending") == "success" for r in rows)
        print(f"{group}: accepted {sum(r['status'] == 'replayed' for r in rows)}/{len(rows)}, replay success "
              f"{ok('corrected')} with and {ok('uncorrected')} without contact correction, {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
