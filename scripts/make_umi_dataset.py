"""Stage 4: make the fake UMI recordings. replay_dataset.py converts and replays them.

make_umi_dataset.py GROUP...   with GROUP one of recordings, recordings_bad, recordings_high_error
Writes data/umi/GROUP/SEED (recording and views).
"""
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
from drywall_sim.umi_record import HIGH_ERROR, HumanEffects, capture, make_recording, render_views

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
    group, seed = job
    truth = capture(seed)
    if truth is None:
        return "script_failed"
    effects = HIGH_ERROR if "high_error" in group else HumanEffects()
    rec, st, hand = make_recording(truth, DrywallTask().sim.cfg, effects, spoil_of(group, seed))
    save_recording(ROOT / "data/umi" / group / str(seed), rec, truth, st, hand)
    return "saved"


def main(groups):
    for group in groups:
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            done = list(ex.map(one, [(group, s) for s in GROUPS[group]]))
        print(f"{group}: saved {done.count('saved')}, script failed {done.count('script_failed')}, {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
