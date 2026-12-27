"""Loading saved stage 4 files."""
from pathlib import Path

import numpy as np

from .seeds import group_of
from .umi_record import Recording

DATA = Path(__file__).resolve().parents[1] / "data"


def load_recording(folder):
    f = np.load(Path(folder) / "recording.npz")
    pose = lambda k: (f[k][:3], f[k][3:].reshape(3, 3))
    return Recording(f["t"], f["camera_pos"], f["camera_quat"], float(f["attach_signal"]), float(f["release_signal"]),
                     pose("marker_in_recording"), pose("marker_in_robot"), pose("panel_in_robot"), str(f["instruction"]))


def load_bc_runs(root=DATA / "replays"):
    """The only data behaviour cloning may use: successful replays of the `recordings` group.

    High-error and bad recordings are never included. One entry per run, so splits are by run.
    """
    runs = []
    for p in sorted((Path(root) / "recordings").glob("*.npz")):
        f = np.load(p)
        if group_of(int(f["seed"])) != "recordings" or str(f["group"]) != "recordings":
            raise ValueError(f"{p} does not belong to the recordings group")
        if f["success"]:
            runs.append({k: f[k] for k in f.files})
    return runs
