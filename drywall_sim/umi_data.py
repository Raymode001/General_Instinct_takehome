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


# How a recording was turned into a run. Later ones build on earlier ones.
METHODS = {
    "uncorrected": dict(convert=dict(correct_contacts=False), recover=False),
    "blind": dict(convert={}, recover=False),       # relative moves played as they are
    "recover": dict(convert={}, recover=True),      # aims at the planned pose, so lost movement is recovered
    "recover_steady": dict(convert=dict(steady_contacts=True), recover=True),   # plus option A
}
BC_METHOD = "recover_steady"


def load_all_runs(methods=tuple(METHODS), root=DATA / "replays"):
    """Every replay of the `recordings` group, failures included, with rewards: material for stage 6.

    The same seed appears once per method. Split by seed, never by entry.
    """
    runs = []
    for method in methods:
        for p in sorted((Path(root) / method / "recordings").glob("*.npz")):
            f = np.load(p)
            if group_of(int(f["seed"])) != "recordings" or str(f["group"]) != "recordings" or str(f["method"]) != method:
                raise ValueError(f"{p} is in the wrong folder")
            runs.append({k: f[k] for k in f.files})
    return runs


def load_bc_runs(root=DATA / "replays"):
    """The only data behaviour cloning may use: successful replays of the `recordings` group, one method.

    Failed, high-error and bad recordings are never included. One entry per run, so splits are by run.
    """
    return [r for r in load_all_runs((BC_METHOD,), root) if r["success"]]


def load_corrections(root=DATA / "corrections"):
    """Disturbed copies of the training recordings (see corrections.py). Learn only from steps with use=True.

    A copy belongs to its original run: it may be used only where that run is a training run.
    """
    runs = []
    for p in sorted(Path(root).glob("*.npz")):
        f = np.load(p)
        if group_of(int(f["seed"])) != "recordings" or p.stem != f"{f['seed']}_{f['case']}":
            raise ValueError(f"{p} is in the wrong place")
        runs.append({k: f[k] for k in f.files})
    return runs


def load_more(root=DATA / "more", failures=False):
    """The MORE set: extra ordinary recordings, replayed like the first ones. Failures only on request (stage 6)."""
    runs = []
    for p in sorted(Path(root).glob("*.npz")):
        f = np.load(p)
        if group_of(int(f["seed"])) != "recordings_more" or p.stem != str(f["seed"]):
            raise ValueError(f"{p} is in the wrong place")
        if f["success"] or failures:
            runs.append({k: f[k] for k in f.files})
    return runs
