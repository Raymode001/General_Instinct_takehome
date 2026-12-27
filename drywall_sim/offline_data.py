"""Loading the locked offline dataset (stage 6)."""
import hashlib
import json
from pathlib import Path

import numpy as np

DATASET = Path(__file__).resolve().parents[1] / "data/offline"
KINDS = ("A_stage4", "A_more", "A_corrections", "B", "C", "D")
SPLIT_SEED = 0


def checksum():
    """SHA-256 of every file, and one over all of them."""
    files = {n: hashlib.sha256((DATASET / n).read_bytes()).hexdigest() for n in [f"{k}.npz" for k in KINDS] + ["runs.json"]}
    return files | dict(all=hashlib.sha256("".join(files.values()).encode()).hexdigest())


def load_runs():
    return json.loads((DATASET / "runs.json").read_text())


def load_offline(split="train", kinds=KINDS, check=True):
    """Steps as arrays: obs, action, reward, next_obs, terminal, timeout, parts, raw, run, step, driver.

    terminal: a real ending (success or failure), nothing comes after. timeout: the clock ran out, the task did not end.
    Refuses to load if any file differs from the locked version. split: "train", "check" or None for both.
    """
    if check and checksum() != json.loads((DATASET / "LOCK.json").read_text()):
        raise ValueError("the offline dataset differs from the locked version")
    wanted = np.array([split is None or r["split"] == split for r in load_runs()])
    parts = []
    for k in kinds:
        f = np.load(DATASET / f"{k}.npz")
        keep = wanted[f["run"]]
        parts.append({n: f[n][keep] for n in f.files})
    return {n: np.concatenate([p[n] for p in parts]) for n in parts[0]}
