"""Stage 6: puts saved and new runs into one dataset and locks it. build_offline.py
Writes data/offline/{KIND}.npz (one line per step), runs.json (one row per run), LOCK.json (checksums)."""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim import offline as off
from drywall_sim.offline_data import DATASET, KINDS, SPLIT_SEED, checksum
from drywall_sim.reward import PART_KEYS, RAW_KEYS, score
from drywall_sim.task import DrywallTask

STOP = set(json.loads((ROOT / "policies/bc/split.json").read_text())["stop"])


def saved_runs():
    """A: final-method stage 4 replays, MORE and CORRECTIONS, failures included, without the 12 stopping runs."""
    places = (("A_stage4", "data/replays/recover_steady/recordings/*.npz"), ("A_more", "data/more/*.npz"),
              ("A_corrections", "data/corrections/*.npz"), ("A_corrections", "data/corrections_failed/*.npz"))
    for kind, where in places:
        for p in sorted(ROOT.glob(where)):
            f = np.load(p)
            if int(f["seed"]) not in STOP:
                yield kind, p


def one(job):
    """Play a saved run again: gives the exact list of events, and proves that the file is what happened."""
    kind, p = job
    f, seed = np.load(p), None
    seed = int(f["seed"])
    task = DrywallTask()
    rec = off.Recorder(task, seed)
    for a in f["actions"]:
        task.step(a)
    r, d = rec.result()
    use = f["use"] if "use" in f.files else np.ones(len(f["actions"]), bool)
    assert task.ending is not None and np.allclose(d["reward"], f["reward"], atol=1e-9), p
    # Physical state must agree everywhere; "previous action" is the controller's own, as saved.
    assert np.allclose(d["obs"][:, :25], f["obs"][:, :25], atol=1e-6), p
    row = dict(kind=kind, seed=seed, policy=None, steps=len(use), mass=1.0, friction=1.0, **r,
               how=dict(case=int(f["case"]), attempt=int(f["attempt"])) if "case" in f.files else {})
    return row, d | dict(obs=f["obs"]), use


def flat(row, d, use):
    """One line per step: observation, action sent, reward and parts, next observation, ended or not."""
    n, raw = len(use), {k: d["raw"][:, i].copy() for i, k in enumerate(RAW_KEYS)}
    # The step after a push was compared with the push. Compare it with the previous action that is in the observation.
    raw["jerk"] = np.sum((d["actions"] - d["obs"][:-1, 25:31].astype(float)) ** 2, axis=1)
    reward, parts = score(raw)
    last = np.arange(n) == n - 1
    out = dict(obs=d["obs"][:-1], action=d["actions"], reward=reward, next_obs=d["obs"][1:],
               terminal=last & (row["ending"] != "timeout"), timeout=last & (row["ending"] == "timeout"),
               parts=np.column_stack([parts[k] for k in PART_KEYS]), raw=np.column_stack([raw[k] for k in RAW_KEYS]),
               step=np.arange(n), driver=d["driver"])
    kinds = dict(terminal=bool, timeout=bool, step=np.int16, driver=np.int8)
    return {k: v[use].astype(kinds.get(k, np.float32)) for k, v in out.items()}


def main():
    DATASET.mkdir(parents=True, exist_ok=True)
    assert not (DATASET / "LOCK.json").exists(), "the dataset is locked"
    with ProcessPoolExecutor(6) as ex:
        everything = list(ex.map(one, list(saved_runs()), chunksize=4))
    print("saved runs played again, all identical:", len(everything), flush=True)
    for kind in [k for k in ("B", "C", "D", "C2", "D2") if (DATASET / f"build/{k}.json").exists()]:
        rows, z = json.loads((DATASET / f"build/{kind}.json").read_text()), np.load(DATASET / f"build/{kind}.npz")
        z = {k: z[k] for k in z.files}
        a = o = 0
        for row in rows:
            n = row["steps"]
            d = {k: v[a:a + n] for k, v in z.items() if k != "obs"} | dict(obs=z["obs"][o:o + n + 1])
            everything.append((row, d, np.ones(n, bool)))
            a, o = a + n, o + n + 1
    # Split by recording: all copies of one start get the same side. One tenth of the starts of each family.
    family = lambda k: "recordings" if k in ("A_stage4", "A_corrections") else k
    rng, held = np.random.default_rng(SPLIT_SEED), set()
    for fam in dict.fromkeys(family(r["kind"]) for r, _, _ in everything):
        s = sorted({r["seed"] for r, _, _ in everything if family(r["kind"]) == fam})
        held |= set(rng.permutation(s)[:round(len(s) / 10)].tolist())
    rows, shards = [], {k: [] for k in KINDS}
    for i, (row, d, use) in enumerate(everything):
        f = flat(row, d, use)
        f["run"] = np.full(len(f["reward"]), i, np.int32)
        shards[row["kind"]].append(f)
        rows.append(dict(run=i, **row, kept_steps=int(use.sum()), split="check" if row["seed"] in held else "train"))
    for kind, parts in shards.items():
        np.savez_compressed(DATASET / f"{kind}.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    (DATASET / "runs.json").write_text(json.dumps(rows, default=lambda x: x.item()))
    (DATASET / "LOCK.json").write_text(json.dumps(checksum(), indent=1))
    print("runs", len(rows), "steps", sum(r["kept_steps"] for r in rows), "combined checksum", checksum()["all"][:16])


if __name__ == "__main__":
    main()
