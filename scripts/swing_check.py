"""Does the commanded move swing while carrying, and is that in the training data? Measurement only.
Writes outputs/offline/swing.png and swing.txt."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.task import DrywallTask

OUT = ROOT / "outputs/offline"
FINAL = [f"bc2/corrections_a1_noprev_s{k}" for k in range(3)]


def moves(obs, act):
    """Commanded move (mm per step) in the middle of the carry: panel held, away from rack and wall."""
    d = np.linalg.norm(obs[:len(act), :3], axis=1)
    on = np.flatnonzero((obs[:len(act), 18] > 0.5) & (d > 0.15) & (d < 0.55))
    return np.linalg.norm(act[on, :3], axis=1) * 25 if len(on) else np.array([])


def run(job):
    import torch
    from drywall_sim.bc import Policy
    from drywall_sim.script import TaskScript
    torch.set_num_threads(1)
    who, seed = job
    task, O, A = DrywallTask(), [], []
    step = task.step

    def spy(a):
        O.append(task.obs())
        A.append(np.clip(a, -1, 1))
        return step(a)
    task.step = spy
    obs = task.reset(seed)
    if who == "script":
        TaskScript(task).run()
    else:
        p = Policy(ROOT / f"policies/{who}.pt")
        while task.ending is None:
            obs = task.step(p.act(obs))[0]
    return who, seed, np.array(O), np.array(A)


def swing(m):
    """(typical low-to-high range in mm, strongest rhythm in seconds) after removing the slow trend."""
    if len(m) < 24:
        return None
    k = np.ones(21) / 21
    x = m - np.convolve(np.pad(m, 10, mode="edge"), k, "valid")
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)), 256))
    freq = np.fft.rfftfreq(256, 0.1)
    return np.percentile(x, 95) - np.percentile(x, 5), 1 / freq[np.argmax(f * (freq > 0.2))]


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from drywall_sim.bc import split_runs
    from drywall_sim.umi_data import load_bc_runs, load_corrections, load_more
    OUT.mkdir(parents=True, exist_ok=True)
    train = split_runs(load_bc_runs())[0]
    seeds = [int(r["seed"]) for r in train[:20]]
    # BC on its own training starts: no evaluation starts are needed for this.
    jobs = [("script", s) for s in seeds] + [(p, s) for p in FINAL for s in seeds]
    with ProcessPoolExecutor(6) as ex:
        got = list(ex.map(run, jobs))
    groups = {"script": [moves(o, a) for w, _, o, a in got if w == "script"],
              "training replays (66)": [moves(r["obs"], r["actions"]) for r in train],
              "MORE": [moves(r["obs"], r["actions"]) for r in load_more()],
              "corrections, learnable steps": [moves(r["obs"][:-1][r["use"]], r["actions"][r["use"]]) for r in load_corrections()]}
    groups |= {"BC " + p[-2:]: [moves(o, a) for w, _, o, a in got if w == p] for p in FINAL}
    lines = ["Commanded move per step in the middle of the carry"]
    for n, ms in groups.items():
        s = np.array([x for x in map(swing, ms) if x])
        if len(s):
            lines.append(f"  {n:30s} {len(s):3d} runs | mean {np.mean(np.concatenate(ms)):5.1f} mm | low-to-high swing median {np.median(s[:,0]):5.2f} mm | strongest rhythm {np.median(s[:,1]):.1f} s")
    print("\n".join(lines))
    (OUT / "swing.txt").write_text("\n".join(lines))
    np.savez(sys.argv[1], **{f"{w.split('/')[-1]}|{s}|{k}": v for w, s, o, a in got for k, v in (("o", o), ("a", a))})
    pick = next(s for s in seeds if any(w == FINAL[2] and s == q and len(moves(o, a)) > 40 for w, q, o, a in got))
    get = lambda w: next((o, a) for x, s, o, a in got if x == w and s == pick)
    rep = next(r for r in train if int(r["seed"]) == pick)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharey=True, sharex=True, layout="constrained")
    for ax, (title, (o, a)) in zip(axes, ((f"Script", get("script")), ("Training replay", (rep["obs"], rep["actions"])), ("BC policy (seed 2)", get(FINAL[2])))):
        m = np.linalg.norm(a[:, :3], axis=1) * 25
        t = np.arange(len(m)) * 0.1
        held = np.flatnonzero(o[:len(m), 18] > 0.5)
        if len(held):
            ax.axvspan(held[0] * 0.1, held[-1] * 0.1, color="#666666", alpha=0.10, lw=0)
            ax.text(held[0] * 0.1 + 0.1, 23.5, "panel attached", color="#666666", va="top")
        ax.plot(t, m, color="#257de0", lw=1.8)
        ax.set_title(title, loc="left")
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 25)
        ax.set_ylabel("mm per step")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"Commanded move per 0.1 s step, same start ({pick})", x=0.01, ha="left", weight="bold")
    fig.savefig(OUT / "swing.png", dpi=130)
