"""Stage 5: behavioural cloning. A small network copies the actions of the successful replays."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .task import ACTION_SIZE, OBS_LAYOUT, OBS_SIZE

SPLIT_SEED, N_TRAIN, N_STOP = 0, 66, 12
# The same for every version, fixed before the first training run.
HIDDEN, RATE, BATCH, MAX_EPOCHS, PATIENCE = 256, 1e-3, 256, 400, 40
MIN_OBS_SCALE = 1e-3      # 1 mm, or 0.06 deg. Inputs that hardly vary are not blown up beyond this.
MIN_ACT_SCALE = 1e-3
EXECUTE = {1: 1, 8: 4}    # actions predicted at once -> actions carried out before predicting again


@dataclass
class Version:
    chunk: int            # 1 or 8 actions at once
    previous: bool        # does the network see the previous action?

    @property
    def name(self):
        return f"a{self.chunk}_{'prev' if self.previous else 'noprev'}"

    @property
    def inputs(self):
        return OBS_SIZE if self.previous else OBS_SIZE - OBS_LAYOUT["previous_action"]   # it comes last


VERSIONS = [Version(c, p) for c in (1, 8) for p in (True, False)]


def split_runs(runs):
    """66 runs to train on, 12 to decide when to stop. Whole runs, always the same ones."""
    runs = sorted(runs, key=lambda r: int(r["seed"]))
    assert len(runs) == N_TRAIN + N_STOP and len({int(r["seed"]) for r in runs}) == len(runs)
    order = np.random.default_rng(SPLIT_SEED).permutation(len(runs))
    return [runs[i] for i in order[:N_TRAIN]], [runs[i] for i in order[N_TRAIN:]]


def learnable(r):
    """Steps of a run that may be learned. Pushed and stopped steps of the corrections set may not."""
    return r.get("use", np.ones(len(r["actions"]), bool))


def scaling(train_runs):
    """Mean and spread, from the learnable steps of the runs given and nothing else."""
    obs = np.concatenate([r["obs"][:-1][learnable(r)] for r in train_runs]).astype(np.float64)
    act = np.concatenate([r["actions"][learnable(r)] for r in train_runs])
    return dict(obs_mean=obs.mean(0), obs_std=np.maximum(obs.std(0), MIN_OBS_SCALE),
                act_mean=act.mean(0), act_std=np.maximum(act.std(0), MIN_ACT_SCALE))


def samples(runs, scale, chunk):
    """(inputs, next `chunk` actions, which of those exist). Never reaches across the end of a run.

    A group that contains any step that must not be learned is dropped as a whole.
    """
    X, Y, M = [], [], []
    for r in runs:
        a = (r["actions"] - scale["act_mean"]) / scale["act_std"]
        n = len(a)
        i = np.arange(n)[:, None] + np.arange(chunk)
        inside = np.minimum(i, n - 1)
        keep = learnable(r)[inside].all(1)
        X.append(((r["obs"][:-1] - scale["obs_mean"]) / scale["obs_std"])[keep])
        Y.append(a[inside][keep])
        M.append((i < n)[keep])
    return [torch.tensor(np.concatenate(x), dtype=torch.float32) for x in (X, Y, M)]


def network(v: Version):
    return nn.Sequential(nn.Linear(v.inputs, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, ACTION_SIZE * v.chunk))


def train(v: Version, seed, train_runs, stop_runs):
    """Returns the policy file's content. Stops when the error on the 12 runs has not improved for a while."""
    torch.manual_seed(seed)
    scale = scaling(train_runs)
    X, Y, M = samples(train_runs, scale, v.chunk)
    Xs, Ys, Ms = samples(stop_runs, scale, v.chunk)
    net = network(v)
    opt = torch.optim.Adam(net.parameters(), RATE)

    def error(x, y, m):
        out = net(x[:, :v.inputs]).view(-1, v.chunk, ACTION_SIZE)
        return (((out - y) ** 2).mean(-1) * m).sum() / m.sum()
    best, best_state, best_epoch, log = np.inf, None, 0, []
    for epoch in range(MAX_EPOCHS):
        total = 0.0
        for idx in torch.randperm(len(X)).split(BATCH):
            loss = error(X[idx], Y[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            check = error(Xs, Ys, Ms).item()
        log.append((total / len(X), check))
        if check < best:
            best, best_epoch = check, epoch
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    return dict(chunk=v.chunk, previous=v.previous, train_seed=seed, state=best_state,
                scale={k: torch.tensor(x) for k, x in scale.items()}, best_epoch=best_epoch, log=log,
                train_runs=[int(r["seed"]) for r in train_runs], stop_runs=[int(r["seed"]) for r in stop_runs])


class Policy:
    """Loads a policy file. act(obs) -> 6 actions in [-1, 1]. Call reset() at the start of every episode."""

    def __init__(self, path):
        f = torch.load(path, weights_only=True)
        self.v = Version(f["chunk"], f["previous"])
        self.scale = {k: x.numpy() for k, x in f["scale"].items()}
        self.net = network(self.v)
        self.net.load_state_dict(f["state"])
        self.reset()

    def reset(self):
        self.queue = deque()

    def act(self, obs):
        if not self.queue:
            s = self.scale
            x = torch.tensor((obs - s["obs_mean"]) / s["obs_std"], dtype=torch.float32)[:self.v.inputs]
            with torch.no_grad():
                out = self.net(x).view(self.v.chunk, ACTION_SIZE).numpy() * s["act_std"] + s["act_mean"]
            self.queue.extend(np.clip(out[:EXECUTE[self.v.chunk]], -1, 1))
        return self.queue.popleft()
