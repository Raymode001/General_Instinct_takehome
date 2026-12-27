"""Stage 5: data split, scaling, targets, and what the policies may see."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drywall_sim import seeds
from drywall_sim.bc import N_TRAIN, VERSIONS, Policy, scaling, samples, split_runs
from drywall_sim.umi_data import load_bc_runs

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "policies/bc").glob("*.pt"))


@pytest.fixture(scope="module")
def parts():
    return split_runs(load_bc_runs())


def test_split_is_by_whole_run_and_fixed(parts):
    a, b = ([int(r["seed"]) for r in p] for p in parts)
    assert len(a) == N_TRAIN == 66 and len(b) == 12 and not set(a) & set(b)
    again = split_runs(load_bc_runs()[::-1])          # the order of the files does not matter
    assert [int(r["seed"]) for r in again[0]] == a
    assert json.loads((ROOT / "policies/bc/split.json").read_text()) == dict(train=a, stop=b)
    assert set(a + b) <= set(seeds.GROUPS["recordings"])


def test_policy_files_used_only_the_training_runs(parts):
    """The scaling stored in every file equals the scaling of the 66 runs, and not that of all 78."""
    assert len(FILES) == 8
    own, everything = scaling(parts[0]), scaling(parts[0] + parts[1])
    for p in FILES:
        f = torch.load(p, weights_only=True)
        assert set(f["train_runs"]) == {int(r["seed"]) for r in parts[0]}
        assert all(np.array_equal(f["scale"][k].numpy(), own[k]) for k in own)
        assert not np.allclose(f["scale"]["obs_mean"].numpy(), everything["obs_mean"], rtol=1e-6, atol=0)


def test_targets_never_cross_runs(parts):
    s = scaling(parts[0])
    X, Y, M = samples(parts[0][:2], s, 8)
    n = len(parts[0][0]["actions"])
    assert M[n - 1].tolist() == [True] + [False] * 7 and M[n].all()
    back = Y[n - 3, :3].numpy() * s["act_std"] + s["act_mean"]
    assert np.allclose(back, parts[0][0]["actions"][-3:], atol=1e-6)


@pytest.mark.parametrize("v", VERSIONS, ids=lambda v: v.name)
def test_what_each_version_sees_and_how_often_it_predicts(v, parts):
    p = Policy(ROOT / f"policies/bc/{v.name}_s0.pt")
    obs = parts[1][0]["obs"][30]
    other = obs.copy()
    other[25:31] = 0.5                                 # another previous action

    def first(o):
        p.reset()
        return p.act(o)
    assert np.array_equal(first(obs), first(other)) != v.previous
    p.reset()
    p.act(obs)
    assert len(p.queue) == (0 if v.chunk == 1 else 3)  # 4 of 8 are carried out


def test_evaluation_used_validation_starts_only():
    done = sorted((ROOT / "outputs/bc").glob("a*.json"))
    assert len(done) == 8
    for p in done:
        assert [r["seed"] for r in json.loads(p.read_text())] == seeds.GROUPS["validation"]


def test_training_code_cannot_reach_evaluation_starts():
    """bc.py and train_bc.py never touch the simulator or the list of seeds."""
    for name in ("drywall_sim/bc.py", "scripts/train_bc.py"):
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        used = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not {m for m in used if m.split(".")[-1] in ("seeds", "env", "evaluate")}, used
