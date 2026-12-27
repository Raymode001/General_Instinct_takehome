"""Second BC round: what each set holds, and that nothing leaks."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drywall_sim import seeds
from drywall_sim.bc import learnable, samples, scaling, split_runs
from drywall_sim.umi_data import load_bc_runs, load_corrections, load_more

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "policies/bc2").glob("*.pt"))


@pytest.fixture(scope="module")
def sets():
    base, stop = split_runs(load_bc_runs())
    return dict(corrections=base + load_corrections(), more=base + load_more()), stop


def test_sets_have_the_same_size_and_no_forbidden_runs(sets):
    runs, stop = sets
    held_out = {int(r["seed"]) for r in stop}
    for name, x in runs.items():
        got = {int(r["seed"]) for r in x}
        assert len(x) == 330 and not got & held_out
        for g in ("validation", "final_test", "converter_check", "recordings_bad", "recordings_high_error"):
            assert not got & set(seeds.GROUPS[g]), (name, g)
        assert all(r["raw_success"][-1] == 1 for r in x)
    more = {int(r["seed"]) for r in load_more()}
    assert len(more) == 264 and more <= set(seeds.GROUPS["recordings_more"])


def test_dont_learn_steps_are_never_used(sets):
    """Mark every such step with an impossible action: it must not show up in any example, for 1 or 8 actions."""
    r = {k: v.copy() for k, v in next(r for r in load_corrections() if (~r["use"]).sum() > 8).items()}
    r["actions"][~r["use"]] = 1e6
    r["obs"][:-1][~r["use"]] = 1e6
    s = scaling([r])
    assert s["act_std"].max() < 10 and s["obs_std"].max() < 10
    for chunk in (1, 8):
        X, Y, M = samples([r], s, chunk)
        assert X.abs().max() < 1e4 and Y.abs().max() < 1e4
        i = np.minimum(np.arange(len(r["use"]))[:, None] + np.arange(chunk), len(r["use"]) - 1)
        assert len(X) == r["use"][i].all(1).sum()


def test_policy_files_match_their_set(sets):
    runs, stop = sets
    own = {k: scaling(x) for k, x in runs.items()}
    assert FILES
    for p in FILES:
        f = torch.load(p, weights_only=True)
        assert p.stem.startswith(f["data"])
        assert sorted(f["train_runs"]) == sorted(int(r["seed"]) for r in runs[f["data"]])
        assert f["stop_runs"] == [int(r["seed"]) for r in stop]
        assert all(np.array_equal(f["scale"][k].numpy(), own[f["data"]][k]) for k in own[f["data"]]), p


def test_evaluations_used_validation_starts_only():
    done = sorted((ROOT / "outputs/bc2").glob("*_s?.json"))
    assert {p.stem for p in done} == {p.stem for p in FILES}
    for p in done:
        assert [r["seed"] for r in json.loads(p.read_text())] == seeds.GROUPS["validation"]


def test_failures_are_kept_with_rewards_but_not_loaded_for_training():
    every = load_more(failures=True)
    assert len(every) > 264 and all(len(r["reward"]) == len(r["actions"]) for r in every)
    failed = [np.load(p) for p in (ROOT / "data/corrections_failed").glob("*.npz")]
    assert len(failed) == 14 and all(len(f["reward"]) == len(f["actions"]) for f in failed)


def test_final_policy_is_the_best_on_validation():
    wins = {p: sum(r["ending"] == "success" for r in json.loads(p.read_text()))
            for d in ("bc", "bc2") for p in (ROOT / "outputs" / d).glob("*_s?.json")}
    best = max(wins, key=wins.get)
    assert best.stem == "corrections_a1_noprev_s2" and list(wins.values()).count(wins[best]) == 1
    assert (ROOT / "policies/bc_final.pt").read_bytes() == (ROOT / f"policies/bc2/{best.stem}.pt").read_bytes()
