"""Stage 6: the locked dataset. Nothing leaks, every line is a real transition, time-outs are not endings."""
import json
from pathlib import Path

import numpy as np
import pytest

from drywall_sim import seeds
from drywall_sim.offline_data import DATASET, KINDS, checksum, load_offline, load_runs
from drywall_sim.reward import PART_KEYS, RAW_KEYS, score

ROOT = Path(__file__).resolve().parents[1]
FAMILY = lambda k: "recordings" if k in ("A_stage4", "A_corrections") else k


@pytest.fixture(scope="module")
def data():
    return load_runs(), load_offline(split=None)


def test_checksum_matches_the_lock():
    assert checksum() == json.loads((DATASET / "LOCK.json").read_text())


def test_no_forbidden_starts(data):
    runs, _ = data
    stop = set(json.loads((ROOT / "policies/bc/split.json").read_text())["stop"])
    allowed = dict(A_stage4="recordings", A_corrections="recordings", A_more="recordings_more", B="offline", C="offline", D="offline")
    for r in runs:
        assert seeds.group_of(r["seed"]) == allowed[r["kind"]] and r["seed"] not in stop
    new = [r["seed"] for r in runs if r["kind"] in "BCD"]
    assert len(new) == len(set(new))


def test_split_keeps_all_copies_of_a_run_together(data):
    runs, _ = data
    side = {}
    for r in runs:
        assert side.setdefault(r["seed"], r["split"]) == r["split"]
    train, check = ({r["seed"] for r in runs if r["split"] == s} for s in ("train", "check"))
    assert check and not train & check
    assert {r["kind"] for r in runs if r["split"] == "check"} == set(KINDS)


def test_every_line_is_a_real_transition(data):
    """Inside a run, the next observation of a step is the observation of the following step."""
    _, d = data
    follow = (d["run"][1:] == d["run"][:-1]) & (d["step"][1:] == d["step"][:-1] + 1)
    assert follow.mean() > 0.95
    assert np.array_equal(d["next_obs"][:-1][follow], d["obs"][1:][follow])
    # what the robot did shows up as "previous action" one step later
    assert np.allclose(d["next_obs"][:, 25:31], d["action"], atol=1e-6)
    assert np.abs(d["action"]).max() <= 1


def test_endings_and_timeouts(data):
    runs, d = data
    assert not (d["terminal"] & d["timeout"]).any()
    ending = np.array([r["ending"] for r in runs])
    assert (ending[d["run"][d["timeout"]]] == "timeout").all() and (ending[d["run"][d["terminal"]]] != "timeout").all()
    n = np.bincount(d["run"][d["terminal"] | d["timeout"]], minlength=len(runs))
    assert n.max() == 1
    lost = [r for r, k in zip(runs, n) if k == 0]           # the last step was a push or stop, so it was removed
    assert all(r["kind"] == "A_corrections" and r["ending"] != "success" for r in lost)


def test_reward_is_the_sum_of_its_parts_and_can_be_rescored(data):
    _, d = data
    assert np.allclose(d["parts"].sum(1), d["reward"], atol=1e-3)
    total, _ = score({k: d["raw"][:, i] for i, k in enumerate(RAW_KEYS)})
    assert np.allclose(total, d["reward"], atol=1e-3)
    success = d["raw"][:, RAW_KEYS.index("success")] == 1
    assert success.sum() == sum(r["ending"] == "success" for r in data[0]) and len(PART_KEYS) == d["parts"].shape[1]


def test_hidden_variation_is_recorded_and_not_in_the_observation(data):
    runs, d = data
    new = [r for r in runs if r["kind"] in "BCD"]
    assert all(0.8 <= r["mass"] <= 1.2 and 0.8 <= r["friction"] <= 1.2 for r in new)
    assert np.ptp([r["mass"] for r in new]) > 0.35 and np.ptp([r["friction"] for r in new]) > 0.35
    assert d["obs"].shape[1] == 31


def test_pushed_steps_are_gone(data):
    runs, _ = data
    assert sum(r["steps"] - r["kept_steps"] for r in runs if r["kind"] == "A_corrections") > 2965
    assert all(r["steps"] == r["kept_steps"] for r in runs if r["kind"] != "A_corrections")


def test_all_three_final_policies_are_used_evenly(data):
    n = [sum(r["policy"] == f"bc2/corrections_a1_noprev_s{k}" for r in data[0] if r["kind"] == "B") for k in range(3)]
    assert sum(n) == 200 and max(n) - min(n) <= 1
