"""The corrections set: right runs, right labels, and the disturbances are what was asked for."""
import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from drywall_sim.umi_data import load_corrections

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / "policies/bc/split.json").read_text())


@pytest.fixture(scope="module")
def runs():
    return load_corrections()


def test_copies_come_from_the_66_training_runs_only(runs):
    n = Counter(int(r["seed"]) for r in runs)
    assert set(n) == set(SPLIT["train"]) and not set(n) & set(SPLIT["stop"])
    # Four copies each. One exception: 10005 failed 10 times near the panel, another run stands in for it.
    assert len(runs) == 264 and n.pop(10005) == 3 and sorted(n.values()) == [4] * 64 + [5]
    assert max(Counter(int(r["case"]) for r in runs).values()) - min(Counter(int(r["case"]) for r in runs).values()) <= 2


def test_every_copy_succeeded(runs):
    for r in runs:
        assert r["raw_success"][-1] == 1 and r["raw_failure"].sum() == 0
        assert len(r["obs"]) - 1 == len(r["actions"]) == len(r["use"]) == len(r["reward"])


def test_previous_action_is_what_the_controller_asked_for(runs):
    """After a forced stop it is zero; after a normal step it is that step's action; it is never the push."""
    for r in runs:
        prev, use, a = r["obs"][1:, 25:31], r["use"], r["actions"]
        assert np.allclose(prev[use], a[use], atol=1e-6)
        if int(r["case"]) == 4:
            assert np.all(prev[~use] == 0) and np.all(a[~use] == 0) and (~use).sum() >= 3


def test_stops_are_followed_by_movement(runs):
    for r in runs:
        if int(r["case"]) == 4:
            first = np.flatnonzero(r["use"][1:] & ~r["use"][:-1]) + 1
            assert len(first) and np.all(np.linalg.norm(r["actions"][first, :3], axis=1) * 25 > 0.5)


def test_disturbances_are_where_and_as_large_as_asked():
    rows = json.loads((ROOT / "outputs/bc/corrections.json").read_text())
    ev = {c: [e for r in rows if r["case"] == c for e in r["events"]] for c in range(1, 6)}
    assert all(e[0] == ("stop" if c == 4 else "push") for c in ev for e in ev[c])
    assert all(5 < e[2] < 40 for e in ev[3])                       # mm to the grab point, on the plan
    assert all(e[2] > 100 and e[3] > 100 for e in ev[2])           # open air
    assert all(3 <= e[4] <= 10 for e in ev[4])                     # 0.3 to 1 s
    assert sum(5 < e[2] < 40 for e in ev[4]) >= 40                 # also near the panel
    assert all(e[3] >= 10 for e in ev[5]) and sum(e[3] < 50 for e in ev[5]) >= 40


def test_placement_knows_no_true_pose():
    text = (ROOT / "drywall_sim/corrections.py").read_text(encoding="utf-8")
    names = {n.attr for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Attribute)}
    assert not names & {"panel_pose", "target", "target_error", "grab_error", "back_gap", "wall_force", "fixture_ready"}
