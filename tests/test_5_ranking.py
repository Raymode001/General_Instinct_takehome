"""Stage 2, check 1: with a discount of 0.995 the reward ranks behaviours sensibly.

Each behaviour runs on the same 10 random starts. Scores go to files; scripts/report.py compares them directly.
"""
import numpy as np
import pytest

from drywall_sim.behaviours import BEHAVIOURS, EXPECTED, play
from drywall_sim.reward import PART_KEYS, discounted
from drywall_sim.task import DrywallTask

HALVES = (range(2000, 2005), range(2005, 2010))  # separate tests, so they can run in parallel


@pytest.fixture(scope="module")
def task():
    return DrywallTask()


@pytest.mark.parametrize("half", (0, 1))
@pytest.mark.parametrize("behaviour", BEHAVIOURS, ids=lambda b: b.__name__)
def test_behaviour(behaviour, half, task, record):
    rows = []
    for seed in HALVES[half]:
        log = play(task, behaviour, seed=seed)
        rows.append(dict(seed=seed, ending=log[-1][1]["ending"], steps=len(log), score=discounted(r for r, _ in log),
                         peak_wall=max(i["wall_force_peak"] for _, i in log),
                         parts={k: discounted(i["reward_parts"][k] for _, i in log) for k in PART_KEYS}))
    record(f"rank_{behaviour.__name__}-{half}", rows)
    assert {r["ending"] for r in rows} == {EXPECTED[behaviour.__name__]}
    s = [r["score"] for r in rows]
    # Fixed bounds between groups, so this test does not depend on the others having run:
    # success > 20 > any timeout > -5 > any failure; and early failures below late ones.
    if behaviour.__name__ == "success":
        assert min(s) > 20
    elif EXPECTED[behaviour.__name__] == "timeout":
        assert -5 < min(s) and max(s) < 20
    elif behaviour.__name__ in ("hit_wall", "drop_carried"):
        assert -22 < min(s) and max(s) < -5
    else:  # knock_off, fail_early: failed within the first seconds
        assert max(s) < -22
