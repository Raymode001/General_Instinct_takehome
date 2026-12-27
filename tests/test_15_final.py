"""Stage 8: the final test was run once, on untouched starts, with unchanged policies."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from drywall_sim import seeds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT, FINAL = ROOT / "outputs/final", set(seeds.GROUPS["final_test"])
done = pytest.mark.skipif(not (OUT / "runs.jsonl").exists(), reason="the final test has not been run")


def all_seeds(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from (v if isinstance(v, list) else [v]) if k in ("seed", "seeds") else all_seeds(v)
    elif isinstance(o, list):
        for x in o:
            yield from all_seeds(x)


def test_final_starts_appear_nowhere_else():
    files = [p for d in ("data", "outputs", "policies") for p in (ROOT / d).rglob("*.json") if OUT not in p.parents]
    found = [s for p in files for s in all_seeds(json.loads(p.read_text(encoding="utf8"))) if isinstance(s, int)]
    assert len(found) > 5000 and not FINAL & set(found)


@done
def test_every_policy_ran_once_on_every_start():
    from final_evaluation import NAMES
    n = Counter((r["policy"], r["seed"]) for r in map(json.loads, (OUT / "runs.jsonl").read_text().splitlines()))
    assert set(n) == {(p, s) for p in NAMES for s in FINAL} and set(n.values()) == {1}


@done
def test_policies_are_the_frozen_ones():
    lock = json.loads((ROOT / "policies/stage7/LOCK.json").read_text())
    now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "policies/stage7").glob("*.pt")}
    assert now == lock["sha256"] == json.loads((OUT / "start.json").read_text())["policies"]
    for copy, source in lock["copied_from"].items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == now[copy]


def test_interval_counts_seeds_and_starts():
    from final_report import interval
    y = np.zeros((3, 100))
    y[:, :30] = 1                                    # seeds agree: only the choice of starts is uncertain
    same = interval(y)
    z = np.zeros((3, 100))
    z[0, :60] = z[1, :30] = 1                        # same average, but seeds give 60, 30 and 0
    differ = interval(z)
    assert same[0] == pytest.approx(30) and differ[0] == pytest.approx(30)
    assert 8 < same[1] < 12 and differ[1] > 50
