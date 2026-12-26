"""Test 1: over 100 seeded resets nothing overlaps and the panel stays still for 2 s."""
import numpy as np
import pytest

from drywall_sim.env import DrywallEnv
from drywall_sim.geometry import angle

OVERLAP, MOVE, TURN = 0.5e-3, 1e-3, np.deg2rad(0.5)


@pytest.mark.parametrize("first", range(0, 100, 25))
def test_resets(first, record):
    env, rows = DrywallEnv(), []
    for seed in range(first, first + 25):
        env.reset(seed)
        p0, R0 = env.panel_pose()
        overlap = env.deepest_overlap()
        pairs = {tuple(sorted((env.kind[c.geom1], env.kind[c.geom2]))) for c in env.d.contact if c.dist <= 0}
        move = turn = 0.0
        for _ in range(20):
            env.step(np.zeros(7))
            p, R = env.panel_pose()
            move, turn = max(move, float(np.linalg.norm(p - p0))), max(turn, angle(R0, R))
        ok = overlap <= OVERLAP and pairs == {("panel", "rack")} and move < MOVE and turn < TURN
        rows.append(dict(seed=seed, ok=ok, overlap_mm=overlap * 1e3, move_mm=move * 1e3,
                         turn_deg=float(np.rad2deg(turn)), settle_mm=env.settle_shift * 1e3, touching=sorted(pairs)))
    record(f"test1_{first:03d}", rows)
    assert [r for r in rows if not r["ok"]] == []


def test_same_seed_same_start():
    a, b = DrywallEnv(), DrywallEnv()
    b.reset(3)  # history must not matter
    b.step(np.array([0.01, 0, 0.01, 0, 0, 0, 0]))
    oa, ob = a.reset(7), b.reset(7)
    assert all(np.array_equal(oa[k], ob[k]) for k in oa)
    assert not np.allclose(oa["panel_pos"], a.reset(8)["panel_pos"])
