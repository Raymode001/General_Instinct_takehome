"""Test 3: a fixed waypoint script attaches, carries and releases the panel without collisions."""
import numpy as np
import pytest

from drywall_sim.env import DrywallEnv
from drywall_sim.script import ScriptRun

FIXED_START = (0.0, np.deg2rad(11.5), 0.0)


def test_fixed_start(record):
    env = DrywallEnv()
    env.reset(start=FIXED_START)
    r = ScriptRun(env).run()
    record("test3_fixed", r)
    assert r["success"], r


@pytest.mark.parametrize("first", range(0, 20, 5))
def test_random_starts_report_only(first, record):
    """Success count is reported, not required (agreed for stage 1)."""
    env, rows = DrywallEnv(), []
    for seed in range(1000 + first, 1000 + first + 5):
        env.reset(seed)
        side, lean, yaw = env.start
        rows.append(dict(seed=seed, side_cm=side * 100, lean_deg=np.rad2deg(lean), yaw_deg=np.rad2deg(yaw),
                         **ScriptRun(env).run()))
    record(f"test3_random_{first:02d}", rows)
