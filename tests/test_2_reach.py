"""Test 2: the tool reaches 20 target poses within 5 mm and 2 degrees, physics on, via step()."""
import numpy as np

from drywall_sim.env import DrywallEnv
from drywall_sim.geometry import angle, compose, facing, inverse, mat_to_rotvec, rotvec_to_mat
from drywall_sim.waypoints import interpolate


def targets(n=20, seed=0):
    """Between rack and wall, tilted up to 15 deg any way. Region chosen before running; none dropped."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        az, r, z = rng.uniform(-np.pi / 2, np.deg2rad(20)), rng.uniform(0.40, 0.52), rng.uniform(0.45, 0.70)
        axis = rng.normal(size=3)
        tilt = axis / np.linalg.norm(axis) * rng.uniform(0, np.deg2rad(15))
        yield np.array([r * np.cos(az), r * np.sin(az), z]), facing(az) @ rotvec_to_mat(tilt)


def test_reach_20_poses(record):
    env, rows = DrywallEnv(), []
    for goal in targets():
        env.reset(start=(0, np.deg2rad(11.5), 0))
        path = interpolate(env.command_pose(), goal, 0.015, np.deg2rad(4)) + [goal] * 10  # + 1 s to settle
        hit = set()
        for pose in path:
            rel = compose(inverse(env.command_pose()), pose)
            _, info = env.step(np.r_[rel[0], mat_to_rotvec(rel[1]), 0])
            hit |= {p for p in info["contacts"] if p != ("panel", "rack")}
        p, R = env.tool_pose()
        rows.append(dict(goal=goal[0].round(3).tolist(), err_mm=float(np.linalg.norm(p - goal[0])) * 1e3,
                         err_deg=float(np.rad2deg(angle(R, goal[1]))), hits=sorted(hit)))
    record("test2", rows)
    assert [r for r in rows if r["err_mm"] > 5 or r["err_deg"] > 2 or r["hits"]] == []
