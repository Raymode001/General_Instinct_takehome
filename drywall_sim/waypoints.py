"""Fixed waypoint path: rack -> wall. No learning and no search, just geometry.

Each waypoint is (phase, tool pose, speed in m/s). Phases:
approach -> [attach] -> lift -> carry -> pre_place -> [slow final approach] -> release -> retreat
"""
import numpy as np

from .config import Config
from .geometry import compose, facing, inverse, mat_to_rotvec, rotvec_to_mat
from .scene import target_pose

CARRY_RADIUS = 0.42
CARRY_Z = 0.58
ATTACH_GAP = 0.0015   # nearly flush
PRE_GAP = 0.006       # panel-to-wall gap where the slow final approach starts


def grab_pose(cfg, panel):
    """Centre of the panel's front face, tool square to it."""
    return compose(panel, (np.array([0, 0, -cfg.panel_size[2] / 2]), np.eye(3)))


def back_off(pose, d, up=0.0):
    return pose[0] - d * pose[1][:, 2] + np.array([0, 0, up]), pose[1]


def approach_path(cfg, panel):
    g = grab_pose(cfg, panel)
    return [("approach", back_off(g, 0.08), 0.2), ("approach", back_off(g, ATTACH_GAP), 0.05)]


def carry_path(cfg: Config, tool, tool_in_panel):
    """From the attached tool pose to just in front of the wall."""
    path = [("lift", back_off(tool, 0.015, 0.04), 0.06), ("lift", back_off(tool, 0.07, 0.07), 0.12)]
    az0 = np.arctan2(tool[0][1], tool[0][0])
    n = 10
    for az in np.linspace(az0, 0.0, n):
        p = np.array([CARRY_RADIUS * np.cos(az), CARRY_RADIUS * np.sin(az), CARRY_Z])
        path.append(("carry", (p, facing(az)), 0.15))
    goal = compose(target_pose(cfg), tool_in_panel)
    path.append(("carry", (goal[0] - np.array([0.05, 0, 0]), goal[1]), 0.12))
    path.append(("pre_place", (goal[0] - np.array([PRE_GAP, 0, 0]), goal[1]), 0.04))
    return path, goal


def interpolate(a, b, dpos, drot):
    """Poses from a to b, each at most dpos / drot apart (b included)."""
    v = mat_to_rotvec(a[1].T @ b[1])
    n = max(1, int(np.ceil(max(np.linalg.norm(b[0] - a[0]) / dpos, np.linalg.norm(v) / drot))))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] @ rotvec_to_mat(v * i / n)) for i in range(1, n + 1)]
