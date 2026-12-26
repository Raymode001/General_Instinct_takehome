"""Shared by several tests."""
import mujoco
import numpy as np

from drywall_sim.geometry import compose, mat_to_quat, rotvec_to_mat


def put_panel(env, pose):
    env.d.qpos[env.pj:env.pj + 3], env.d.qpos[env.pj + 3:env.pj + 7] = pose[0], mat_to_quat(pose[1])
    env.d.qvel[:] = 0
    mujoco.mj_forward(env.m, env.d)


def panel_on_tool(env, gap=0.0015, tilt=0.0):
    """Place the panel in front of the tool, `gap` away and tilted."""
    t = env.cfg.panel_size[2] / 2
    R = rotvec_to_mat([tilt, 0, 0])
    put_panel(env, compose(env.tool_pose(), (np.array([0, 0, gap]) + R @ [0, 0, t], R)))
