"""Plays converted actions in the simulator and saves what a policy would have seen."""
import numpy as np

from .env import JOINT_SPEED
from .home import HOME_Q
from .reward import RAW_KEYS
from .task import DrywallTask


class RobotSheet:
    """What the converter may know about the robot: its kinematics and limits, nothing about the scene."""

    def __init__(self, sim):
        self.ik, self.home_q, self.joint_speed = sim.ik, HOME_Q, JOINT_SPEED
        self.max_dpos, self.max_drot = sim.cfg.max_dpos, sim.cfg.max_drot
        self.panel_half_thickness = sim.cfg.panel_size[2] / 2


def replay(task: DrywallTask, seed, actions, on_step=None):
    """Blind replay: the action list is played as is, then the robot waits for the episode to end."""
    obs, log = task.reset(seed), dict(obs=[], actions=[], info=[])
    k, closest = 0, np.inf
    while task.ending is None:
        a = actions[k] / task.scale if k < len(actions) else np.zeros(6)
        k += 1
        nxt, _, _, _, info = task.step(a)
        if task.attach_error is None:
            closest = min(closest, task.sim.grab_error()[0] * 1e3)
        log["obs"].append(obs)
        log["actions"].append(np.clip(a, -1, 1))
        log["info"].append(info)
        obs = nxt
        if on_step:
            on_step(k, info)
    infos = log["info"]
    col = lambda f: np.array([f(i) for i in infos])
    attached = np.flatnonzero(col(lambda i: i["sim"]["attached_now"]))
    released = np.flatnonzero(col(lambda i: i["sim"]["fixture_on_now"]))
    return dict(obs=np.array(log["obs"] + [obs]), actions=np.array(log["actions"]),
                raw={r: col(lambda i: i["reward_raw"][r]) for r in RAW_KEYS},
                ending=task.ending, clean=infos[-1]["clean"], steps=len(infos),
                attach_step=int(attached[0]) if len(attached) else None,
                release_step=int(released[0]) if len(released) else None,
                attach_mm=task.attach_error[0] * 1e3 if task.attach_error else None,
                closest_grab_mm=float(closest), peak_wall=float(col(lambda i: i["wall_force_peak"]).max()),
                peak_weld=float(col(lambda i: i["sim"]["weld_force"]).max()),
                final_mm=infos[-1]["target_dist"] * 1e3, final_deg=float(np.rad2deg(infos[-1]["target_angle"])),
                final_gap_mm=infos[-1]["back_gap"] * 1e3)
