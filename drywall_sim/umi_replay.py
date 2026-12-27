"""Plays converted recordings in the simulator and saves what a policy would have seen."""
import numpy as np

from .env import JOINT_SPEED
from .geometry import compose, inverse, mat_to_rotvec
from .home import HOME_Q
from .reward import RAW_KEYS
from .task import DrywallTask


class RobotSheet:
    """What the converter may know about the robot: its kinematics and limits, nothing about the scene."""

    def __init__(self, sim):
        self.ik, self.home_q, self.joint_speed = sim.ik, HOME_Q, JOINT_SPEED
        self.max_dpos, self.max_drot = sim.cfg.max_dpos, sim.cfg.max_drot
        self.panel_half_thickness = sim.cfg.panel_size[2] / 2


def next_action(command, planned, scale):
    """The move from the robot's own commanded pose to the planned one, within the step limits, as -1..1.

    The commanded pose follows from the joint commands, which any robot knows. Movement that the lead
    cap discarded is still missing from it, so the next steps make up for it.
    """
    p, R = compose(inverse(command), planned)
    a = np.r_[p, mat_to_rotvec(R)] / scale
    for part in (a[:3], a[3:]):
        part /= max(1.0, np.linalg.norm(part))
    return a


def replay(task: DrywallTask, seed, conv, recover=True, on_step=None):
    """Plays a converted recording, then waits at its last pose for the episode to end.

    recover=True: every step aims at the next planned pose. False: the relative moves are played as they
    are, so lost movement stays lost (the first version). Neither looks at the panel, wall or any force.
    The returned actions are the ones actually sent.
    """
    obs, log = task.reset(seed), dict(obs=[], actions=[], info=[], reward=[])
    k, closest = 0, np.inf
    while task.ending is None:
        if recover:
            a = next_action(task.sim.command_pose(), conv.poses[min(k + 1, len(conv.poses) - 1)], task.scale)
        else:
            a = conv.actions[k] / task.scale if k < len(conv.actions) else np.zeros(6)
        k += 1
        nxt, reward, _, _, info = task.step(a)
        if task.attach_error is None:
            closest = min(closest, task.sim.grab_error()[0] * 1e3)
        log["obs"].append(obs)
        log["actions"].append(np.clip(a, -1, 1))
        log["info"].append(info)
        log["reward"].append(reward)
        obs = nxt
        if on_step:
            on_step(k, info)
    infos = log["info"]
    col = lambda f: np.array([f(i) for i in infos])
    attached = np.flatnonzero(col(lambda i: i["sim"]["attached_now"]))
    released = np.flatnonzero(col(lambda i: i["sim"]["fixture_on_now"]))
    return dict(obs=np.array(log["obs"] + [obs]), actions=np.array(log["actions"]),
                reward=np.array(log["reward"]),
                raw={r: col(lambda i: i["reward_raw"][r]) for r in RAW_KEYS},
                ending=task.ending, clean=infos[-1]["clean"], steps=len(infos),
                attach_step=int(attached[0]) if len(attached) else None,
                release_step=int(released[0]) if len(released) else None,
                attach_mm=task.attach_error[0] * 1e3 if task.attach_error else None,
                closest_grab_mm=float(closest), peak_wall=float(col(lambda i: i["wall_force_peak"]).max()),
                peak_weld=float(col(lambda i: i["sim"]["weld_force"]).max()),
                final_mm=infos[-1]["target_dist"] * 1e3, final_deg=float(np.rad2deg(infos[-1]["target_angle"])),
                final_gap_mm=infos[-1]["back_gap"] * 1e3)
