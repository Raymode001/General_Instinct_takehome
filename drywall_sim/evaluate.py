"""Runs a policy from one random start and notes how far it got. Used from stage 5 on."""
import numpy as np

from .script import TaskScript

POINTS = ("attached", "lifted", "touched_wall", "released")


def _rot(x):
    a, b = x[..., :3], x[..., 3:]
    return np.stack([a, b, np.cross(a, b)], -1)


def panel_in_target(obs):
    """From observations: (position in mm, tilt in deg) of the panel seen from the target. z points into the wall, 0 = flush."""
    Rt, Rp = _rot(obs[:, 3:9]), _rot(obs[:, 12:18])
    p = obs[:, :3] + np.einsum("nij,nj->ni", Rt, obs[:, 9:12])
    return p * 1e3, np.rad2deg(np.arccos(np.clip((Rt @ Rp)[:, 2, 2], -1, 1)))


def carry_moves(obs, act):
    """Commanded move (mm per step) in the middle of the carry: panel held, away from rack and wall."""
    d = np.linalg.norm(obs[:len(act), :3], axis=1)
    on = np.flatnonzero((obs[:len(act), 18] > 0.5) & (d > 0.15) & (d < 0.55))
    return np.linalg.norm(act[on, :3], axis=1) * 25 if len(on) else np.array([])


def swing(m):
    """(typical low-to-high range in mm, strongest rhythm in seconds) after removing the slow trend."""
    if len(m) < 24:
        return None
    x = m - np.convolve(np.pad(m, 10, mode="edge"), np.ones(21) / 21, "valid")
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)), 256))
    freq = np.fft.rfftfreq(256, 0.1)
    return np.percentile(x, 95) - np.percentile(x, 5), 1 / freq[np.argmax(f * (freq > 0.2))]


class Watched:
    """A task whose step() goes through the measuring code; everything else is the task's own."""

    def __init__(self, task, step):
        self._task, self.step = task, step

    def __getattr__(self, name):
        return getattr(self._task, name)


def rollout(task, policy, seed, on_step=None):
    """`touched_wall` means: while the panel was held. Trajectories are not returned on purpose:
    evaluation starts must never become training data. policy None = the scripted expert, which reads exact poses."""
    obs = task.reset(seed)
    if policy is not None:
        policy.reset()
    reached = dict.fromkeys(POINTS)
    peak = weld = torque = score = 0.0
    where, seen, sent, tilt = "air", [], [], None
    info = None

    def step(a):
        nonlocal obs, info, peak, weld, torque, score, where, tilt
        held = task.sim.weld.active
        seen.append(obs)
        sent.append(np.clip(a, -1, 1))
        out = task.step(a)
        obs, reward, _, _, info = out
        score += reward * task.weights.discount ** (task.steps - 1)
        c = info["sim"]["contacts"]
        held |= info["sim"]["attached_now"]
        for name, now in (("attached", info["attach_error"] is not None), ("lifted", task.lifted),
                          ("touched_wall", held and ("panel", "wall") in c), ("released", info["fixture_on"])):
            if now and reached[name] is None:
                reached[name] = task.steps
                if name == "touched_wall":
                    tilt = float(panel_in_target(seen[-1][None])[1][0])
        peak = max(peak, info["wall_force_peak"])
        weld, torque = info["sim"]["weld_force"], info["sim"]["weld_torque"]
        where = "wall" if ("panel", "wall") in c else "rack" if ("panel", "rack") in c else "air"
        if on_step:
            on_step(info)
        return out

    if policy is None:              # the scripted expert, measured by exactly the same code
        TaskScript(Watched(task, step)).run()
    else:
        while task.ending is None:
            step(policy.act(obs))
    r = dict(seed=seed, ending=task.ending, clean=info["clean"], seconds=task.steps * task.sim.cfg.control_dt,
             final_mm=info["target_dist"] * 1e3, final_deg=float(np.rad2deg(info["target_angle"])),
             final_gap_mm=info["back_gap"] * 1e3, peak_wall=peak, last_weld_force=weld, last_weld_torque=torque, score=score,
             reached=reached, off_target_touch=info["off_target_touch"], rack_touch=info["rack_touch"], where=where)
    sw = swing(carry_moves(np.array(seen), np.array(sent)))
    r |= dict(tilt_before_touch=tilt, swing_mm=sw and float(sw[0]))
    r["cause"] = cause(r)
    return r


def cause(r):
    """One plain reason per run."""
    at, e = r["reached"], r["ending"]
    if e == "success":
        return "success"
    if e == "timeout":
        return ("time ran out: never attached" if not at["attached"] else
                "time ran out: attached, never lifted" if not at["lifted"] else
                "time ran out: never reached the wall" if not at["touched_wall"] else
                "time ran out: touched the wall, never flush for 0.3 s" if not at["released"] else "time ran out after release")
    if e == "weld_broken":
        return f"weld broke at the {r['where']}" if r["where"] != "air" else "weld broke in the air"
    if e == "wall_force":
        return "pressed the wall above 20 N"
    return {"robot_hit": "robot hit something", "dropped": "panel fell"}[e] + ("" if at["attached"] else " before attaching")
