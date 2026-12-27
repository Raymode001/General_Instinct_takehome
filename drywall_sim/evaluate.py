"""Runs a policy from one random start and notes how far it got. Used from stage 5 on."""
import numpy as np

POINTS = ("attached", "lifted", "touched_wall", "released")


def rollout(task, policy, seed, on_step=None):
    """`touched_wall` means: while the panel was held. Trajectories are not returned on purpose:
    evaluation starts must never become training data."""
    obs = task.reset(seed)
    policy.reset()
    reached = dict.fromkeys(POINTS)
    peak = weld = torque = score = 0.0
    where = "air"
    while task.ending is None:
        held = task.sim.weld.active
        obs, reward, _, _, info = task.step(policy.act(obs))
        score += reward * task.weights.discount ** (task.steps - 1)
        c = info["sim"]["contacts"]
        held |= info["sim"]["attached_now"]
        for name, now in (("attached", info["attach_error"] is not None), ("lifted", task.lifted),
                          ("touched_wall", held and ("panel", "wall") in c), ("released", info["fixture_on"])):
            if now and reached[name] is None:
                reached[name] = task.steps
        peak = max(peak, info["wall_force_peak"])
        weld, torque = info["sim"]["weld_force"], info["sim"]["weld_torque"]
        where = "wall" if ("panel", "wall") in c else "rack" if ("panel", "rack") in c else "air"
        if on_step:
            on_step(info)
    r = dict(seed=seed, ending=task.ending, clean=info["clean"], seconds=task.steps * task.sim.cfg.control_dt,
             final_mm=info["target_dist"] * 1e3, final_deg=float(np.rad2deg(info["target_angle"])),
             final_gap_mm=info["back_gap"] * 1e3, peak_wall=peak, last_weld_force=weld, last_weld_torque=torque, score=score,
             reached=reached, off_target_touch=info["off_target_touch"], rack_touch=info["rack_touch"], where=where)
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
