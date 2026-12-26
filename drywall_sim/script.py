"""Runs the fixed waypoint path through env.step(), exactly as a policy would, and logs it."""
import numpy as np

from .geometry import compose, inverse, mat_to_rotvec
from .waypoints import approach_path, back_off, carry_path, interpolate

FINAL_SPEED = 0.003     # m/s, last 6 mm before the wall
TOUCH_FORCE = 2.0       # N, stop pushing once the wall pushes back this hard
FLUSH_GAP = 0.001       # m, and the whole back face is this close


class ScriptRun:
    def __init__(self, env, on_step=None):
        self.env, self.on_step = env, on_step
        self.log = []       # (phase, info) for each 0.1 s step
        self.grip = 0.0

    def _step(self, phase, pose):
        """Command one step towards `pose` (step() itself caps how far it goes)."""
        rel = compose(inverse(self.env.command_pose()), pose)
        _, info = self.env.step(np.r_[rel[0], mat_to_rotvec(rel[1]), self.grip])
        info["target_dist"], info["target_angle"] = self.env.target_error()
        self.log.append((phase, info))
        if self.on_step:
            self.on_step(phase, info)
        return info

    def _follow(self, path):
        for phase, wp, speed in path:
            for pose in interpolate(self.env.command_pose(), wp, speed * self.env.cfg.control_dt, np.deg2rad(4)):
                self._step(phase, pose)

    def _hold(self, phase, n):
        pose = self.env.command_pose()
        for _ in range(n):
            self._step(phase, pose)

    def run(self):
        env = self.env
        self._follow(approach_path(env.cfg, env.panel_pose()))
        self._hold("approach", 5)
        self.grip = 1.0
        self._hold("attach", 3)
        if env.weld.active:
            tool_in_panel = compose(inverse(env.panel_pose()), env.tool_pose())
            path, goal = carry_path(env.cfg, env.command_pose(), tool_in_panel)
            self._follow(path)
            self._hold("pre_place", 5)
            # Slow guarded approach: creep forward until the wall is felt and the panel is flush.
            pose = env.command_pose()
            step = np.array([FINAL_SPEED * env.cfg.control_dt, 0, 0])
            for _ in range(60):
                if not env.weld.active or (env.wall_force() >= TOUCH_FORCE and env.back_gap() <= FLUSH_GAP):
                    break
                pose = env.command_pose()[0] + step, goal[1]
                self._step("final", pose)
            self._hold("final", 5)
            self.pre_release = env.fixture_ready()
            self.grip = 0.0
            self._hold("release", 5)
            self._follow([("retreat", back_off(env.command_pose(), 0.08), 0.05)])
            self._hold("retreat", 10)
        return self.summary()

    def summary(self):
        """Numbers for test 3, plus the list of rule violations (empty = clean)."""
        env, bad = self.env, []
        wall_peak = 0.0
        for k, (phase, i) in enumerate(self.log):
            for pair, force in i["contacts"].items():
                if "robot" in pair or "cup" in pair:
                    if pair != ("cup", "panel"):
                        bad.append((k, phase, pair))
                elif pair == ("panel", "rack"):
                    if phase not in ("approach", "attach", "lift"):
                        bad.append((k, phase, pair))
                elif pair == ("panel", "wall"):
                    wall_peak = max(wall_peak, force)
                    near = i["target_dist"] <= 0.02 and i["target_angle"] <= np.deg2rad(5)
                    if phase not in ("final", "release", "retreat") or not near:
                        bad.append((k, phase, pair))
                else:
                    bad.append((k, phase, pair))
        # Once the panel has left the rack it must not touch it again.
        rack = [("panel", "rack") in i["contacts"] for _, i in self.log]
        if any(rack[j] and not rack[j - 1] for j in range(1, len(rack))):
            bad.append(("panel touched the rack again after lift-off",))
        carried = [i for _, i in self.log]
        dist, ang = env.target_error()
        r = dict(attached=any(i["attached_now"] for i in carried), weld_broke=any(i["weld_broke"] for i in carried),
                 fixture_on=env.fixture.active, violations=bad, wall_peak_n=wall_peak,
                 final_dist_mm=dist * 1e3, final_angle_deg=float(np.rad2deg(ang)), final_gap_mm=env.back_gap() * 1e3,
                 weld_peak_n=max(i["weld_force"] for i in carried), weld_peak_nm=max(i["weld_torque"] for i in carried),
                 max_lead_mm=max(i["max_lead_pos"] for i in carried) * 1e3,
                 capped_steps=sum(i["lead_capped"] for i in carried), steps=len(carried),
                 ik_err_mm=max(i["ik_pos_err"] for i in carried) * 1e3)
        r["success"] = bool(r["attached"] and not r["weld_broke"] and r["fixture_on"] and not bad
                            and wall_peak < 20 and dist <= 0.02 and ang <= np.deg2rad(5) and not env.weld.active)
        return r
