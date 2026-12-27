"""Drywall environment: reset(seed) and step(action) at 10 Hz. No reward here (stage 1)."""
import math

import mujoco
import numpy as np

from .config import Config
from .geometry import angle, compose, mat_to_quat, rotvec_to_mat
from .home import HOME_Q
from .ik import IKSolver
from .seeds import check_seed
from .scene import build_model, panel_on_rack, rack_pose, target_pose
from .weld import Weld

JOINT_SPEED = np.array([2.175] * 4 + [2.61] * 3)  # Franka datasheet limits, rad/s


class DrywallEnv:
    """action = [dx dy dz, rx ry rz, grip]

    dx..dz: metres, rx..rz: rotation vector in radians, both in the tool's own axes and
    relative to the last commanded pose. grip > 0.5 asks to attach, otherwise release.
    """

    def __init__(self, cfg: Config = None):
        self.cfg = cfg or Config()
        self.m = build_model(self.cfg)
        self.d = mujoco.MjData(self.m)
        self.ik = IKSolver(self.m, HOME_Q)
        self.weld = Weld(self.m, self.d, "tool_weld", self.cfg.weld_max_force, self.cfg.weld_max_torque)
        self.fixture = Weld(self.m, self.d, "fixture_weld")
        self.substeps = round(self.cfg.control_dt / self.cfg.sim_dt)
        self.site = self.m.site("tool_tip").id
        self.panel_body = self.m.body("panel").id
        self.pj = self.m.joint("panel_free").qposadr[0]
        # The joint motors act like springs (kp) with dampers (kd).
        self.kp = self.m.actuator_gainprm[:7, 0].copy()
        self.kd = self.m.dof_damping[:7] - self.m.actuator_biasprm[:7, 2]
        self.target = target_pose(self.cfg)
        self.kind = [self._kind(self.m.geom(g).name) for g in range(self.m.ngeom)]
        self._jp, self._jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.after_physics = None  # optional check run every 2 ms; returning True ends the step
        self.q_lo, self.q_hi = self.m.jnt_range[:7].T.copy()
        self.contacts_now = {}     # contacts in the latest 2 ms: {(kind, kind): normal force}

    @staticmethod
    def _kind(name):
        if name.startswith("rack"):
            return "rack"
        return name if name in ("panel", "wall", "floor") else "cup" if name == "tool_cup" else "robot"

    # ---------------------------------------------------------------- reset
    def reset(self, seed=None, start=None):
        """Random start from `seed`, or a fixed one with start=(side m, lean rad, yaw rad)."""
        c = self.cfg
        if start is None:
            rng = np.random.default_rng(check_seed(seed))
            start = (rng.uniform(-c.start_side, c.start_side), rng.uniform(*c.start_lean),
                     rng.uniform(-c.start_yaw, c.start_yaw))
        self.start = start
        mujoco.mj_resetData(self.m, self.d)
        p, R = rack_pose(c, start[2])
        self.m.body("rack").pos, self.m.body("rack").quat = p, mat_to_quat(R)
        placed = panel_on_rack(c, *start)
        self.d.qpos[:7] = self.d.ctrl[:7] = HOME_Q
        self.d.qpos[self.pj:self.pj + 3], self.d.qpos[self.pj + 3:self.pj + 7] = placed[0], mat_to_quat(placed[1])
        self.q_cmd = HOME_Q.copy()   # requested path: deltas from step() add up here
        self.q_ref = HOME_Q.copy()   # smoothed version, what the motors are told
        self.qd_ref = np.zeros(7)
        self.payload = 0.0           # 0..1, how much of the payload torque is phased in
        self.grip_used = False  # one attachment per "grip" request; see step()
        mujoco.mj_forward(self.m, self.d)
        for _ in range(round(c.settle_time / c.sim_dt)):
            mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0
        self.d.time = 0
        mujoco.mj_forward(self.m, self.d)
        self.settle_shift = float(np.linalg.norm(self.panel_pose()[0] - placed[0]))
        return self.obs()

    # ---------------------------------------------------------------- step
    def step(self, action):
        a = np.asarray(action, float)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("action must be 7 finite numbers")
        c = self.cfg
        info = dict(attached_now=False, weld_broke=False, fixture_on_now=False, lead_capped=False,
                    max_lead_pos=0.0, max_lead_rot=0.0, weld_force=0.0, weld_torque=0.0, contacts={})
        self._grip(a[6] > 0.5, info)

        dp, dr = (v * min(1.0, cap / max(np.linalg.norm(v), 1e-12))
                  for v, cap in ((a[:3], c.max_dpos), (a[3:6], c.max_drot)))
        goal = compose(self.command_pose(), (dp, rotvec_to_mat(dr)))
        # Very tight tolerance: moves are relative, so leftover errors would add up step after step.
        q_goal, info["ik_pos_err"], info["ik_rot_err"] = self.ik.solve(goal, self.q_cmd, tol_pos=1e-7, tol_rot=1e-7)
        dq = q_goal - self.q_cmd
        dq = dq * min(1.0, float(np.min(JOINT_SPEED * c.control_dt / np.maximum(np.abs(dq), 1e-12)))) / self.substeps

        for _ in range(self.substeps):
            self._advance_command(dq, info)
            self._physics_step(info)
            if self.after_physics and self.after_physics(info):
                break
        info["wall_force"] = self.wall_force()
        return self.obs(), info

    def _grip(self, want, info):
        """Attach if close and square enough; release otherwise.

        After the weld breaks, grip must be let go and requested again. Without that rule a
        broken weld would silently re-attach on the next step.
        """
        if not want:
            if self.weld.active:
                if self.fixture_ready()[0]:
                    self.fixture.attach()
                    info["fixture_on_now"] = True
                self.weld.release()
            self.grip_used = False
        elif not self.weld.active and not self.grip_used:
            dist, ang = self.grab_error()
            if dist <= self.cfg.attach_dist and ang <= self.cfg.attach_angle:
                self.weld.attach()
                self.grip_used = info["attached_now"] = True

    def _advance_command(self, dq, info):
        """Move the motor command forward 2 ms, but keep the tool lead under the cap."""
        c = self.cfg
        # Smooth start and stop: q_ref follows q_cmd like a critically damped spring.
        self.q_cmd = self.q_cmd + dq
        w = c.smooth_rate
        qdd = w * w * (self.q_cmd - self.q_ref) - 2 * w * self.qd_ref
        self.qd_ref = self.qd_ref + qdd * c.sim_dt
        ref = self.q_ref + self.qd_ref * c.sim_dt

        # Lead = how far the tool would move if the arm caught up with its command.
        q = self.d.qpos[:7]
        mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
        lead = ref - q
        dp, dr = self._jp[:, :7] @ lead, self._jr[:, :7] @ lead
        lp, lr = math.sqrt(dp @ dp), math.sqrt(dr @ dr)
        scale = min(1.0, c.max_lead_pos / max(lp, 1e-12), c.max_lead_rot / max(lr, 1e-12))
        if scale < 1:
            # Pull the command back and forget the part that was not executed.
            ref = q + scale * lead
            self.q_cmd = ref.copy()
            info["lead_capped"] = True
        info["max_lead_pos"] = max(info["max_lead_pos"], float(lp * scale))
        info["max_lead_rot"] = max(info["max_lead_rot"], float(lr * scale))
        self.q_ref = np.minimum(np.maximum(ref, self.q_lo), self.q_hi)

        # Feed-forward: torque the motors need anyway to move at this speed and acceleration.
        # Without it they only produce torque by lagging behind the command.
        acc, tau = np.zeros(self.m.nv), np.zeros(self.m.nv)
        acc[:7] = qdd
        mujoco.mj_mulM(self.m, self.d, tau, acc)
        # Same for the panel's estimated weight while attached, so the arm does not sag under it.
        self.payload = min(1.0, self.payload + c.sim_dt / c.payload_ramp) if self.weld.active else 0.0
        if self.payload:
            mujoco.mj_jac(self.m, self.d, self._jp, None, self.d.xpos[self.panel_body], self.weld.holder)
            tau[:7] -= self.payload * c.payload_estimate * (self._jp[:, :7].T @ self.m.opt.gravity)
        self.d.ctrl[:7] = self.q_ref + (self.kd * self.qd_ref + tau[:7]) / self.kp

    def _physics_step(self, info):
        mujoco.mj_step(self.m, self.d)
        f, t, broke = self.weld.check()
        info["weld_force"], info["weld_torque"] = max(info["weld_force"], f), max(info["weld_torque"], t)
        info["weld_broke"] |= broke
        totals = {}
        for k, con in enumerate(self.d.contact):
            if con.dist > 0:
                continue
            pair = tuple(sorted((self.kind[con.geom1], self.kind[con.geom2])))
            totals[pair] = totals.get(pair, 0.0) + self._normal_force(k)
        self.contacts_now = totals
        for pair, f in totals.items():
            info["contacts"][pair] = max(info["contacts"].get(pair, 0.0), f)

    # ---------------------------------------------------------------- measurements
    def _normal_force(self, k):
        w = np.zeros(6)
        mujoco.mj_contactForce(self.m, self.d, k, w)
        return float(w[0])

    def wall_force(self):
        return sum(self._normal_force(k) for k, c in enumerate(self.d.contact)
                   if {self.kind[c.geom1], self.kind[c.geom2]} == {"panel", "wall"})

    def tool_pose(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def command_pose(self):
        return self.ik.fk(self.q_cmd)

    def panel_pose(self):
        return self.d.xpos[self.panel_body].copy(), self.d.xmat[self.panel_body].reshape(3, 3).copy()

    def grab_error(self):
        p, R = self.panel_pose()
        tp, tR = self.tool_pose()
        return float(np.linalg.norm(p - R[:, 2] * self.cfg.panel_size[2] / 2 - tp)), angle(R, tR)

    def target_error(self):
        p, R = self.panel_pose()
        return float(np.linalg.norm(p - self.target[0])), angle(R, self.target[1])

    def back_gap(self):
        """Largest distance from the panel's back face to the wall (the face is flat, so a corner)."""
        p, R = self.panel_pose()
        w, h, t = np.array(self.cfg.panel_size) / 2
        return max(self.cfg.wall_x - (p + R @ np.array([x, y, t]))[0] for x in (-w, w) for y in (-h, h))

    def fixture_ready(self):
        """(ok, details). All three conditions must hold at the moment of release."""
        dist, ang = self.target_error()
        touching = any(c.dist <= 0 and {self.kind[c.geom1], self.kind[c.geom2]} == {"panel", "wall"}
                       for c in self.d.contact)
        gap = self.back_gap()
        ok = dist <= self.cfg.fixture_dist and ang <= self.cfg.fixture_angle and touching and gap <= self.cfg.fixture_gap
        return ok, dict(dist=dist, angle=ang, touching=touching, back_gap=gap)

    def deepest_overlap(self):
        return max([0.0] + [-float(c.dist) for c in self.d.contact])

    def obs(self):
        tp, tR = self.tool_pose()
        pp, pR = self.panel_pose()
        return dict(joint_pos=self.d.qpos[:7].copy(), joint_vel=self.d.qvel[:7].copy(),
                    tool_pos=tp, tool_quat=mat_to_quat(tR), attached=self.weld.active,
                    # Exact in simulation only; on a real robot these need cameras.
                    panel_pos=pp, panel_quat=mat_to_quat(pR),
                    target_pos=self.target[0].copy(), target_quat=mat_to_quat(self.target[1]))
