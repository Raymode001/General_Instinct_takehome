"""Inverse kinematics: find joint angles that put the tool at a wanted pose."""
import mujoco
import numpy as np

from .geometry import mat_to_rotvec


class IKSolver:
    def __init__(self, model, posture, damping=0.02, posture_gain=0.05, margin=0.02):
        self.m = model
        self.d = mujoco.MjData(model)  # private scratch copy: solving never moves the real robot
        self.site = model.site("tool_tip").id
        self.lo = model.jnt_range[:7, 0] + margin
        self.hi = model.jnt_range[:7, 1] - margin
        self.posture = np.array(posture, float)
        # Joint 1 only aims the arm left/right, so it has no preferred angle.
        self.posture_w = np.array([0, 1, 1, 1, 1, 1, 1.0])
        self.damping, self.posture_gain = damping, posture_gain
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def fk(self, q):
        """Forward kinematics: tool pose for joint angles q."""
        self.d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def jacobian(self, q):
        """6x7 matrix: joint speeds -> tool velocity (3 linear, 3 angular), world axes."""
        self.fk(q)
        mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
        return np.vstack([self._jp[:, :7], self._jr[:, :7]])

    def solve(self, target, q0, iters=100, tol_pos=1e-4, tol_rot=1e-3):
        """Returns (q, position error in m, rotation error in rad). q0 is the starting guess."""
        q = np.clip(q0, self.lo, self.hi)
        for i in range(iters + 1):
            J = self.jacobian(q)
            p = self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            err = np.concatenate([target[0] - p, R @ mat_to_rotvec(R.T @ target[1])])
            ep, er = np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
            if (ep < tol_pos and er < tol_rot) or i == iters:
                return q, float(ep), float(er)
            # Damped least squares: like solving J dq = err, but refuses huge joint moves.
            Jinv = J.T @ np.linalg.inv(J @ J.T + self.damping**2 * np.eye(6))
            dq = Jinv @ err
            # 7 joints, 6 pose numbers: use the spare freedom to drift to a comfortable posture.
            # Only in the first rounds: the pull itself disturbs the tool a little, so the last rounds
            # must be free to settle exactly. It needs the undamped inverse for the same reason.
            if i < 3:
                exact = J.T @ np.linalg.inv(J @ J.T + 1e-9 * np.eye(6))
                dq += (np.eye(7) - exact @ J) @ (self.posture_gain * self.posture_w * (self.posture - q))
            dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
            q = np.clip(q + dq, self.lo, self.hi)
