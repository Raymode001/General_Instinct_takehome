"""Breakable weld: a stand-in for a suction cup, and (without a limit) for the wall fixture."""
import math

import mujoco
import numpy as np

from .geometry import mat_to_quat


def _cross(a, b):
    """np.cross, but fast for single vectors; this runs every 2 ms."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class Weld:
    """Rigid link that holds the panel to `holder` ('tool' or the fixed 'world')."""

    def __init__(self, model, data, name, max_force=np.inf, max_torque=np.inf):
        self.m, self.d = model, data
        self.id = model.equality(name).id
        self.holder = model.eq_obj1id[self.id]
        self.panel = model.eq_obj2id[self.id]
        self.dof = model.joint("panel_free").dofadr[0]
        self.max_force, self.max_torque = max_force, max_torque

    @property
    def active(self):
        return bool(self.d.eq_active[self.id])

    def attach(self):
        """Freeze the panel's CURRENT offset from the holder, so nothing jumps when it switches on."""
        hp, hR = self._pose(self.holder)
        pp, pR = self._pose(self.panel)
        data = self.m.eq_data[self.id]
        data[0:3] = pR.T @ (hp - pp) if self.holder else 0     # weld point, seen from the panel
        data[3:6] = 0 if self.holder else pp                   # same point, seen from the holder
        data[6:10] = mat_to_quat(hR.T @ pR)                    # panel rotation relative to holder
        data[10] = 1.0
        self.d.eq_active[self.id] = 1

    def release(self):
        self.d.eq_active[self.id] = 0

    def wrench(self):
        """(force N, torque Nm) the weld puts on the panel at the holder's origin, world axes."""
        rows = (self.d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (self.d.efc_id == self.id)
        if not rows.any():
            return np.zeros(3), np.zeros(3)
        # The solver stores forces per constraint row. J^T turns them into the force and
        # torque felt by the panel's own free joint (torque in panel axes, about its centre).
        out = np.zeros(self.m.nv)
        mujoco.mj_mulJacTVec(self.m, self.d, out, np.where(rows, self.d.efc_force, 0.0))
        force = out[self.dof:self.dof + 3]
        hp, _ = self._pose(self.holder)
        pp, pR = self._pose(self.panel)
        torque = pR @ out[self.dof + 3:self.dof + 6] + _cross(pp - hp, force)
        return force, torque

    def check(self):
        """Call after every physics step. Returns (force, torque, broke) magnitudes."""
        if not self.active:
            return 0.0, 0.0, False
        f, t = (math.sqrt(x @ x) for x in self.wrench())
        broke = (f > self.max_force or t > self.max_torque)
        if broke:
            self.release()
        return f, t, broke

    def _pose(self, body):
        return self.d.xpos[body].copy(), self.d.xmat[body].reshape(3, 3).copy()
