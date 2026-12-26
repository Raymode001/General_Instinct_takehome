"""Small pose helpers. A pose is (p, R): position (3,) and rotation matrix (3,3)."""
import mujoco
import numpy as np


def rotvec_to_mat(v):
    q, m = np.zeros(4), np.zeros(9)
    a = np.linalg.norm(v)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v, float) / a if a > 1e-12 else np.array([1.0, 0, 0]), a)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_rotvec(R):
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, mat_to_quat(R), 1.0)
    return v


def angle(Ra, Rb):
    return float(np.linalg.norm(mat_to_rotvec(Ra.T @ Rb)))


def compose(a, b):
    return a[0] + a[1] @ b[0], a[1] @ b[1]


def inverse(a):
    return -a[1].T @ a[0], a[1].T


def facing(azimuth):
    """Upright frame whose z axis points horizontally away from the robot base; y is up."""
    c, s = np.cos(azimuth), np.sin(azimuth)
    return np.array([[-s, 0, c], [c, 0, s], [0, 1, 0]], float)
