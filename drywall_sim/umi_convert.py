"""Recorded hand path -> robot actions. General steps, usable on real and synthetic recordings.

A path is (t, pos, quat): times (n,), positions (n,3) in metres, unit quaternions (n,4), w first.
"""
import numpy as np

from .geometry import compose, inverse, mat_to_rotvec, quat_to_mat, rotvec_to_mat

SMOOTH_SIGMA = 0.05   # s. Leaves slow motion alone, cuts 6 Hz tremor to 17 % and 8 Hz to 4 %.


def continuous_quats(q):
    """q and -q are the same rotation; pick signs so neighbours never flip."""
    q = np.array(q, float)
    flips = np.sum(q[1:] * q[:-1], axis=1) < 0
    q[1:] *= np.where(np.cumsum(flips) % 2, -1.0, 1.0)[:, None]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def smooth(pos, quat, dt, sigma=SMOOTH_SIGMA):
    """Weighted average over neighbouring samples (Gaussian), centred, so it adds no delay."""
    r = int(np.ceil(4 * sigma / dt))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * dt / sigma) ** 2)
    k /= k.sum()

    def run(x):
        # Mirror the ends through the end point, so the path does not shrink there.
        x = np.concatenate([2 * x[0] - x[r:0:-1], x, 2 * x[-1] - x[-2:-r - 2:-1]])
        return np.column_stack([np.convolve(c, k, "valid") for c in x.T])
    q = run(continuous_quats(quat))
    return run(pos), q / np.linalg.norm(q, axis=1, keepdims=True)


def resample(t, pos, quat, dt):
    """Poses at a fixed rate, by interpolation. Returns (times, list of poses)."""
    tn = np.arange(t[0], t[-1] + 1e-9, dt)
    p = np.column_stack([np.interp(tn, t, c) for c in pos.T])
    q = np.column_stack([np.interp(tn, t, c) for c in continuous_quats(quat).T])
    return tn, [(a, quat_to_mat(b / np.linalg.norm(b))) for a, b in zip(p, q)]


def relative_actions(poses):
    """Move from each pose to the next, seen from the tool: (n-1, 6), metres and radians."""
    out = []
    for a, b in zip(poses[:-1], poses[1:]):
        p, R = compose(inverse(a), b)
        out.append(np.r_[p, mat_to_rotvec(R)])
    return np.array(out)


def chain(start, actions):
    """Undo relative_actions: rebuild the poses."""
    poses = [start]
    for a in actions:
        poses.append(compose(poses[-1], (a[:3], rotvec_to_mat(a[3:]))))
    return poses
