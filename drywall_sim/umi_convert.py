"""Recorded hand path -> robot actions. General steps, usable on real and synthetic recordings.

A path is (t, pos, quat): times (n,), positions (n,3) in metres, unit quaternions (n,4), w first.
"""
import numpy as np

from .geometry import compose, inverse, mat_to_rotvec, quat_to_mat, rotvec_to_mat

SMOOTH_SIGMA = 0.065  # s. Cuts 6 Hz tremor to about 10 % and 8 Hz to 1 %.


def continuous_quats(q):
    """q and -q are the same rotation; pick signs so neighbours never flip."""
    q = np.array(q, float)
    flips = np.sum(q[1:] * q[:-1], axis=1) < 0
    q[1:] *= np.where(np.cumsum(flips) % 2, -1.0, 1.0)[:, None]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def smooth(pos, quat, dt, sigma=SMOOTH_SIGMA):
    """Weighted average over neighbouring samples, centred, so it adds no delay.

    A plain average cuts corners. Smoothing what the first pass removed and adding it back
    (weights 2k - k*k) keeps the shape of the path much better at the same tremor removal.
    """
    r = int(np.ceil(4 * sigma / dt))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * dt / sigma) ** 2)
    k /= k.sum()
    k = 2 * np.pad(k, r) - np.convolve(k, k)
    r *= 2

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


# ==================================================================== a whole recording -> actions
# Everything below may use only the Recording (device data and readings with errors), the known
# mounting in umi_layout, and the robot's own kinematics and limits. Never a true pose.
from dataclasses import dataclass, field  # noqa: E402

from .umi_layout import MARKER_TO_TARGET, SIGNAL_DELAY, TOOL_TO_CAMERA  # noqa: E402

DT = 0.1
MAX_GAP = 0.5            # s of lost tracking that is still bridged
MAX_SPEED = 2.0          # m/s, faster is a tracking jump
REACH_POS, REACH_ROT = 0.002, np.deg2rad(1)
NEAR = 0.02              # m, "the last 20 mm"
# Contact correction. At the attach signal the cup was in front of the grab point: aim for the middle
# of what the 5 mm rule accepts. The rule then locks the panel about 4.3 mm from the tool (stage 2).
AIM_GAP, LOCKED_GAP = 0.0035, 0.0043
# At the release signal the panel was flush on the wall: aim for the middle of the usable 0-1.4 mm of
# push (20 N limit at about 14 N per mm).
PRESS = 0.0007
# Steady contacts (option A). Slow hand sway cannot be told from intended motion by its speed, but while
# something is being attached or pressed flush, the person means to hold still.
STILL = 0.005            # m, "at the grab point": about three times the typical sway
BLEND = 0.3              # s, to fade from the recorded path to the steady one and back
SETTLE = 0.5             # s at rest on the wall before the release: the 0.3 s rule plus 0.2 s to come to rest


class Rejected(Exception):
    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass
class Converted:
    actions: np.ndarray            # (n, 6) in metres and radians, relative, 10 Hz
    grip: np.ndarray               # (n,) the person's attach signal, as a label
    poses: list                    # commanded tool poses in the robot frame, before each action and after the last
    source_time: np.ndarray        # recording time each pose belongs to
    stats: dict = field(default_factory=dict)


def _fill_gaps(rec):
    ok = np.isfinite(rec.pos[:, 0])
    idx = np.flatnonzero(ok)
    gaps = np.diff(rec.t[idx])
    longest = float(max(gaps.max(), rec.t[idx[0]] - rec.t[0], rec.t[-1] - rec.t[idx[-1]]))
    if longest > MAX_GAP:
        raise Rejected("tracking_lost", f"no tracking for {longest:.2f} s (limit {MAX_GAP} s)")
    speed = np.linalg.norm(np.diff(rec.pos[idx], axis=0), axis=1) / gaps
    if speed.max() > MAX_SPEED:
        raise Rejected("tracking_lost", f"path jumps at {speed.max():.1f} m/s (limit {MAX_SPEED} m/s)")
    q = continuous_quats(rec.quat[idx])
    fill = lambda x: np.column_stack([np.interp(rec.t, rec.t[idx], c) for c in x.T])
    quat = fill(q)
    return fill(rec.pos[idx]), quat / np.linalg.norm(quat, axis=1, keepdims=True), int((~ok).sum())


def _average(pos, quat, mask):
    q = quat[mask].mean(0)
    return pos[mask].mean(0), quat_to_mat(q / np.linalg.norm(q))


def _ramp(t, a, b):
    x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return x * x * (3 - 2 * x)


def _contact_correction(t, pos, quat, t_attach, t_release, target, panel, press, half_thickness):
    """Shift the path so that the two known contacts happen where the readings say."""
    at_grab = _average(pos, quat, (t >= t_attach + 0.05) & (t <= t_attach + 0.2))
    want_grab = compose(panel, (np.array([0, 0, -half_thickness - AIM_GAP]), np.eye(3)))
    at_wall = _average(pos, quat, (t >= t_release - 0.2) & (t <= t_release))
    # Flush contact fixes distance and tilt to the wall, not where on the wall the panel sits.
    held = compose(at_wall, (np.array([0, 0, LOCKED_GAP + half_thickness]), np.eye(3)))
    rel = compose(inverse(target), held)
    tilt = mat_to_rotvec(rel[1]) * [0, 0, 1]
    want_wall = compose(compose(target, (rel[0] * [1, 1, 0] + [0, 0, press], rotvec_to_mat(tilt))), inverse(
        (np.array([0, 0, LOCKED_GAP + half_thickness]), np.eye(3))))
    shift = lambda want, have: (want[0] - have[0], mat_to_rotvec(want[1] @ have[1].T))
    (ga, ra), (gw, rw) = shift(want_grab, at_grab), shift(want_wall, at_wall)

    # Full strength from 6 cm before each contact, fading in between.
    first_near = lambda c, before: t[np.flatnonzero((np.linalg.norm(pos - c, axis=1) > 0.06) & (t < before))[-1]]
    a0, w0 = first_near(at_grab[0], t_attach), first_near(at_wall[0], t_release)
    wa = _ramp(t, 0, a0) * (1 - _ramp(t, t_attach + 0.5, w0))
    ww = _ramp(t, t_attach + 0.5, w0)
    dp, dr = wa[:, None] * ga + ww[:, None] * gw, wa[:, None] * ra + ww[:, None] * rw
    newq = np.array([_quat(rotvec_to_mat(r) @ quat_to_mat(q)) for r, q in zip(dr, quat)])
    return pos + dp, newq, want_grab, want_wall, dict(
        correction_attach_mm=float(np.linalg.norm(ga)) * 1e3, correction_attach_deg=float(np.rad2deg(np.linalg.norm(ra))),
        correction_wall_mm=float(np.linalg.norm(gw)) * 1e3, correction_wall_deg=float(np.rad2deg(np.linalg.norm(rw))),
        correction_max_mm=float(np.linalg.norm(dp, axis=1).max()) * 1e3)


def _mix(a, b, w):
    """Pose between a (w=0) and b (w=1)."""
    return a[0] + w * (b[0] - a[0]), a[1] @ rotvec_to_mat(w * mat_to_rotvec(a[1].T @ b[1]))


def _steady_contacts(t, pos, quat, t_attach, t_release, grab, wall):
    """Hold still while attaching; straight line at constant speed for the last 20 mm to the wall, then hold.

    `grab` and `wall` are the corrected contact poses, estimated from the recording and its readings.
    """
    path = [(p, quat_to_mat(q)) for p, q in zip(pos, quat)]
    away = np.linalg.norm(pos - grab[0], axis=1) > STILL
    before, after = np.flatnonzero(away & (t < t_attach)), np.flatnonzero(away & (t > t_attach))
    t0, t1 = t[before[-1]], t[after[0]]
    w = _ramp(t, t0 - BLEND, t0) * (1 - _ramp(t, t1, t1 + BLEND))

    distance = (wall[0] - pos) @ wall[1][:, 2]             # along the tool axis, which points into the wall
    i = np.flatnonzero((distance > NEAR) & (t < t_release))[-1]
    entry, arrive = path[i], max(t[i] + DT, t_release - SETTLE)
    out = []
    for tk, wk, pose in zip(t, w, path):
        if tk > t[i]:
            line = _mix(entry, wall, min(1.0, (tk - t[i]) / (arrive - t[i])))
            pose = _mix(line, pose, float(_ramp(tk, t_release, t_release + BLEND)))
        elif wk > 0:
            pose = _mix(pose, grab, wk)
        out.append(pose)
    return np.array([x[0] for x in out]), np.array([_quat(x[1]) for x in out]), dict(
        hold_attach_s=float(t1 - t0), wall_approach_s=float(arrive - t[i]),
        wall_approach_mm_s=float(np.linalg.norm(wall[0] - entry[0]) / (arrive - t[i])) * 1e3)


def _quat(R):
    from .geometry import mat_to_quat
    return mat_to_quat(R)


def _near_masks(t, pos, t_attach, t_release):
    """Samples in the last 20 mm before the attach and before the wall."""
    out = []
    for te in (t_attach, t_release):
        end = pos[np.argmin(np.abs(t - te))]
        far = np.flatnonzero((np.linalg.norm(pos - end, axis=1) > NEAR) & (t < te))
        out.append((t > (t[far[-1]] if len(far) else t[0])) & (t <= te))
    return out


def _limit_steps(times, poses, max_dpos, max_drot):
    """Where one 0.1 s step is too large, take more steps for the same stretch. The path keeps its shape."""
    tn, out, slowed = [times[0]], [poses[0]], 0
    for t0, t1, a, b in zip(times[:-1], times[1:], poses[:-1], poses[1:]):
        p, R = compose(inverse(a), b)
        w = mat_to_rotvec(R)
        n = max(1, int(np.ceil(max(np.linalg.norm(p) / max_dpos, np.linalg.norm(w) / max_drot) - 1e-9)))
        slowed += n > 1
        for i in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * i / n, a[1] @ rotvec_to_mat(w * i / n)))
            tn.append(t0 + (t1 - t0) * i / n)
    return np.array(tn), out, slowed


def convert(rec, robot, correct_contacts=True, steady_contacts=False):
    """Recording -> Converted, or raises Rejected. `robot` offers ik, home_q, joint_speed, max_dpos,
    max_drot and panel_half_thickness: the arm and tool data sheet, nothing about the scene."""
    t = rec.t
    pos, quat, n_lost = _fill_gaps(rec)

    # Camera path -> tool path -> robot frame, through the marker both sides can see.
    to_robot = compose(rec.marker_in_robot, inverse(rec.marker_in_recording))
    cam_to_tool = inverse(TOOL_TO_CAMERA)
    tool = [compose(to_robot, compose((p, quat_to_mat(q)), cam_to_tool)) for p, q in zip(pos, quat)]
    pos, quat = np.array([x[0] for x in tool]), continuous_quats([_quat(x[1]) for x in tool])

    t_attach, t_release = rec.attach_signal - SIGNAL_DELAY, rec.release_signal - SIGNAL_DELAY
    raw = pos
    pos, quat = smooth(pos, quat, t[1] - t[0])
    moved = np.linalg.norm(pos - raw, axis=1) * 1e3
    before_attach, before_wall = _near_masks(t, pos, t_attach, t_release)
    stats = dict(samples_lost=n_lost, smoothing_median_mm=float(np.median(moved)), smoothing_max_mm=float(moved.max()),
                 smoothing_attach_max_mm=float(moved[before_attach].max()), smoothing_wall_max_mm=float(moved[before_wall].max()),
                 smoothing_attach_median_mm=float(np.median(moved[before_attach])),
                 smoothing_wall_median_mm=float(np.median(moved[before_wall])))
    if correct_contacts:
        target = compose(rec.marker_in_robot, MARKER_TO_TARGET)
        pos, quat, grab, wall, s = _contact_correction(t, pos, quat, t_attach, t_release, target, rec.panel_in_robot, PRESS,
                                                       robot.panel_half_thickness)
        stats |= s
        if steady_contacts:
            corrected = pos
            pos, quat, s = _steady_contacts(t, pos, quat, t_attach, t_release, grab, wall)
            stats |= s | dict(steady_max_mm=float(np.linalg.norm(pos - corrected, axis=1).max()) * 1e3)

    times, poses = resample(t, pos, quat, DT)
    # The robot starts from its own rest pose, which it knows from its joint sensors.
    times, poses, slowed = _limit_steps(np.r_[times[0], times], [robot.ik.fk(robot.home_q)] + poses,
                                        robot.max_dpos, robot.max_drot)
    stats |= dict(steps=len(poses) - 1, slowed_steps=slowed)
    _check_reach(poses, times, robot)
    grip = ((times[1:] >= t_attach) & (times[1:] < t_release)).astype(float)
    return Converted(relative_actions(poses), grip, poses, times, stats)


def _check_reach(poses, times, robot):
    q = robot.home_q
    for t, pose in zip(times, poses):
        q_new, ep, er = robot.ik.solve(pose, q)
        if ep > REACH_POS or er > REACH_ROT:
            raise Rejected("out_of_reach", f"at {t:.1f} s the arm stays {ep*1e3:.0f} mm / {np.rad2deg(er):.1f} deg short")
        fast = np.max(np.abs(q_new - q) / DT / robot.joint_speed)
        if fast > 1:
            raise Rejected("out_of_reach", f"at {t:.1f} s a joint would need {fast:.1f}x its top speed")
        q = q_new
