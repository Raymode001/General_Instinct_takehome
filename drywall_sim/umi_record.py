"""Fakes a hand-held (UMI-style) recording from a successful script run.

`capture` runs the script and keeps the TRUE path. `make_recording` turns it into what a person with
a hand-held device would have produced. Only the Recording goes to the converter.
"""
from dataclasses import dataclass, field

import numpy as np

from .geometry import compose, inverse, mat_to_quat, quat_to_mat, rotvec_to_mat
from .scene import target_pose
from .script import TaskScript
from .task import DrywallTask
from .umi_layout import INSTRUCTION, MARKER_TO_TARGET, RECORD_HZ, SIGNAL_DELAY, TOOL_TO_CAMERA


@dataclass
class HumanEffects:
    """Fixed before the first recording was made (DECISIONS.md, stage 4 step A). Sizes are 3D RMS."""
    tremor_mm: tuple = (0.4, 0.7, 1.4)        # smallest, typical, largest
    tremor_deg: tuple = (0.05, 0.065, 0.09)
    sway_mm: float = 1.5
    sway_deg: float = 0.4
    speed: tuple = (0.65, 1.5)
    pauses: tuple = (0, 3)
    pause_s: tuple = (0.3, 1.0)
    signal_delay: tuple = (0.05, 0.15)
    losses: tuple = (1, 3)
    loss_s: tuple = (0.05, 0.25)
    reading_mm: float = 1.0
    reading_deg: float = 0.2


HIGH_ERROR = HumanEffects(sway_mm=6.1, sway_deg=3.5)   # the UMI paper's mean tracking error


@dataclass
class Recording:
    """What the device and the markers provide. Nothing here is a true pose."""
    t: np.ndarray                  # 60 Hz
    pos: np.ndarray                # camera path in the recording's own frame; nan while tracking is lost
    quat: np.ndarray
    attach_signal: float
    release_signal: float
    marker_in_recording: tuple     # reading, with error
    marker_in_robot: tuple         # reading by the robot's own camera, with error
    panel_in_robot: tuple          # reading of the panel's start pose, with error
    instruction: str = INSTRUCTION


@dataclass
class Truth:
    """Kept apart: used to make views and to score the converter, never by the converter."""
    seed: int
    t: np.ndarray
    tool_pos: np.ndarray
    tool_quat: np.ndarray
    qpos: np.ndarray
    attach: float
    release: float
    rack: tuple = field(default=None)


def capture(seed):
    """Run the script once, noting the true state every 2 ms."""
    task = DrywallTask()
    task.reset(seed)
    s, check, log, ev = task.sim, task.sim.after_physics, [], {}

    def note():
        p, R = s.tool_pose()
        log.append((s.d.time, p, mat_to_quat(R), s.d.qpos.copy()))
    note()

    def watch(info):
        note()
        if s.weld.active:
            ev.setdefault("attach", s.d.time)
        if s.fixture.active:
            ev.setdefault("release", s.d.time)
        return check(info)
    s.after_physics = watch
    if TaskScript(task).run() != "success":
        return None
    t, p, q, qpos = (np.array(x) for x in zip(*log))
    from .umi_convert import continuous_quats
    return Truth(seed, t, p, continuous_quats(q), qpos, ev["attach"], ev["release"],
                 rack=(s.m.body("rack").pos.copy(), s.m.body("rack").quat.copy()))


# -------------------------------------------------------------------- human effects
def _noise(rng, n, band, rms):
    """(n, 3) random wobble with frequencies only inside `band` (Hz) and the given 3D RMS."""
    f = np.fft.rfftfreq(n, 1 / RECORD_HZ)
    keep = (f >= band[0]) & (f <= band[1])
    spec = (rng.normal(size=(3, len(f))) + 1j * rng.normal(size=(3, len(f)))) * keep
    x = np.fft.irfft(spec, n, axis=1).T
    return x * rms / max(np.sqrt(np.mean(np.sum(x**2, axis=1))), 1e-12)


def _typical(rng, lo_mid_hi):
    lo, mid, hi = lo_mid_hi
    return float(np.clip(rng.lognormal(np.log(mid), 0.35), lo, hi))


def _human_clock(rng, fx, script_end):
    """Times at which a person reaches each script moment: uneven speed plus pauses."""
    s = np.arange(0, script_end, 0.002)
    base = np.exp(rng.uniform(*np.log(fx.speed)))                      # this person's overall pace
    wobble = np.interp(s, np.arange(0, script_end + 2, 2.0), rng.uniform(0.85, 1.15, int(script_end / 2) + 2))
    human = np.r_[0, np.cumsum(0.002 / np.clip(base * wobble, *fx.speed))[:-1]]
    for _ in range(rng.integers(fx.pauses[0], fx.pauses[1] + 1)):
        x = np.clip((s - rng.uniform(0.5, script_end - 1.5)) / 0.15, 0, 1)
        human += rng.uniform(*fx.pause_s) * x * x * (3 - 2 * x)        # slows down and speeds up gently
    return s, human


def _reading(rng, pose, fx):
    """A marker measurement: the true pose, a little off."""
    dp = rng.normal(size=3) * fx.reading_mm * 1e-3 / np.sqrt(3)
    dr = rng.normal(size=3) * np.deg2rad(fx.reading_deg) / np.sqrt(3)
    return pose[0] + dp, pose[1] @ rotvec_to_mat(dr)


def make_recording(truth: Truth, cfg, effects: HumanEffects = None, spoil=None):
    """effects=None gives a perfect recording. spoil: None, "tracking_lost" or "out_of_reach".

    Returns the recording, plus two true things for making views: which script moment each sample
    shows, and the true pose of the hand-held tool.
    """
    rng = np.random.default_rng([truth.seed, 1])     # tied to the run, independent of its start pose
    fx = effects
    if fx:
        s, human = _human_clock(rng, fx, truth.t[-1])
    else:
        s = human = truth.t
    t = np.arange(0, human[-1], 1 / RECORD_HZ)
    st = np.interp(t, human, s)
    n = len(t)
    p = np.column_stack([np.interp(st, truth.t, c) for c in truth.tool_pos.T])
    q = np.column_stack([np.interp(st, truth.t, c) for c in truth.tool_quat.T])
    panel = (truth.qpos[0, 7:10], quat_to_mat(truth.qpos[0, 10:14]))

    seen = p     # the pictures of an out-of-reach recording show the normal scene
    if spoil == "out_of_reach":     # the person's rack stood 45-60 cm further away than the robot can use
        d = rng.uniform(0.45, 0.60)
        away = p[np.argmin(np.abs(st - truth.attach))] * [1, 1, 0]
        away = away / np.linalg.norm(away)
        near_rack = np.clip(1.5 - np.abs(st - truth.attach) / 3.0, 0, 1)[:, None]
        p, panel = p + d * near_rack * away, (panel[0] + d * away, panel[1])

    turn = np.zeros((n, 3))
    if fx:
        shake = 1e-3 * (_noise(rng, n, (6, 10), _typical(rng, fx.tremor_mm)) + _noise(rng, n, (0.1, 1), fx.sway_mm))
        p, seen = p + shake, seen + shake
        turn = np.deg2rad(_noise(rng, n, (6, 10), _typical(rng, fx.tremor_deg)) + _noise(rng, n, (0.1, 1), fx.sway_deg))

    # The device's own starting frame: any direction, any place, slightly tilted.
    axis = np.r_[rng.normal(size=2) * 0.05, 1.0]
    own = (rng.uniform(-2, 2, 3), rotvec_to_mat(axis / np.linalg.norm(axis) * rng.uniform(-np.pi, np.pi)))
    R = [quat_to_mat(b / np.linalg.norm(b)) @ rotvec_to_mat(w) for b, w in zip(q, turn)]
    cam = [compose(own, compose((a, r), TOOL_TO_CAMERA)) for a, r in zip(p, R)]
    pos, quat = np.array([c[0] for c in cam]), np.array([mat_to_quat(c[1]) for c in cam])

    def lose(seconds):
        k = max(1, round(seconds * RECORD_HZ))
        a = rng.integers(10, n - k - 10)
        pos[a:a + k] = quat[a:a + k] = np.nan
    if fx:
        for _ in range(rng.integers(fx.losses[0], fx.losses[1] + 1)):
            lose(rng.uniform(*fx.loss_s))
    if spoil == "tracking_lost":
        lose(rng.uniform(0.8, 2.0))

    delay = rng.uniform(*fx.signal_delay) if fx else SIGNAL_DELAY
    marker = compose(target_pose(cfg), inverse(MARKER_TO_TARGET))
    read = (lambda x: _reading(rng, x, fx)) if fx else (lambda x: x)
    rec = Recording(t, pos, quat, float(np.interp(truth.attach, s, human)) + delay,
                    float(np.interp(truth.release, s, human)) + delay,
                    read(compose(own, marker)), read(marker), read(panel))
    return rec, st, list(zip(seen, R))


# -------------------------------------------------------------------- views
def render_views(truth: Truth, script_times, hand, size=224):
    """Wrist and fixed views, robot hidden (a person holds the tool). Lists of uint8 images."""
    import mujoco
    task = DrywallTask()
    m, d = task.sim.m, task.sim.d
    m.body("rack").pos, m.body("rack").quat = truth.rack
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = opt.geomgroup[3] = 0
    wrist, fixed = [], []
    with mujoco.Renderer(m, size, size) as r:
        for k, st in enumerate(script_times):
            i = min(int(round(st / 0.002)), len(truth.t) - 1)
            d.qpos[:] = truth.qpos[i]
            cam = compose(hand[k], TOOL_TO_CAMERA)
            d.mocap_pos[0], d.mocap_quat[0] = cam[0], mat_to_quat(cam[1])
            mujoco.mj_forward(m, d)
            r.update_scene(d, "wrist", opt)  # the drawn tool follows the script, 1-2 mm off the shaking hand
            wrist.append(r.render())
            r.update_scene(d, "overview", opt)
            fixed.append(r.render())
    return wrist, fixed
