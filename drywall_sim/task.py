"""The learning task: what the policy sees, what it controls, how episodes end, and the reward."""
import numpy as np

from .config import Config, RewardWeights, TaskConfig
from .env import DrywallEnv
from .geometry import angle, compose, inverse, mat_to_rotvec
from .reward import PROGRESS, score

FAILURES = ("wall_force", "weld_broken", "robot_hit", "dropped")  # also the priority if several coincide
OBS_LAYOUT = dict(tool_in_target=9, panel_in_tool=9, attached=1, command_gap=6, previous_action=6)
OBS_SIZE = sum(OBS_LAYOUT.values())
ACTION_SIZE = 6


def pose9(pose):
    """Position plus the first two columns of the rotation (no jumps, unlike angles)."""
    return np.r_[pose[0], pose[1][:, 0], pose[1][:, 1]]


class DrywallTask:
    """action: 6 numbers in [-1, 1]; +/-1 means 25 mm or 6 deg along/about one tool axis.

    step() returns (obs, reward, terminated, truncated, info). `terminated` = success or failure,
    `truncated` = time limit. info["ending"] is None, "success", "timeout" or one of FAILURES.
    """

    def __init__(self, cfg: Config = None, task: TaskConfig = None, weights: RewardWeights = None):
        self.sim = DrywallEnv(cfg)
        self.task, self.weights = task or TaskConfig(), weights or RewardWeights()
        self.sim.after_physics = self._every_2ms
        self.scale = np.r_[[self.sim.cfg.max_dpos] * 3, [self.sim.cfg.max_drot] * 3]

    # ---------------------------------------------------------------- reset / step
    def reset(self, seed=None, start=None):
        self.sim.reset(seed, start)
        self.steps, self.ending = 0, None
        self.prev_action = np.zeros(ACTION_SIZE)
        self.start_panel = self.sim.panel_pose()
        self.ready_ticks = self.still_ticks = 0
        self.still_ref = None
        self.lifted = self.rack_touch = self.off_target_touch = self.arm_touched_panel = False
        self.attach_error = None
        self.progress = self._progress()
        return self.obs()

    def step(self, action):
        if self.ending:
            raise RuntimeError(f"episode already ended ({self.ending}); call reset()")
        a = np.asarray(action, float)
        if a.shape != (ACTION_SIZE,) or not np.isfinite(a).all():
            raise ValueError("action must be 6 finite numbers")
        a = np.clip(a, -1, 1)
        grip = self._grip_rule()
        grab = self.sim.grab_error()
        _, sim = self.sim.step(np.r_[a * self.scale, float(grip)])
        if sim["attached_now"]:
            self.attach_error = grab
        if sim["fixture_on_now"]:
            sim["release_error"] = self.sim.target_error()
        self.steps += 1
        if self.ending is None and self.steps >= self.task.max_steps:
            self.ending = "timeout"

        before, self.progress = self.progress, self._progress()
        peak = sim["contacts"].get(("panel", "wall"), 0.0)
        raw = {f"{k}_before": before[k] for k in PROGRESS} | {f"{k}_after": self.progress[k] for k in PROGRESS}
        raw |= dict(success=float(self.ending == "success"), failure=float(self.ending in FAILURES), step=1.0,
                    force=max(0.0, peak - self.task.soft_wall_force), jerk=float(np.sum((a - self.prev_action) ** 2)))
        reward, parts = score(raw, self.weights)
        self.prev_action = a
        return self.obs(), float(reward), self.ending == "success" or self.ending in FAILURES, \
            self.ending == "timeout", self._info(sim, raw, parts, peak)

    # ---------------------------------------------------------------- fixed rules
    def _grip_rule(self):
        """Attach when close and square; release only after the conditions held for 0.3 s."""
        s, t = self.sim, self.task
        if s.weld.active:
            return self.ready_ticks * s.cfg.sim_dt < t.release_hold - 1e-9
        if s.fixture.active:
            return False
        dist, ang = s.grab_error()
        return dist <= t.rule_attach_dist and ang <= t.rule_attach_angle

    def _every_2ms(self, sim_info):
        """Watch for endings after every physics step. Returns True to stop at once."""
        s, t, now = self.sim, self.task, self.sim.contacts_now
        self._record_touches(now)
        if now.get(("panel", "wall"), 0.0) > t.wall_force_limit:
            self.ending = "wall_force"
        elif sim_info["weld_broke"]:
            self.ending = "weld_broken"
        elif any(("robot" in p or "cup" in p) and "panel" not in p for p in now):
            self.ending = "robot_hit"  # rack, wall, floor or itself
        elif not s.weld.active and not s.fixture.active and self._panel_fell(now):
            self.ending = "dropped"
        if self.ending:
            return True

        if s.weld.active:
            self.ready_ticks = self.ready_ticks + 1 if ("panel", "wall") in now and s.fixture_ready()[0] else 0
        elif s.fixture.active:
            pose = s.panel_pose()
            if self.still_ref is None or np.linalg.norm(pose[0] - self.still_ref[0]) > t.still_dist \
                    or angle(pose[1], self.still_ref[1]) > t.still_angle:
                self.still_ref, self.still_ticks = pose, 0
            self.still_ticks += 1
            if self.still_ticks * s.cfg.sim_dt >= t.still_time - 1e-9:
                self.ending = "success"
        return self.ending is not None

    def _panel_fell(self, now):
        p, R = self.sim.panel_pose()
        return ("floor", "panel") in now or self.start_panel[0][2] - p[2] > self.task.drop_height \
            or angle(self.start_panel[1], R) > self.task.drop_tilt

    def _record_touches(self, now):
        """Not failures, but they make a success 'unclean'."""
        on_rack = ("panel", "rack") in now
        if self.lifted and on_rack:
            self.rack_touch = True
        elif not self.lifted and self.sim.weld.active and not on_rack:
            self.lifted = self.sim.panel_pose()[0][2] - self.start_panel[0][2] > 0.01
        if ("panel", "wall") in now:
            dist, ang = self.sim.target_error()
            c = self.sim.cfg
            self.off_target_touch |= dist > c.fixture_dist or ang > c.fixture_angle
        self.arm_touched_panel |= ("panel", "robot") in now

    # ---------------------------------------------------------------- measurements
    def _progress(self):
        """Four scores from 0 to 1. The carry scores stay 0 until the panel is held."""
        s, t = self.sim, self.task
        far = lambda e: e[0] + t.turn_as_metres * e[1]
        near = lambda d, span: float(np.clip(1 - d / span, 0, 1))
        if not (s.weld.active or s.fixture.active):
            return dict(reach=near(far(s.grab_error()), t.reach_range), attached=0.0, carry=0.0, fine=0.0)
        d = far(s.target_error())
        return dict(reach=1.0, attached=1.0, carry=near(d, t.carry_range), fine=near(d, t.fine_range))

    def obs(self):
        """31 numbers, order as in OBS_LAYOUT. No simulator-only quantity such as wall force."""
        s = self.sim
        tool = s.tool_pose()
        gap = compose(inverse(tool), s.ik.fk(s.q_ref))  # what the motors are told, seen from the real tool
        return np.r_[pose9(compose(inverse(s.target), tool)), pose9(compose(inverse(tool), s.panel_pose())),
                     float(s.weld.active), gap[0], mat_to_rotvec(gap[1]), self.prev_action].astype(np.float32)

    def _info(self, sim, raw, parts, peak):
        dist, ang = self.sim.target_error()
        return dict(ending=self.ending, clean=not (self.rack_touch or self.off_target_touch),
                    rack_touch=self.rack_touch, off_target_touch=self.off_target_touch,
                    arm_touched_panel=self.arm_touched_panel, reward_raw=raw, reward_parts=parts,
                    wall_force_peak=peak, target_dist=dist, target_angle=ang, back_gap=self.sim.back_gap(),
                    attach_error=self.attach_error, fixture_on=self.sim.fixture.active, sim=sim)
