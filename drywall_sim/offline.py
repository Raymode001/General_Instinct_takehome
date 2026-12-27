"""Stage 6: how the new runs of the offline dataset are driven and recorded.

B: a final BC policy with small random noise on every action. C: the script with varied lifts and varied, often
wrong, wall approaches. D: BC drives until trouble, then the script takes over. All randomness comes from the run's seed.
"""
import numpy as np

from .config import Config
from .evaluate import POINTS, cause
from .geometry import compose, inverse, rotvec_to_mat
from .reward import RAW_KEYS
from .scene import target_pose
from .script import FINAL_SPEED, RULE_ATTACH_GAP, EpisodeOver, TaskScript, should_stop
from .task import DrywallTask
from .waypoints import PRE_GAP, back_off, carry_path, grab_pose

MASS, FRICTION = (0.8, 1.2), (0.8, 1.2)      # kg; factor on every contact's sliding friction
DRIVERS = ("recording", "BC", "script")
CORNER = 0.36                                # m, panel centre to corner


def varied_task(rng):
    """The policy cannot see these two numbers, and the arm's controller still assumes 1 kg."""
    mass, friction = float(rng.uniform(*MASS)), float(rng.uniform(*FRICTION))
    task = DrywallTask(Config(panel_mass=mass))
    task.sim.m.geom_friction[:, 0] *= friction
    return task, dict(mass=mass, friction=friction)


class Recorder:
    """Sits between a driver and the task and notes every step."""

    def __init__(self, task, seed):
        self.t, self._step = task, task.step
        self.log = {k: [] for k in ("obs", "actions", "reward", "raw", "driver")}
        self.reached, self.driver, self.last = dict.fromkeys(POINTS), 0, {}
        self.obs = task.reset(seed)
        task.step = self.step

    def step(self, action):
        t, held = self.t, self.t.sim.weld.active
        a = np.clip(np.asarray(action, float), -1, 1)
        out = self._step(a)
        info = out[4]
        for k, v in dict(obs=self.obs, actions=a, reward=out[1], raw=[info["reward_raw"][r] for r in RAW_KEYS], driver=self.driver).items():
            self.log[k].append(v)
        self.obs = out[0]
        c = info["sim"]["contacts"]
        held |= info["sim"]["attached_now"]
        for name, now in (("attached", info["attach_error"] is not None), ("lifted", t.lifted),
                          ("touched_wall", held and ("panel", "wall") in c), ("released", info["fixture_on"])):
            if now and self.reached[name] is None:
                self.reached[name] = t.steps
        self.last = dict(where="wall" if ("panel", "wall") in c else "rack" if ("panel", "rack") in c else "air",
                         clean=info["clean"], final_mm=info["target_dist"] * 1e3, final_deg=float(np.rad2deg(info["target_angle"])))
        self.last["peak_wall"] = max(getattr(self, "peak", 0.0), info["wall_force_peak"])
        self.peak = self.last["peak_wall"]
        return out

    def result(self):
        r = dict(ending=self.t.ending, reached=self.reached, **self.last)
        r["cause"] = cause(r)
        data = {k: np.array(v) for k, v in self.log.items()}
        data["obs"] = np.concatenate([data["obs"], self.obs[None]])
        return r, data


# ---------------------------------------------------------------- B
def noisy_bc(rec, policy, rng):
    rec.driver, sigma = 1, float(rng.uniform(0.01, 0.04))        # 0.25-1 mm and 0.06-0.24 deg per step
    policy.reset()
    while rec.t.ending is None:
        rec.t.step(policy.act(rec.obs) + rng.normal(size=6) * sigma)
    return dict(noise=sigma)


# ---------------------------------------------------------------- C
class VariedScript(TaskScript):
    def __init__(self, task, rng, good=False):
        """good=True: only wall approaches that can work, still varied (the extra runs)."""
        super().__init__(task)
        depth, most_tilt = ((0.0, 1.4), 0.5) if good else ((-2, 3), 1.5)
        u = lambda a, b: float(rng.uniform(a, b))
        side, tilt = rng.normal(size=2), rng.normal(size=2)
        side, tilt = side / np.linalg.norm(side), tilt / np.linalg.norm(tilt)
        self.p = dict(depth_mm=u(*depth), side_mm=u(0, 10), tilt_deg=u(0, most_tilt), side_direction=side.tolist(), tilt_axis=tilt.tolist(),
                      wall_speed_mm_s=float(np.exp(u(np.log(2), np.log(20)))), lift_back_mm=u(-3, 30), lift_up_mm=u(10, 60),
                      lift_side_mm=u(-20, 20), lift_speed_mm_s=u(30, 120))

    def pick_and_carry(self):
        s, p = self.s, self.p
        g = grab_pose(s.cfg, s.panel_pose())
        self.follow([("approach", back_off(g, 0.08), 0.2), ("approach", back_off(g, 0.02), 0.1),
                     ("approach", back_off(g, RULE_ATTACH_GAP), 0.02)], until=lambda: s.weld.active)
        self.hold(3)
        tool, in_panel = s.command_pose(), compose(inverse(s.panel_pose()), s.tool_pose())
        path, _ = carry_path(s.cfg, tool, in_panel)
        first = back_off(tool, p["lift_back_mm"] * 1e-3, p["lift_up_mm"] * 1e-3)
        first = (first[0] + tool[1][:, 0] * p["lift_side_mm"] * 1e-3, first[1])
        speed = p["lift_speed_mm_s"] * 1e-3
        target = target_pose(s.cfg)
        turn = np.deg2rad(p["tilt_deg"])
        # The panel's planned end pose, wrong on purpose. Its centre goes `depth` into (+) or stops short of (-) flush.
        end = (target[0] + np.r_[p["depth_mm"], np.array(p["side_direction"]) * p["side_mm"]] * 1e-3,
               rotvec_to_mat(np.r_[0, np.array(p["tilt_axis"]) * turn]) @ target[1])
        self.goal = compose(end, in_panel)
        gap = PRE_GAP + CORNER * turn
        self.follow([("lift", first, speed), (path[1][0], path[1][1], 2 * speed), *path[2:-2],
                     ("carry", (self.goal[0] - [0.05, 0, 0], self.goal[1]), 0.12), ("pre_place", (self.goal[0] - [gap, 0, 0], self.goal[1]), 0.04)])

    def place(self):
        """Straight to the planned end pose, whatever the wall says. Then wait."""
        s = self.s
        self.follow([("final", self.goal, self.p["wall_speed_mm_s"] * 1e-3)], until=lambda: s.fixture.active)
        while not s.fixture.active:
            self.hold(1)
        self.follow([("retreat", back_off(s.command_pose(), 0.08), 0.05)])


def varied_script(rec, rng, good=False):
    rec.driver = 2
    b = VariedScript(rec.t, rng, good)
    b.run()
    return b.p


# ---------------------------------------------------------------- D
class Rescue(TaskScript):
    """The good script, starting from wherever the policy left the robot."""

    def pick_and_carry(self):
        s = self.s
        if not s.weld.active:
            g = grab_pose(s.cfg, s.panel_pose())
            far = np.linalg.norm(s.command_pose()[0] - g[0])
            path = [("approach", back_off(g, 0.08), 0.15)] if far > 0.1 else []
            self.follow(path + [("approach", back_off(g, 0.02), 0.05), ("approach", back_off(g, RULE_ATTACH_GAP), 0.02)],
                        until=lambda: s.weld.active)
            self.hold(3)
        now = s.command_pose()
        path, self.goal = carry_path(s.cfg, now, compose(inverse(s.panel_pose()), s.tool_pose()))
        gap = self.goal[0][0] - now[0][0]
        if self.t.lifted and gap < 0.06:       # already in front of the wall: square up at this distance, then go on
            path = [("pre_place", (self.goal[0] - [max(gap, 0.012), 0, 0], self.goal[1]), 0.04), (path[-1][0], path[-1][1], 0.02)]
        self.follow(path)
        self.hold(5)


def rescue(rec, policy, rng, wall_only=False):
    """BC drives until trouble plus a random delay. Returns what the trouble was, or None if the run ended first.

    wall_only: take over at the wall only, and give up on runs that are stuck earlier (the extra runs).
    """
    t, still, waiting = rec.t, 0, 0
    wall_at, delay = float(rng.uniform(0.005, 0.050)), int(rng.integers(0, 21))
    rec.driver, trouble, countdown = 1, None, None
    policy.reset()
    while t.ending is None:
        a = policy.act(rec.obs)
        t.step(a)
        s = t.sim
        held, seen = s.weld.active, rec.reached["attached"] is not None
        still = still + 1 if not seen and np.linalg.norm(a[:3]) * 25 < 0.3 else 0
        waiting = waiting + 1 if held and not t.lifted else 0
        gap = s.cfg.wall_x - s.cfg.panel_size[2] / 2 - s.panel_pose()[0][0]
        if held and t.lifted and gap < wall_at:
            trouble, countdown = "near the wall", 0
        elif wall_only:
            if still >= 10 or waiting >= 30 or not seen and t.steps >= 100:
                break
        elif trouble is None and (still >= 10 or not seen and t.steps >= 100):    # training runs attach within about 6 s
            trouble, countdown = "stuck before attaching", delay
        elif trouble is None and waiting >= 10:
            trouble, countdown = "stuck on the rack", delay
        if trouble and t.ending is None:
            if countdown == 0:
                break
            countdown -= 1
    info = dict(trouble=None, takeover_step=None)
    if t.ending is None and trouble:
        info = dict(trouble=trouble, takeover_step=t.steps, takeover_gap_mm=gap * 1e3)
        rec.driver = 2
        Rescue(t).run()
    return info
