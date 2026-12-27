"""Replays that get disturbed on purpose, so the data shows how to come back to the path.

Each copy replays one of the 66 training recordings. The robot is pushed or stopped at a few moments and
then aims at its plan again. Pushed and stopped steps are marked `use=False`: they are not to be learned.
Moments and sizes come from the converter's plan and random numbers, never from the true panel or wall.
"""
import numpy as np

from .geometry import angle, compose, inverse, mat_to_rotvec
from .reward import RAW_KEYS

CASES = {1: "small pushes", 2: "large pushes in open air", 3: "pushes near the panel", 4: "forced stops", 5: "pushes while carrying"}
NEAR_PANEL, NEAR_WALL = (0.005, 0.040), 0.050
# Fastest way back to the path per 0.1 s (metres, radians): normal, and close to panel or wall.
BACK, BACK_GENTLE = (0.008, np.deg2rad(2)), (0.003, np.deg2rad(1))
HALF_WIDTH, WALL_MARGIN = 0.36, 0.004      # panel centre to corner; gap to keep when tilting near the wall


class Plan:
    """The converter's planned poses, and how far each is from its own grab and wall poses."""

    def __init__(self, conv):
        self.poses, g = conv.poses, np.flatnonzero(conv.grip > 0)
        self.grab, self.wall = g[0] + 1, g[-1] + 1
        p = np.array([x[0] for x in self.poses])
        self.step = np.array([[np.linalg.norm(b[0] - a[0]), angle(a[1], b[1])] for a, b in zip(self.poses[:-1], self.poses[1:])] + [[0, 0]])
        self.to_grab = np.linalg.norm(p - p[self.grab], axis=1)
        self.to_wall = (p[self.wall] - p) @ self.poses[self.wall][1][:, 2]
        k = np.arange(len(p))
        self.before = k < self.grab
        self.carry = (k > self.grab) & (k < self.wall)

    def moments(self, rng, mask, n, apart=4):
        """n random plan steps inside the mask, at least `apart` steps from each other where possible."""
        left, out = np.flatnonzero(mask), []
        while len(out) < n and len(left):
            out.append(int(rng.choice(left)))
            left = left[np.abs(left - out[-1]) >= apart]
        return out


def _direction(rng, axes=(1, 1, 1)):
    v = rng.normal(size=3) * axes
    return v / np.linalg.norm(v)


def _push(rng, mm, deg, axes=(1, 1, 1), steps=(1, 3)):
    """(number of steps, total shift, total turn), in the tool's own axes. z points out of the tool."""
    return int(rng.integers(steps[0], steps[1] + 1)), _direction(rng, axes) * rng.uniform(*mm) * 1e-3, _direction(rng) * np.deg2rad(rng.uniform(*deg))


def schedule(case, plan, rng):
    """{plan step: ("push", steps, shift, turn) or ("stop", steps)}"""
    air = (plan.before & (plan.to_grab > NEAR_PANEL[1])) | (plan.carry & (plan.to_grab > 0.08) & (plan.to_wall > NEAR_WALL))
    near = plan.before & (plan.to_grab > NEAR_PANEL[0]) & (plan.to_grab < NEAR_PANEL[1])
    lifted, last = plan.carry & (plan.to_grab > 0.08) & (plan.to_wall > NEAR_WALL), plan.carry & (plan.to_grab > 0.2) & \
        (plan.to_wall < NEAR_WALL) & (plan.to_wall > 0.010)
    ev = {}
    if case == 1:
        for k in plan.moments(rng, air, 4, 12):
            ev[k] = ("push", *_push(rng, (3, 15), (0, 2)))
    elif case == 2:
        free = (plan.before & (plan.to_grab > 0.10)) | (plan.carry & (plan.to_grab > 0.20) & (plan.to_wall > 0.12))
        for k in plan.moments(rng, free, 3, 15):
            ev[k] = ("push", *_push(rng, (20, 50), (0, 5), steps=(3, 5)))
    elif case == 3:
        kinds = rng.permutation(3)
        for kind, k in zip(kinds, plan.moments(rng, near, 3, 2)):
            size = lambda a, b: rng.uniform(a, b) * 1e-3
            shift, turn = np.zeros(3), np.zeros(3)
            if kind == 0:
                shift[2] = -size(3, 15)                                     # short: further from the panel
            elif kind == 1:
                shift = _direction(rng, (1, 1, 0)) * size(3, 10)            # sideways
            else:
                turn = _direction(rng, (1, 1, 0)) * np.deg2rad(rng.uniform(1, 3))
                shift[2] = -0.03 * np.linalg.norm(turn)                     # so the cup's rim does not get closer
            ev[k] = ("push", int(rng.integers(1, 3)), shift, turn)
    elif case == 4:
        moving = plan.step[:, 0] > 0.001            # never where the person was pausing: that would teach waiting
        some = plan.moments(rng, near & moving, 1) + plan.moments(rng, (air | near | last) & moving, 3, 8)
        for k in some:
            ev[k] = ("stop", int(rng.integers(3, 11)))
    elif case == 5:
        for k in plan.moments(rng, lifted, 2, 12):
            ev[k] = ("push", *_push(rng, (3, 15), (0.5, 2)))
        for k in plan.moments(rng, last, 2, 3):
            room = plan.to_wall[k] - WALL_MARGIN
            turn = _direction(rng) * min(np.deg2rad(rng.uniform(0.5, 2)), 0.6 * room / HALF_WIDTH)
            shift = _direction(rng) * rng.uniform(2, 8) * 1e-3
            shift[2] = min(shift[2], 0.3 * room)
            ev[k] = ("push", int(rng.integers(1, 3)), shift, turn)
    return ev


def _aim(command, plan, j, scale):
    """Action towards planned pose j+1, no faster than the plan itself or the way-back speed. Also: does it get there?"""
    k = min(j + 1, len(plan.poses) - 1)
    p, R = compose(inverse(command), plan.poses[k])
    w = mat_to_rotvec(R)
    gentle = plan.to_grab[k] < NEAR_PANEL[1] or abs(plan.to_wall[k]) < NEAR_WALL
    top = np.maximum(plan.step[min(j, len(plan.step) - 1)], BACK_GENTLE if gentle else BACK) + 1e-6
    f = [min(1.0, t / max(np.linalg.norm(v), 1e-12)) for v, t in zip((p, w), top)]
    a = np.r_[p * f[0], w * f[1]] / scale
    for part in (a[:3], a[3:]):
        part /= max(1.0, np.linalg.norm(part))
    return a, min(f) > 0.95


def disturbed_replay(task, seed, conv, case, attempt):
    """One copy. The caller keeps it only if it succeeded cleanly and no push touched panel, wall or rack wrongly."""
    plan, rng = Plan(conv), np.random.default_rng([seed, case, attempt, 5])
    events = schedule(case, plan, rng)
    planned = {k: v[0] for k, v in events.items()}
    obs, log = task.reset(seed), {k: [] for k in ("obs", "actions", "use", "reward", "raw")}
    j, active, asked, bad, done, off = 0, None, np.zeros(6), "", [], 0.0
    while task.ending is None:
        aim, arrives = _aim(task.sim.command_pose(), plan, j, task.scale)
        if active is None and j in events:
            kind, n, *what = events.pop(j)
            active = [kind, n, np.r_[what[0], what[1]] / n / task.scale if what else np.zeros(6)]
            done.append((kind, j, float(plan.to_grab[j] * 1e3), float(plan.to_wall[j] * 1e3), n))
        seen = obs.copy()
        seen[25:31] = asked       # what the controller itself last asked for, never the push
        a = aim if active is None else active[2]
        nxt, reward, _, _, info = task.step(a)
        for k, v in dict(obs=seen, actions=np.clip(a, -1, 1), use=active is None, reward=reward, raw=info["reward_raw"]).items():
            log[k].append(v)
        if active is None:
            asked = a
            j += arrives
        else:
            c = info["sim"]["contacts"]
            if ("cup", "panel") in c and not task.sim.weld.active or ("panel", "wall") in c or (case == 5 and ("panel", "rack") in c):
                bad = "a push or stop touched something"
            asked = aim if active[0] == "push" else np.zeros(6)
            active[1] -= 1
            if active[1] == 0:
                active = None
        obs = nxt
    ok = task.ending == "success" and info["clean"] and not bad and not events
    why = "kept" if ok else bad or ("not every disturbance happened" if task.ending == "success" and events else
                                    "success, but not clean" if task.ending == "success" else task.ending)
    obs = obs.copy()
    obs[25:31] = asked
    return dict(ok=ok, why=why, events=done, planned=len(planned), steps=len(log["use"]),
                data=dict(obs=np.array(log["obs"] + [obs]), actions=np.array(log["actions"]), use=np.array(log["use"]),
                          reward=np.array(log["reward"]), **{f"raw_{r}": np.array([x[r] for x in log["raw"]]) for r in RAW_KEYS}))
