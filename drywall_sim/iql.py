"""Stage 7: offline RL with IQL (implicit Q-learning, Kostrikov et al. 2021), and the matching continued cloning.

Two parts. First V and Q learn from the dataset how many points each situation and move are worth. They never use
the policy, so they can be trained on their own. Then the policy is trained by the cloning loss times a weight that is
large for moves that did better than V expected. Continued cloning is the same loop with all weights equal to 1.
"""
import numpy as np
import torch
from torch import nn

from .bc import HIDDEN, Version, network
from .config import RewardWeights
from .task import ACTION_SIZE, OBS_SIZE

# All fixed before the first training run.
DISCOUNT = RewardWeights.discount     # 0.995
REWARD_SCALE = 1 / 40                 # returns in the dataset spread by about 40 points (standard deviation)
WEIGHT_CAP = 20.0
TARGET_RATE = 0.005                   # how fast the slow copy of Q follows
RATE, BATCH = 3e-4, 256               # the same for policies and critics
CRITIC_STEPS, POLICY_STEPS, CHECKPOINTS = 100_000, 40_000, 4
EXPECTILES, BETAS = (0.7, 0.9), (3.0, 10.0)
POSSIBLE = (-45.0, 110.0)             # points: failure -25, lost progress -10, time -4, some force; success 100, progress 10


def prepare(data, scale):
    """Dataset -> tensors in the BC checkpoint's own scaling."""
    f = lambda x, n: torch.tensor((x - scale[f"{n}_mean"].numpy()) / scale[f"{n}_std"].numpy(), dtype=torch.float32)
    return dict(obs=f(data["obs"], "obs"), act=f(data["action"], "act"), nxt=f(data["next_obs"], "obs"),
                rew=torch.tensor(data["reward"] * REWARD_SCALE), go_on=torch.tensor(~data["terminal"], dtype=torch.float32))


def value_net(n_in):
    return nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))


class Critic:
    def __init__(self):
        self.v = value_net(OBS_SIZE)
        self.q, self.slow = ([value_net(OBS_SIZE + ACTION_SIZE) for _ in range(2)] for _ in range(2))
        for a, b in zip(self.q, self.slow):
            b.load_state_dict(a.state_dict())

    def lower_q(self, obs, act, nets=None):
        x = torch.cat([obs, act], 1)
        a, b = (n(x).squeeze(1) for n in (nets or self.slow))
        return torch.minimum(a, b)

    def state(self):
        return dict(v=self.v.state_dict(), q=[n.state_dict() for n in self.q], slow=[n.state_dict() for n in self.slow])

    def load(self, s):
        self.v.load_state_dict(s["v"])
        for nets, states in ((self.q, s["q"]), (self.slow, s["slow"])):
            for n, x in zip(nets, states):
                n.load_state_dict(x)
        return self


def expectile_loss(diff, tau):
    """Squared error that counts more where Q is above V. tau 0.5 would be the plain average."""
    return (torch.where(diff > 0, tau, 1 - tau) * diff ** 2).mean()


def q_target(rew, go_on, v_next):
    """Only real endings cut the future off. A time-out has go_on = 1, so its future value still counts."""
    return rew + DISCOUNT * go_on * v_next


def train_critic(t, tau, seed, steps=CRITIC_STEPS, log_every=10_000):
    """Learns V and Q from random numbers. Returns (critic, log)."""
    gen = torch.Generator().manual_seed(1000 + seed)
    torch.manual_seed(1000 + seed)
    c, n, log = Critic(), len(t["rew"]), []
    opt_v = torch.optim.Adam(c.v.parameters(), RATE, foreach=True)      # foreach: same numbers, a little faster
    opt_q = torch.optim.Adam([p for q in c.q for p in q.parameters()], RATE, foreach=True)
    fast, slow = ([p for q in nets for p in q.parameters()] for nets in (c.q, c.slow))
    for k in range(1, steps + 1):
        i = torch.randint(n, (BATCH,), generator=gen)
        obs, act = t["obs"][i], t["act"][i]
        with torch.no_grad():
            low = c.lower_q(obs, act)
        lv = expectile_loss(low - c.v(obs).squeeze(1), tau)
        opt_v.zero_grad()
        lv.backward()
        opt_v.step()
        with torch.no_grad():
            goal = q_target(t["rew"][i], t["go_on"][i], c.v(t["nxt"][i]).squeeze(1))
        x = torch.cat([obs, act], 1)
        lq = sum(((q(x).squeeze(1) - goal) ** 2).mean() for q in c.q)
        opt_q.zero_grad()
        lq.backward()
        opt_q.step()
        with torch.no_grad():
            torch._foreach_lerp_(slow, fast, TARGET_RATE)
        if k % log_every == 0:
            log.append((k, lv.item(), lq.item(), c.v(obs).mean().item() / REWARD_SCALE))
            print(f"critic {tau} seed {seed}: {k} steps", flush=True)
    return c, log


@torch.no_grad()
def judge(c, t, chunk=65536):
    """V and Q (in points) for every step."""
    v, q = [], []
    for a in range(0, len(t["rew"]), chunk):
        o, x = t["obs"][a:a + chunk], t["act"][a:a + chunk]
        v.append(c.v(o).squeeze(1))
        q.append(c.lower_q(o, x))
    return torch.cat(v).numpy() / REWARD_SCALE, torch.cat(q).numpy() / REWARD_SCALE


def weights(v, q, beta):
    """exp(beta x advantage), capped. v and q in points."""
    return np.minimum(np.exp(np.minimum(beta * (q - v) * REWARD_SCALE, 50.0)), WEIGHT_CAP).astype(np.float32)


def policy_loss(out, act, w):
    """The cloning loss of each move (mean squared error over the 6 scaled actions) times its weight."""
    return (((out - act) ** 2).mean(1) * w).mean()


def continue_policy(bc_file, t, w, seed, steps=POLICY_STEPS):
    """Trains on from a BC checkpoint. The same for all three trained policies; only data and weights differ."""
    v = Version(bc_file["chunk"], bc_file["previous"])
    net = network(v)
    net.load_state_dict(bc_file["state"])
    opt = torch.optim.Adam(net.parameters(), RATE)
    gen, w, out = torch.Generator().manual_seed(seed), torch.as_tensor(w), []
    for k in range(1, steps + 1):
        i = torch.randint(len(w), (BATCH,), generator=gen)
        loss = policy_loss(net(t["obs"][i, :v.inputs]), t["act"][i], w[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % (steps // CHECKPOINTS) == 0:
            out.append(dict(chunk=v.chunk, previous=v.previous, train_seed=seed, scale=bc_file["scale"], steps=k,
                            state={n: x.clone() for n, x in net.state_dict().items()}))
    return out
