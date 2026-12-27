"""Stage 7: the four policies are compared fairly, IQL is what it claims to be, and nothing leaks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drywall_sim import iql, seeds
from drywall_sim.offline_data import load_offline, load_runs

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "policies/iql").glob("*_c?.pt"))


def load(p):
    return torch.load(p, weights_only=True)


def test_policy_loss_is_the_cloning_loss_times_the_weight():
    torch.manual_seed(0)
    a, b, w = torch.randn(50, 6), torch.randn(50, 6), torch.rand(50) * 5
    assert torch.isclose(iql.policy_loss(a, b, torch.ones(50)), torch.nn.functional.mse_loss(a, b))
    each = torch.stack([torch.nn.functional.mse_loss(a[i], b[i]) for i in range(50)])
    assert torch.isclose(iql.policy_loss(a, b, w), (each * w).mean())


def test_only_real_endings_cut_off_the_future():
    d = load_offline("train")
    t = iql.prepare(d, load(ROOT / "policies/bc2/corrections_a1_noprev_s0.pt")["scale"])
    assert d["timeout"].sum() > 20 and d["terminal"].sum() > 1000
    assert (t["go_on"][torch.tensor(d["timeout"])] == 1).all() and (t["go_on"][torch.tensor(d["terminal"])] == 0).all()
    assert iql.q_target(1.0, 0.0, 9.0) == 1.0 and iql.q_target(1.0, 1.0, 10.0) == pytest.approx(10.95)


def test_expectile_and_weights():
    x = torch.linspace(-1, 1, 2001)
    v = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([v], 0.5)
    for _ in range(500):
        opt.zero_grad(); iql.expectile_loss(x - v, 0.9).backward(); opt.step()
    assert v.item() == pytest.approx(0.5, abs=0.01)       # the 0.9 expectile of an even spread over -1..1
    w = iql.weights(np.array([0., 0, 0]), np.array([0., 4, 400]), 10.0)
    assert np.allclose(w, [1, np.e, iql.WEIGHT_CAP])


def test_lower_of_two_q():
    c = iql.Critic()
    o, a = torch.randn(9, 31), torch.randn(9, 6)
    q = [n(torch.cat([o, a], 1)).squeeze(1) for n in c.slow]
    assert torch.equal(c.lower_q(o, a), torch.minimum(*q)) and not torch.allclose(*q)


@pytest.mark.skipif(not FILES, reason="no trained policies")
def test_same_start_steps_and_scaling_for_all():
    for p in FILES:
        f = load(p)
        bc = load(ROOT / f"policies/bc2/corrections_a1_noprev_s{f['train_seed'] - 1}.pt")
        assert (f["chunk"], f["previous"]) == (bc["chunk"], bc["previous"])
        assert f["steps"] == iql.POLICY_STEPS // iql.CHECKPOINTS * int(p.stem[-1])
        assert all(torch.equal(torch.as_tensor(f["scale"][k]), torch.as_tensor(bc["scale"][k])) for k in bc["scale"])


def test_training_starts_at_the_bc_checkpoint():
    bc = load(ROOT / "policies/bc2/corrections_a1_noprev_s0.pt")
    t = dict(obs=torch.randn(64, 31), act=torch.randn(64, 6))
    out = iql.continue_policy(bc, t, np.zeros(64, np.float32), 1, steps=4)      # weight 0: nothing to learn
    assert all(torch.equal(out[-1]["state"][k], bc["state"][k]) for k in bc["state"])


def test_validation_2_is_new():
    new = set(seeds.GROUPS["validation_2"])
    assert len(new) == 100
    for name, group in seeds.GROUPS.items():
        assert name == "validation_2" or not new & set(group), name
    assert not new & {r["seed"] for r in load_runs()}


def test_policies_were_only_driven_on_validation_2():
    files = [p for p in (ROOT / "outputs/iql").glob("*_s?*.json")]
    for p in files:
        assert [r["seed"] for r in json.loads(p.read_text())] == list(seeds.GROUPS["validation_2"]), p.name


def test_training_code_reads_only_the_locked_train_part():
    text = (ROOT / "scripts/train_offline.py").read_text()
    assert 'load_offline("train")' in text and "rollout" not in text and "GROUPS" not in text
    for f in ("scripts/train_offline.py", "scripts/evaluate_iql.py", "scripts/iql_checks.py", "drywall_sim/iql.py"):
        assert "final" not in (ROOT / f).read_text().lower(), f


def test_frozen_policies_are_unchanged():
    lock = ROOT / "policies/stage7/LOCK.json"
    if not lock.exists():
        pytest.skip("not frozen yet")
    for name, digest in json.loads(lock.read_text())["sha256"].items():
        assert hashlib.sha256((lock.parent / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("tau", (0.7, 0.9))
def test_critic_finds_the_known_answer_on_a_tiny_problem(tau):
    """A line of 10 places, always one step right, 40 points at the end: place k is worth 40 x 0.995^(9-k)."""
    torch.set_num_threads(1)
    at = torch.eye(31)[:10]
    k = torch.arange(10).repeat(100)
    t = dict(obs=at[k], nxt=at[(k + 1) % 10], act=torch.zeros(1000, 6), rew=(k == 9).float() * 40 * iql.REWARD_SCALE, go_on=(k != 9).float())
    c, _ = iql.train_critic(t, tau, 1, steps=4000)
    v, _ = iql.judge(c, t)
    assert np.allclose(v[:10], 40 * iql.DISCOUNT ** (9 - np.arange(10)), atol=1.0)
