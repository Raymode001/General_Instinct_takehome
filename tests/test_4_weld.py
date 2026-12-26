"""Test 4: the weld breaks above its limit and holds below it. Plus the attach and fixture rules."""
import numpy as np
import pytest

from drywall_sim.config import Config
from drywall_sim.env import DrywallEnv
from drywall_sim.geometry import compose, facing, mat_to_quat, rotvec_to_mat

HOLD = np.array([0, 0, 0, 0, 0, 0, 1.0])
RELEASE = np.zeros(7)


def put_panel(env, pose):
    env.d.qpos[env.pj:env.pj + 3], env.d.qpos[env.pj + 3:env.pj + 7] = pose[0], mat_to_quat(pose[1])
    env.d.qvel[:] = 0
    import mujoco
    mujoco.mj_forward(env.m, env.d)


def panel_on_tool(env, gap=0.0015, tilt=0.0):
    """Place the panel in front of the tool, `gap` away and tilted."""
    t = env.cfg.panel_size[2] / 2
    R = rotvec_to_mat([tilt, 0, 0])
    put_panel(env, compose(env.tool_pose(), (np.array([0, 0, gap]) + R @ [0, 0, t], R)))


def held(cfg=None):
    env = DrywallEnv(cfg)
    env.reset(0)
    panel_on_tool(env)
    _, info = env.step(HOLD)
    assert info["attached_now"]
    for _ in range(10):
        env.step(HOLD)
    return env


def ramp(env, axis, torque, rate, limit):
    """Pull ever harder on the panel; return the last loads before the weld lets go."""
    i0, load, peak = 3 if torque else 0, 0.0, 0.0
    while load < limit:
        load += rate * env.cfg.control_dt
        env.d.xfrc_applied[env.panel_body, i0:i0 + 3] = load * np.asarray(axis, float)
        _, info = env.step(HOLD)
        peak = max(peak, info["weld_torque" if torque else "weld_force"])
        if info["weld_broke"]:
            return dict(broke=True, applied=load, weld_peak=peak)
    return dict(broke=False, applied=load, weld_peak=peak)


@pytest.mark.parametrize("name,axis", [("down", (0, 0, -1)), ("away", (0.707, -0.707, 0)), ("sideways", (0.707, 0.707, 0))])
def test_force_limit(name, axis, record):
    low, high = held(), held()
    below = ramp(low, axis, False, 20, 40)      # well under 60 N, weight included
    above = ramp(high, axis, False, 20, 120)
    record(f"test4_force_{name}", dict(limit=high.cfg.weld_max_force, below=below, above=above))
    assert not below["broke"] and low.weld.active
    assert above["broke"] and not high.weld.active
    assert above["weld_peak"] > high.cfg.weld_max_force


def test_sharp_pull(record):
    """A sudden 100 N pull breaks the weld; a sudden 30 N pull does not."""
    out = {}
    for force in (30, 100):
        env = held()
        env.d.xfrc_applied[env.panel_body, 2] = -force
        infos = [env.step(HOLD)[1] for _ in range(5)]
        out[force] = dict(broke=any(i["weld_broke"] for i in infos), weld_peak=max(i["weld_force"] for i in infos))
    record("test4_sharp", out)
    assert not out[30]["broke"] and out[100]["broke"]


def test_torque_limit(record):
    below, above = ramp(held(), (0, 0, 1), True, 2, 3), ramp(held(), (0, 0, 1), True, 2, 12)
    record("test4_torque", dict(limit=Config().weld_max_torque, below=below, above=above))
    assert not below["broke"] and above["broke"]


def test_limit_is_configurable():
    r = ramp(held(Config(weld_max_force=25)), (0, 0, -1), False, 20, 60)
    assert r["broke"] and r["applied"] < 25


def test_weld_reads_true_load(record):
    """At rest the weld must read the panel's weight, computed independently."""
    env = held()
    f, _ = env.weld.wrench()
    record("weld_weight", dict(measured_n=float(f[2]), expected_n=9.81 * env.cfg.panel_mass))
    assert np.allclose(f, [0, 0, 9.81], atol=0.1)


def test_attach_rules():
    for gap, tilt, ok in [(0.009, 0, True), (0.012, 0, False), (0.0085, np.deg2rad(9), True), (0.0085, np.deg2rad(11), False)]:
        env = DrywallEnv()
        env.reset(0)
        panel_on_tool(env, gap, tilt)
        assert env.step(HOLD)[1]["attached_now"] == ok, (gap, tilt)


def test_attach_does_not_jump(record):
    """Even attached 8 mm away and 8 deg crooked, the panel keeps its offset."""
    env = DrywallEnv()
    env.reset(0)
    panel_on_tool(env, 0.008, np.deg2rad(8))
    d0, a0 = env.grab_error()
    env.step(HOLD)
    shifts = []
    for _ in range(10):
        env.step(HOLD)
        d, a = env.grab_error()
        shifts.append((abs(d - d0) * 1e3, np.rad2deg(abs(a - a0))))
    worst = np.max(shifts, axis=0)
    record("attach_jump", dict(mm=worst[0], deg=worst[1]))
    assert worst[0] < 0.5 and worst[1] < 0.5


def test_broken_weld_needs_new_request():
    env = held()
    env.weld.release()  # stands in for a break
    panel_on_tool(env)
    assert not env.step(HOLD)[1]["attached_now"]
    panel_on_tool(env)
    env.step(RELEASE)
    panel_on_tool(env)
    assert env.step(HOLD)[1]["attached_now"]


def test_fixture_rules():
    env = DrywallEnv()
    env.reset(0)
    p, R = env.target
    push = np.array([2e-5, 0, 0])  # just touching
    deg = np.deg2rad
    lean = lambda a: (p + push - [np.sin(deg(a)) * 0.2, 0, 0], R @ rotvec_to_mat([deg(a), 0, 0]))
    for name, pose, ok in [
        ("flush", (p + push, R), True),
        ("2 mm short, not touching", (p - [0.002, 0, 0], R), False),
        ("25 mm low", (p + push - [0, 0, 0.025], R), False),
        ("6 deg rolled", (p + push, R @ rotvec_to_mat([0, 0, deg(6)])), False),
        ("top edge touching, bottom 7 mm off", lean(1.0), False),
        ("one edge touching, other 2.1 mm off", lean(0.3), True),
    ]:
        put_panel(env, pose)
        got, why = env.fixture_ready()
        assert got == ok, (name, why)


def test_release_in_mid_air_drops_panel():
    env = held()
    z = env.panel_pose()[0][2]
    for _ in range(3):
        _, info = env.step(RELEASE)
        assert not info["fixture_on_now"]
    assert not env.fixture.active and env.panel_pose()[0][2] < z - 0.05


def test_blocked_tool_force_stops_growing(record):
    """Push the bare tool at the wall for 6 s: force must level off, below the weld limit."""
    from drywall_sim.geometry import inverse, mat_to_rotvec
    from drywall_sim.waypoints import interpolate
    out = {}
    for name, cap in (("cap", None), ("no_cap", 1.0)):
        env = DrywallEnv()
        env.reset(0)
        goal = (np.array([0.612, 0, 0.55]), facing(0))
        for pose in interpolate(env.command_pose(), goal, 0.012, np.deg2rad(4)) + [goal] * 5:
            rel = compose(inverse(env.command_pose()), pose)
            env.step(np.r_[rel[0], mat_to_rotvec(rel[1]), 0])
        if cap:
            env.cfg.max_lead_pos = env.cfg.max_lead_rot = cap
        out[name] = [env.step([0, 0, 0.003, 0, 0, 0, 0])[1]["contacts"].get(("cup", "wall"), 0.0) for _ in range(60)]
    record("lead_cap", {k: dict(impact=max(v), at_3s=v[30], at_6s=v[-1]) for k, v in out.items()})
    f = out["cap"]
    assert f[-1] > 1 and abs(f[-1] - f[30]) < 3 and f[-1] < Config().weld_max_force
