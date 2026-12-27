"""Stage 4: conversion accuracy without human effects, rejection rules, and no drift in replay."""
import dataclasses

import numpy as np
import pytest

from drywall_sim.config import Config
from drywall_sim.env import DrywallEnv
from drywall_sim.geometry import angle, compose, rotvec_to_mat, mat_to_quat, quat_to_mat
from drywall_sim.seeds import GROUPS
from drywall_sim.umi_convert import SETTLE, SIGNAL_DELAY, Rejected, _limit_steps, chain, convert, relative_actions, smooth
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet, next_action


@pytest.mark.parametrize("half", (0, 1))
def test_clean_recording_is_recovered(half, record):
    """Done-when 1: within 1 mm and 0.5 deg of the original tool path, at every 10 Hz step, all steps included."""
    robot, rows = RobotSheet(DrywallEnv()), []
    for seed in GROUPS["used_stage_4_tests"][half * 5:half * 5 + 5]:
        truth = capture(seed)
        rec, _, _ = make_recording(truth, Config())
        for correct in (False, True):
            c = convert(rec, robot, correct)
            back = chain(c.poses[0], c.actions)
            at = lambda x, t: np.array([np.interp(t, truth.t, k) for k in x.T])
            pos = [np.linalg.norm(p - at(truth.tool_pos, t)) * 1e3 for t, (p, _) in zip(c.source_time, back)]
            q = [at(truth.tool_quat, t) for t in c.source_time]
            rot = [np.rad2deg(angle(quat_to_mat(b / np.linalg.norm(b)), R)) for b, (_, R) in zip(q, back)]
            rows.append(dict(seed=seed, contact_correction=correct, max_mm=max(pos), median_mm=float(np.median(pos)), max_deg=max(rot)))
    record(f"clean_conversion_{half}", rows)
    assert max(r["max_mm"] for r in rows) <= 1.0 and max(r["max_deg"] for r in rows) <= 0.5, rows


def test_relative_moves_do_not_drift():
    """The simulator must end where a long list of relative moves ends (it used to fall 3 mm short)."""
    env = DrywallEnv()
    env.reset(9000)
    p0 = env.command_pose()
    acts = [np.r_[0.002 * np.sin(k / 9), 0.001, 0.002 * np.cos(k / 9), 0, 0.004 * np.cos(k / 20), 0] for k in range(150)]
    for a in acts + [np.zeros(6)] * 30:
        env.step(np.r_[a, 0])
    want, got = chain(p0, acts)[-1], env.command_pose()
    assert np.linalg.norm(want[0] - got[0]) < 5e-5 and angle(want[1], got[1]) < 1e-3


def test_long_steps_are_split_not_cut():
    a = (np.zeros(3), np.eye(3))
    b = (np.array([0.06, 0, 0]), np.eye(3))
    times, poses, slowed = _limit_steps(np.array([0.0, 0.1]), [a, b], 0.025, np.deg2rad(6))
    act = relative_actions(poses)
    assert slowed == 1 and len(act) == 3 and np.linalg.norm(act[:, :3], axis=1).max() <= 0.025
    assert np.allclose(chain(a, act)[-1][0], b[0])


def test_tracking_rules():
    truth, robot = capture(9001), RobotSheet(DrywallEnv())
    rec, _, _ = make_recording(truth, Config(), HumanEffects())
    convert(rec, robot)
    jump = dataclasses.replace(rec, pos=rec.pos + (np.arange(len(rec.t)) > 300)[:, None] * [0.05, 0, 0])
    with pytest.raises(Rejected) as e:
        convert(jump, robot)
    assert e.value.reason == "tracking_lost" and "jumps" in e.value.detail
    lost = rec.pos.copy()
    lost[300:340] = np.nan
    with pytest.raises(Rejected) as e:
        convert(dataclasses.replace(rec, pos=lost), robot)
    assert e.value.reason == "tracking_lost" and "no tracking" in e.value.detail


def test_smoothing_removes_tremor_and_keeps_slow_motion():
    t = np.arange(0, 10, 1 / 60)
    q = np.tile(mat_to_quat(np.eye(3)), (len(t), 1))
    size = lambda f: np.abs(smooth(np.column_stack([np.sin(2 * np.pi * f * t)] * 3), q, 1 / 60)[0][120:-120]).max()
    assert size(0.5) > 0.99 and size(6) < 0.12 and size(8) < 0.02


def test_lost_movement_is_recovered():
    """Throw away part of the command, as the lead cap does: aiming at the plan must return to it within the limits."""
    scale = np.r_[[0.025] * 3, [np.deg2rad(6)] * 3]
    pose = lambda k: (np.array([0.006 * k, 0.002 * k, 0]), rotvec_to_mat(np.array([0, 0, 0.004 * k])))
    now = pose(0)
    for k in range(40):
        a = next_action(now, pose(k + 1), scale)
        assert np.linalg.norm(a[:3]) <= 1 + 1e-9 and np.linalg.norm(a[3:]) <= 1 + 1e-9
        share = 0.0 if 10 <= k < 17 else 1.0           # 7 steps lost, about 44 mm
        now = compose(now, (a[:3] * scale[:3] * share, rotvec_to_mat(a[3:] * scale[3:] * share)))
    assert np.linalg.norm(now[0] - pose(40)[0]) < 1e-9 and angle(now[1], pose(40)[1]) < 1e-7


def test_steady_contacts_hold_still_and_go_straight():
    truth, robot = capture(9002), RobotSheet(DrywallEnv())
    rec, _, _ = make_recording(truth, Config(), HumanEffects())
    plain, c = convert(rec, robot), convert(rec, robot, steady_contacts=True)
    t, p = c.source_time, np.array([x[0] for x in c.poses])
    ta, tr = rec.attach_signal - SIGNAL_DELAY, rec.release_signal - SIGNAL_DELAY
    held = p[(t >= ta) & (t <= ta + 0.2)]
    assert np.ptp(held, axis=0).max() < 1e-4
    arrive = tr - SETTLE
    start = arrive - c.stats["wall_approach_s"]
    line = p[(t > start + 0.1) & (t < arrive)]
    speed = np.linalg.norm(np.diff(line, axis=0), axis=1) / 0.1
    assert np.ptp(speed) < 1e-3                       # constant speed ...
    d = (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
    off = (line - line[0]) - ((line - line[0]) @ d)[:, None] * d
    assert np.linalg.norm(off, axis=1).max() < 2e-4   # ... along a straight line
    assert np.ptp(p[(t >= arrive) & (t <= tr)], axis=0).max() < 1e-4
    far = (t > ta + 3) & (t < start - 0.2)            # the free carry is untouched
    assert np.allclose(p[far], np.array([x[0] for x in plain.poses])[far], atol=1e-9)
