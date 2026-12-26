"""Stage 2, check 3: each ending is triggered and labelled correctly. Plus the rules around them."""
import numpy as np
import pytest

from drywall_sim.behaviours import EXPECTED, drop_carried, hit_wall, knock_off, nothing, play, success
from drywall_sim.config import RewardWeights, TaskConfig
from drywall_sim.geometry import compose, facing
from drywall_sim.reward import RAW_KEYS, score
from drywall_sim.script import MAX_PUSH, EpisodeOver, TaskScript, should_stop
from drywall_sim.task import FAILURES, OBS_SIZE, DrywallTask

START = dict(start=(0.0, np.deg2rad(11.5), 0.0))


@pytest.mark.parametrize("behaviour", [success, nothing, hit_wall, drop_carried, knock_off], ids=lambda b: b.__name__)
def test_ending_and_label(behaviour):
    task, outs = DrywallTask(), []
    task.reset(**START)
    try:
        behaviour(TaskScript(task, on_step=outs.append))
    except EpisodeOver:
        pass
    want = EXPECTED[behaviour.__name__]
    _, _, terminated, truncated, info = outs[-1]
    assert info["ending"] == want
    assert all(o[4]["ending"] is None and not o[2] and not o[3] for o in outs[:-1])
    assert terminated == (want != "timeout") and truncated == (want == "timeout")
    raw = info["reward_raw"]
    assert raw["success"] == (want == "success") and raw["failure"] == (want in FAILURES)
    if want == "timeout":
        assert len(outs) == 300
    with pytest.raises(RuntimeError):
        task.step(np.zeros(6))


@pytest.mark.parametrize("what,pose", [
    ("wall", (np.array([0.70, 0.0, 0.60]), facing(0))),
    ("rack", (np.array([0.0, -0.40, 0.25]), facing(-np.pi / 2))),
    ("floor", (np.array([0.30, -0.30, -0.10]), facing(-np.pi / 4)))])
def test_robot_hit(what, pose):
    task, outs = DrywallTask(), []
    task.reset(**START)
    b = TaskScript(task, on_step=outs.append)
    with pytest.raises(EpisodeOver):
        if what == "rack":  # come in from the front and below the panel, then into the shelf
            b.follow([("", pose, 0.15), ("", (pose[0] - [0, 0.3, 0], pose[1]), 0.15)])
        b.follow([("", pose, 0.15)])
        b.hold()
    assert outs[-1][4]["ending"] == "robot_hit"
    pairs = [p for p in task.sim.contacts_now if "panel" not in p]
    assert any(what in p for p in pairs), pairs


def test_robot_hitting_itself_counts():
    task = DrywallTask()
    task.reset(**START)
    task.sim.contacts_now = {("robot", "robot"): 1.0}
    assert task._every_2ms({"weld_broke": False}) and task.ending == "robot_hit"


def test_force_stop_is_immediate():
    """The episode must stop in the very 2 ms in which the limit is passed."""
    task = DrywallTask()
    task.reset(**START)
    b, seen = TaskScript(task), []
    check = task.sim.after_physics

    def spy(info):
        seen.append(task.sim.contacts_now.get(("panel", "wall"), 0.0))
        return check(info)
    task.sim.after_physics = spy
    with pytest.raises(EpisodeOver):
        hit_wall(b)
    assert seen[-1] > 20 and max(seen[:-1]) <= 20


def test_force_limit_is_the_configured_one():
    task = DrywallTask(task=TaskConfig(wall_force_limit=2.0))
    assert play(task, success, **START)[-1][1]["ending"] == "wall_force"


def test_script_stops_advancing_above_10_newton():
    class Fake:
        def __init__(self, force, gap): self.f, self.g = force, gap
        def wall_force(self): return self.f
        def back_gap(self): return self.g
    assert MAX_PUSH == 10
    assert should_stop(Fake(10.1, 0.005)) and not should_stop(Fake(9.9, 0.005))
    assert should_stop(Fake(2.1, 0.0005)) and not should_stop(Fake(1.9, 0.0005))


@pytest.mark.parametrize("gap,ok", [(0.0045, True), (0.006, False)])
def test_attach_rule_is_5_mm(gap, ok):
    from tests_helpers import panel_on_tool
    task = DrywallTask()
    task.reset(seed=0)
    panel_on_tool(task.sim, gap)
    assert task._grip_rule() == ok


def test_release_waits_and_success_waits():
    """Release 0.3 s after the conditions first hold; success 1 s after release."""
    task = DrywallTask()
    task.reset(**START)
    ready_at, release_at = [], []

    def watch(out):
        t = task.sim.d.time
        if task.ready_ticks and not ready_at:
            ready_at.append(t - task.ready_ticks * 0.002)
        if out[4]["sim"]["fixture_on_now"]:
            release_at.append(t - 0.1)
    assert TaskScript(task, on_step=watch).run() == "success"
    assert 0.3 <= release_at[0] - ready_at[0] + 1e-6 < 0.45
    assert abs(task.sim.d.time - release_at[0] - 1.0) < 0.01


def test_off_target_touch_is_recorded_and_never_released():
    task, outs = DrywallTask(), []
    task.reset(**START)
    b = TaskScript(task, on_step=outs.append)
    with pytest.raises(EpisodeOver):
        b.pick_and_carry()
        off = b.goal[0] + [-0.006, 0.04, 0]
        b.follow([("", (off, b.goal[1]), 0.03)])
        while not should_stop(task.sim):
            b.towards((task.sim.command_pose()[0] + [0.0003, 0, 0], b.goal[1]))
        b.hold()
    info = outs[-1][4]
    assert info["ending"] == "timeout" and info["off_target_touch"] and not info["clean"] and not info["fixture_on"]


def test_rack_touch_after_lift_is_recorded():
    task = DrywallTask()
    task.reset(**START)
    task._record_touches({("panel", "rack"): 1.0})
    assert not task.rack_touch
    task.lifted = True
    task._record_touches({("panel", "rack"): 1.0})
    assert task.rack_touch


def test_saved_raw_parts_can_be_rescored():
    """Saved raw parts reproduce the reward exactly, and re-score to what new weights would have paid."""
    new = RewardWeights(success=50, failure=-40, step=-0.05, force=-0.2, jerk=-0.03, carry=9, discount=0.99)
    for behaviour in (success, hit_wall):
        old_log = play(DrywallTask(), behaviour, **START)
        new_log = play(DrywallTask(weights=new), behaviour, **START)
        saved = {k: np.array([i["reward_raw"][k] for _, i in old_log]) for k in RAW_KEYS}
        assert np.allclose(score(saved)[0], [r for r, _ in old_log], atol=1e-9)
        assert np.allclose(score(saved, new)[0], [r for r, _ in new_log], atol=1e-9)
        for r, i in old_log:
            assert abs(r - sum(i["reward_parts"].values())) < 1e-9


def test_observation():
    task = DrywallTask()
    obs = task.reset(seed=4)
    assert obs.shape == (OBS_SIZE,) == (31,)
    # The two relative poses must chain up to the panel's pose relative to the target.
    unpack = lambda v: (v[:3], np.column_stack([v[3:6], v[6:9], np.cross(v[3:6], v[6:9])]))
    p, R = compose(unpack(obs[:9]), unpack(obs[9:18]))
    tp, tR = task.sim.target
    pp, pR = task.sim.panel_pose()
    assert np.allclose(tp + tR @ p, pp, atol=1e-5) and np.allclose(tR @ R, pR, atol=1e-5)
    a = np.array([0.2, -0.1, 0.1, 0, 0.3, -2.0])
    assert np.allclose(task.step(a)[0][-6:], np.clip(a, -1, 1))
