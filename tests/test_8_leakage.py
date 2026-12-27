"""Standing data leakage checks."""
import ast
import inspect
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from drywall_sim import seeds
from drywall_sim.config import Config, RewardWeights
from drywall_sim.env import DrywallEnv
from drywall_sim.reward import RAW_KEYS, score
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import convert
from drywall_sim.umi_data import BC_METHOD, DATA, METHODS, load_all_runs, load_bc_runs
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet, next_action, replay

ROOT = Path(__file__).resolve().parents[1]


def test_no_seed_in_two_groups():
    for (a, x), (b, y) in itertools.combinations(seeds.GROUPS.items(), 2):
        assert not set(x) & set(y), (a, b)
    assert all(len(v) == len(set(v)) for v in seeds.GROUPS.values())
    assert len(seeds.GROUPS["validation"]) == len(seeds.GROUPS["final_test"]) == 100


def test_final_test_seeds_are_blocked():
    env, task = DrywallEnv(), DrywallTask()
    for seed in (seeds.GROUPS["final_test"][0], seeds.GROUPS["final_test"][-1]):
        with pytest.raises(PermissionError):
            env.reset(seed)
        with pytest.raises(PermissionError):
            task.reset(np.int64(seed))
        with pytest.raises(PermissionError):
            capture(seed)
    env.reset(seeds.GROUPS["validation"][0])


def test_only_the_final_script_unlocks(monkeypatch):
    import __main__
    monkeypatch.setattr(__main__, "__file__", str(ROOT / "scripts/final_evaluation.py"), raising=False)
    assert seeds.check_seed(40000) == 40000
    monkeypatch.setattr(__main__, "__file__", str(ROOT / "scripts/other.py"), raising=False)
    with pytest.raises(PermissionError):
        seeds.check_seed(40000)


def test_saved_files_stay_in_their_group():
    """Every saved recording and replay sits in the folder of its seed's group; reserved seeds never appear."""
    found = {}
    for p in [*DATA.glob("umi/*/*/recording.npz"), *DATA.glob("replays/*/*/*.npz")]:
        group, seed = (p.parts[-3], int(p.parts[-2])) if p.name == "recording.npz" else (p.parts[-2], int(p.stem))
        assert seeds.group_of(seed) == group, p
        found.setdefault(seed, set()).add(group)
    assert found and all(len(g) == 1 for g in found.values())
    assert not set(found) & {*seeds.GROUPS["validation"], *seeds.GROUPS["final_test"]}


def test_bc_data_excludes_high_error_bad_and_failed_runs():
    runs = load_bc_runs()
    got = [int(r["seed"]) for r in runs]
    assert len(got) == len(set(got)) and set(got) <= set(seeds.GROUPS["recordings"])
    rows = json.loads((ROOT / f"outputs/stage4_replay_{BC_METHOD}.json").read_text())["recordings"]
    assert set(got) == {r["seed"] for r in rows if r.get("ending") == "success"}
    assert all(str(r["ending"]) == "success" and str(r["method"]) == BC_METHOD for r in runs)


def test_failed_replays_are_kept_with_rewards():
    """Stage 6 needs the failures. Saved rewards must equal the saved raw parts, re-scored."""
    runs = load_all_runs()
    for method in METHODS:
        mine = [r for r in runs if str(r["method"]) == method]
        assert len(mine) == 100 and any(not r["success"] for r in mine), method
    for r in runs[::7]:
        raw = {k: r[f"raw_{k}"] for k in RAW_KEYS}
        again = [score({k: v[i] for k, v in raw.items()}, RewardWeights())[0] for i in range(len(r["reward"]))]
        assert np.allclose(again, r["reward"]) and len(r["actions"]) == len(r["reward"]) == len(r["obs"]) - 1


# ---------------------------------------------------------------- the converter never sees the truth
@pytest.fixture(scope="module")
def shaky():
    truth = capture(9000)
    return truth, make_recording(truth, Config(), HumanEffects())[0]


def test_converter_imports_nothing_that_knows_the_scene():
    tree = ast.parse((ROOT / "drywall_sim/umi_convert.py").read_text(encoding="utf-8"))
    used = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert used == {"numpy", "dataclasses", "geometry", "umi_layout"}


@pytest.mark.parametrize("steady", (False, True))
def test_converter_works_with_the_truth_removed(steady, shaky, monkeypatch):
    """All functions that return a true pose raise, and the robot comes from a scene with the wall, rack and
    target elsewhere. The converter must not notice."""
    _, rec = shaky
    normal = convert(rec, RobotSheet(DrywallEnv()), steady_contacts=steady)
    moved = RobotSheet(DrywallEnv(Config(wall_x=1.5, target_z=1.0, rack_distance=1.4, shelf_z=0.1)))

    def forbidden(*a, **k):
        raise AssertionError("the converter read a true pose")
    for name in ("panel_pose", "target_error", "grab_error", "back_gap", "wall_force", "fixture_ready", "obs", "tool_pose"):
        monkeypatch.setattr(DrywallEnv, name, forbidden)
    for name in ("target_pose", "panel_on_rack", "rack_pose"):
        monkeypatch.setattr(f"drywall_sim.scene.{name}", forbidden)
    assert np.array_equal(convert(rec, moved, steady_contacts=steady).actions, normal.actions)


def test_converter_follows_the_readings_not_the_truth(shaky):
    """The readings differ from the truth, and changing a reading changes the result."""
    from drywall_sim.scene import target_pose
    from drywall_sim.geometry import compose, inverse
    from drywall_sim.umi_layout import MARKER_TO_TARGET
    truth, rec = shaky
    true_marker = compose(target_pose(Config()), inverse(MARKER_TO_TARGET))
    assert np.linalg.norm(rec.marker_in_robot[0] - true_marker[0]) > 1e-5
    assert np.linalg.norm(rec.panel_in_robot[0] - truth.qpos[0, 7:10]) > 1e-5
    robot = RobotSheet(DrywallEnv())
    before = convert(rec, robot).poses[-1][0]
    p, R = rec.marker_in_robot
    rec.marker_in_robot = (p + [0.005, 0, 0], R)
    after = convert(rec, robot).poses[-1][0]
    rec.marker_in_robot = (p, R)
    assert np.allclose(after - before, [0.005, 0, 0], atol=1e-3)


def test_replay_actions_use_only_robot_values(shaky):
    """The action rule gets the commanded pose, the plan and the step limits. The replay loop hands it
    nothing else: moving the true panel and target changes no action while the arm is in free air."""
    assert list(inspect.signature(next_action).parameters) == ["command", "planned", "scale"]
    c = convert(shaky[1], RobotSheet(DrywallEnv()), steady_contacts=True)

    class Enough(Exception):
        pass

    def first_actions(move):
        task, sent = DrywallTask(), []
        reset, step = task.reset, task.step
        task._panel_fell = lambda now: False          # the moved panel falls to the floor; keep going

        def moved_reset(seed):
            obs = reset(seed)
            task.sim.target = (task.sim.target[0] + move, task.sim.target[1])
            task.sim.d.qpos[task.sim.pj + 1] -= move
            return obs

        def spy(a):
            sent.append(a.copy())
            if len(sent) == 15:
                raise Enough
            return step(a)
        task.reset, task.step = moved_reset, spy
        with pytest.raises(Enough):
            replay(task, 9000, c)
        return np.array(sent)
    assert np.array_equal(first_actions(0.0), first_actions(0.3))
