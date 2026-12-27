"""Standing data leakage checks."""
import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from drywall_sim import seeds
from drywall_sim.config import Config
from drywall_sim.env import DrywallEnv
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import convert
from drywall_sim.umi_data import DATA, load_bc_runs
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet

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
    for p in [*DATA.glob("umi/*/*/recording.npz"), *DATA.glob("replays/*/*.npz")]:
        group, seed = (p.parts[-3], int(p.parts[-2])) if p.name == "recording.npz" else (p.parts[-2], int(p.stem))
        assert seeds.group_of(seed) == group, p
        found.setdefault(seed, set()).add(group)
    assert found and all(len(g) == 1 for g in found.values())
    assert not set(found) & {*seeds.GROUPS["validation"], *seeds.GROUPS["final_test"]}


def test_bc_data_excludes_high_error_bad_and_failed_runs():
    runs = load_bc_runs()
    got = [int(r["seed"]) for r in runs]
    assert len(got) == len(set(got)) and set(got) <= set(seeds.GROUPS["recordings"])
    rows = json.loads((ROOT / "outputs/stage4_recordings.json").read_text())
    assert set(got) == {r["seed"] for r in rows if r["corrected"].get("ending") == "success"}
    assert all(str(r["ending"]) == "success" for r in runs)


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


def test_converter_works_with_the_truth_removed(shaky, monkeypatch):
    """All functions that return a true pose raise, and the robot comes from a scene with the wall, rack and
    target elsewhere. The converter must not notice."""
    _, rec = shaky
    normal = convert(rec, RobotSheet(DrywallEnv()))
    moved = RobotSheet(DrywallEnv(Config(wall_x=1.5, target_z=1.0, rack_distance=1.4, shelf_z=0.1)))

    def forbidden(*a, **k):
        raise AssertionError("the converter read a true pose")
    for name in ("panel_pose", "target_error", "grab_error", "back_gap", "wall_force", "fixture_ready", "obs", "tool_pose"):
        monkeypatch.setattr(DrywallEnv, name, forbidden)
    for name in ("target_pose", "panel_on_rack", "rack_pose"):
        monkeypatch.setattr(f"drywall_sim.scene.{name}", forbidden)
    assert np.array_equal(convert(rec, moved).actions, normal.actions)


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
