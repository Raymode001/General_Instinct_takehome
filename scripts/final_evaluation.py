"""Stage 8: the final test. The only script that may use the 100 final test starts.

final_evaluation.py rehearse [N]    N validation_2 starts instead; must repeat the stage 7 results. Saves nothing.
final_evaluation.py run             every frozen policy and the scripted expert, once on each final test start.
                                    Started again, it only does runs that are missing.
final_evaluation.py videos FOLDER   films runs already counted (they repeat exactly); changes no result.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.evaluate import rollout
from drywall_sim.seeds import GROUPS

POLICIES, OUT = ROOT / "policies/stage7", ROOT / "outputs/final"
KINDS = ("bc_unchanged", "bc_all_data", "bc_successes", "iql")
NAMES = [f"{k}_s{s}" for k in KINDS for s in (1, 2, 3)] + ["expert"]
RUNS = OUT / "runs.jsonl"


def sums():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(POLICIES.glob("*.pt"))}


def one(job):
    import torch
    from drywall_sim.bc import Policy
    from drywall_sim.task import DrywallTask
    torch.set_num_threads(1)
    name, seed = job
    policy = None if name == "expert" else Policy(POLICIES / f"{name}.pt")
    return json.loads(json.dumps(dict(policy=name) | rollout(DrywallTask(), policy, seed), default=lambda x: x.item()))


def saved():
    return [json.loads(x) for x in RUNS.read_text().splitlines()] if RUNS.exists() else []


def rehearse(n):
    lock = json.loads((POLICIES / "LOCK.json").read_text())
    seeds, wrong, t0 = GROUPS["validation_2"][:n], 0, time.time()
    before = {k[:-3]: {r["seed"]: r for r in json.loads((ROOT / f"outputs/iql/{Path(v).stem}.json").read_text())}
              for k, v in lock["copied_from"].items()}
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, [(p, s) for p in NAMES for s in seeds]):
            name = r.pop("policy")
            if name == "expert":
                print("expert", r["seed"], r["cause"], f"{r['final_mm']:.1f} mm {r['peak_wall']:.1f} N {r['seconds']:.1f} s swing {r['swing_mm']:.1f}")
            elif r != before[name][r["seed"]]:
                wrong += 1
                print("DIFFERENT", name, r["seed"])
    print(f"{len(NAMES) * n} rehearsal runs, {wrong} differ from stage 7, {time.time() - t0:.0f} s")


def run():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    now, start = time.strftime("%Y-%m-%d %H:%M:%S %z"), OUT / "start.json"
    assert sums() == json.loads((POLICIES / "LOCK.json").read_text())["sha256"], "a frozen policy changed"
    changed = [x for x in git("status", "--porcelain").splitlines() if "outputs/final/" not in x]
    assert not changed, f"commit first: {changed}"
    OUT.mkdir(parents=True, exist_ok=True)
    if not start.exists():
        start.write_text(json.dumps(dict(commit=git("rev-parse", "HEAD"), unlocked=now, starts=[GROUPS["final_test"][0], GROUPS["final_test"][-1]],
                                         policies=sums(), sessions=[]), indent=1))
    info, done = json.loads(start.read_text()), {(r["policy"], r["seed"]) for r in saved()}
    assert git("diff", "--name-only", info["commit"], "HEAD", "--", "drywall_sim", "scripts/final_evaluation.py", "policies") == "", "code changed since the unlock"
    jobs = [(n, s) for s in GROUPS["final_test"] for n in NAMES if (n, s) not in done]
    print(f"commit {info['commit']}, {now}: {len(done)} runs saved, {len(jobs)} to do", flush=True)
    t0, failed = time.time(), []
    with ProcessPoolExecutor(6) as ex, RUNS.open("a", newline="\n") as f:
        todo = {ex.submit(one, j): j for j in jobs}
        for k, x in enumerate(as_completed(todo), 1):
            if x.exception():
                failed.append([*todo[x], repr(x.exception())])
                continue
            f.write(json.dumps(x.result()) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if k % 130 == 0:
                print(f"{k} runs, {time.time() - t0:.0f} s", flush=True)
    assert sums() == info["policies"], "a policy file changed during the test"
    info["sessions"].append(dict(began=now, ended=time.strftime("%Y-%m-%d %H:%M:%S %z"), runs=len(jobs) - len(failed), crashed=failed))
    start.write_text(json.dumps(info, indent=1))
    print("finished,", len(failed), "crashed", failed[:5])


def videos(folder):
    from stage5_videos import video
    sys.argv[1:] = [folder]
    rows = sorted(saved(), key=lambda r: (r["policy"], r["seed"]))
    for kind, label in (("iql", "IQL"), ("bc_successes", "BC successes")):
        mine = [r for r in rows if r["policy"].startswith(kind)]
        cause = Counter(r["cause"] for r in mine if r["ending"] != "success").most_common(1)[0][0]
        for what, pick in (("success", lambda r: r["ending"] == "success" and r["clean"]), ("typical_failure", lambda r: r["cause"] == cause)):
            r = next(filter(pick, mine), None)
            if r:
                again = video(r["policy"], r["seed"], OUT / f"{kind}_{what}.mp4",
                              f"{what.replace('_', ' ').capitalize()}: {label}, training seed {r['policy'][-1]}, final start {r['seed']}", "policies/stage7")
                assert (again["cause"], again["final_mm"]) == (r["cause"], r["final_mm"]), "the film differs from the counted run"


if __name__ == "__main__":
    what = sys.argv[1]
    rehearse(int(sys.argv[2]) if len(sys.argv) > 2 else 6) if what == "rehearse" else run() if what == "run" else videos(sys.argv[2])
