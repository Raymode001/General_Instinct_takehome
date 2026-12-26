"""Prints the numbers saved by the last pytest run."""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "outputs/test_results"
load = lambda pat: [json.loads(f.read_text()) for f in sorted(D.glob(pat))]
flat = lambda pat: sum(load(pat), [])
top = lambda rows, k: max(r[k] for r in rows)

r = flat("test1_*")
print(f"Test 1  {sum(x['ok'] for x in r)}/{len(r)} resets ok | worst: overlap {top(r,'overlap_mm'):.2f} mm (limit 0.5), "
      f"moved {top(r,'move_mm'):.3f} mm (1), turned {top(r,'turn_deg'):.3f} deg (0.5)")
r = load("test2.json")[0]
print(f"Test 2  {sum(x['err_mm'] <= 5 and x['err_deg'] <= 2 and not x['hits'] for x in r)}/{len(r)} poses ok | "
      f"worst: {top(r,'err_mm'):.2f} mm (limit 5), {top(r,'err_deg'):.3f} deg (2)")
f, r = load("test3_fixed.json")[0], flat("test3_random_*")
for name, x in (("fixed start ", [f]), ("random starts", r)):
    print(f"Test 3  {name} {sum(y['success'] for y in x)}/{len(x)} | worst: wall {top(x,'wall_peak_n'):.1f} N (aim 10, limit 20), "
          f"weld {top(x,'weld_peak_n'):.1f} N / {top(x,'weld_peak_nm'):.2f} Nm (60 / 5), placed {top(x,'final_dist_mm'):.2f} mm / "
          f"{top(x,'final_angle_deg'):.3f} deg off (20 / 5), lead {top(x,'max_lead_mm'):.2f} mm (cap 3), violations {sum(len(y['violations']) for y in x)}")
for p in sorted(D.glob("test4_force_*")) + [D / "test4_torque.json"]:
    x = json.loads(p.read_text())
    print(f"Test 4  {p.stem[6:]:15s} limit {x['limit']:.0f} | held at {x['below']['applied']:.0f} applied (weld {x['below']['weld_peak']:.1f}) | "
          f"broke={x['above']['broke']} at {x['above']['applied']:.0f} applied (weld {x['above']['weld_peak']:.1f})")
x = load("test4_sharp.json")[0]
print("Test 4  sudden pull     " + ", ".join(f"{k} N: broke={v['broke']} (weld {v['weld_peak']:.1f})" for k, v in x.items()))
x = load("lead_cap.json")[0]
print("Blocked tool: " + "; ".join(f"{k}: impact {v['impact']:.0f} N, after 3 s {v['at_3s']:.0f} N, after 6 s {v['at_6s']:.0f} N" for k, v in x.items()))

# ---------------------------------------------------------------- stage 2
sys.path.insert(0, str(D.parents[1]))
from drywall_sim.behaviours import HAND

print("\nStage 2, discounted score (discount 0.995), 10 starts each")
rank = {n: flat(f"rank_{n}-*") for n in {p.stem[5:].split("-")[0] for p in D.glob("rank_*.json")}}
rank = dict(sorted(rank.items(), key=lambda kv: -max(r["score"] for r in kv[1])))
for name, rows in rank.items():
    s = [r["score"] for r in rows]
    parts = {k: sum(r["parts"][k] for r in rows) / len(rows) for k in rows[0]["parts"]}
    prog = sum(parts[k] for k in ("reach", "attached", "carry", "fine"))
    print(f"  {name:13s} {min(s):7.2f} to {max(s):7.2f} | hand {HAND.get(name, '-'):>4} | {rows[0]['ending']:11s} "
          f"{top(rows,'steps'):3d} steps | mean parts: progress {prog:.2f}, success {parts['success']:.2f}, "
          f"failure {parts['failure']:.2f}, step {parts['step']:.2f}, force {parts['force']:.2f}, jerk {parts['jerk']:.2f}")
best_other = max(r["score"] for n, rows in rank.items() if n != "success" for r in rows)
worst = min(r["score"] for r in rank["success"])
print(f"  worst success {worst:.2f} vs best of everything else {best_other:.2f} -> {'OK' if worst > best_other else 'FAIL'}")

r = flat("script100_*")
ok = [x for x in r if x["ending"] == "success"]
print(f"Script: success {len(ok)}/{len(r)} -> {'OK' if len(r) == 100 and len(ok) >= 90 else 'FAIL'}; "
      f"clean success {sum(x['clean'] for x in ok)}/{len(r)}; arm touched panel in {sum(x['arm_touched_panel'] for x in r)}")
for x in r:
    if x["ending"] != "success" or not x["clean"]:
        print("  not a clean success:", x)
att = [x for x in r if x["attach_mm"] is not None]
v = sorted(x["attach_mm"] for x in att)
print(f"  tool-to-panel distance when attached: min {v[0]:.2f}, median {v[len(v)//2]:.2f}, max {v[-1]:.2f} mm (rule 5); "
      f"angle max {top(att,'attach_deg'):.2f} deg (rule 5)")
print(f"  worst: wall {top(r,'peak_wall'):.1f} N, weld {top(r,'peak_weld'):.1f} N, placed {top(ok,'final_mm'):.2f} mm off, "
      f"{top(r,'steps')} steps")
