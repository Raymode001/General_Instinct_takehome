"""Stage 7: choose checkpoint and IQL setting on validation_2 (training seed 1), then compare all seeds.
stage7_report.py select   -> outputs/iql/selection.json
stage7_report.py report   -> outputs/iql/report.md"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/iql"


def rows(name):
    full, half = OUT / f"{name}.json", OUT / f"parts/{name}_first50.json"
    return json.loads((full if full.exists() else half).read_text())


def key(name):
    """Most placed, then most that reached the wall, then the earlier checkpoint. Fixed before any run.
    As shares: six IQL candidates far behind after 50 starts were not driven further, for lack of time."""
    r = rows(name)
    return np.mean([x["ending"] == "success" for x in r]), np.mean([x["reached"]["touched_wall"] is not None for x in r]), -int(name[-1])


def select():
    groups = {"all": ["all"], "success": ["success"], "iql": [f"iql_t{t}_b{b}" for t in ("0.7",) for b in ("3", "10")]}      # expectile 0.9 failed the range check
    pick, lines = {}, []
    for g, names in groups.items():
        c = [f"{n}_s1_c{k}" for n in names for k in range(1, 5)]
        for n in c:
            lines.append(f"{n}: placed {key(n)[0]:.0%}, reached the wall {key(n)[1]:.0%}, of {len(rows(n))} starts")
        best = max(c, key=key)
        pick[g] = dict(method=best[:-6], checkpoint=int(best[-1]), candidates=len(c))
    (OUT / "selection.json").write_text(json.dumps(dict(picked=pick, tried=lines), indent=1))
    print("\n".join(lines), "\n", pick)


def numbers(r):
    ok, touch = [x for x in r if x["ending"] == "success"], [x for x in r if x["reached"]["touched_wall"] is not None]
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    return {"attached": sum(x["reached"]["attached"] is not None for x in r), "reached the wall": len(touch), "**placed**": len(ok),
            "position error, placed runs (mm)": med([x["final_mm"] for x in ok]), "angle error, placed runs (deg)": med([x["final_deg"] for x in ok]),
            "position error at the end, runs that reached the wall (mm)": med([x["final_mm"] for x in touch]),
            "angle error at the end, runs that reached the wall (deg)": med([x["final_deg"] for x in touch]),
            "tilt just before touching (deg)": med([x["tilt_before_touch"] for x in touch]),
            "highest wall force, runs that reached the wall (N)": med([x["peak_wall"] for x in touch]),
            "highest wall force of all runs (N)": max(x["peak_wall"] for x in r),
            "movement swing (mm)": med([x["swing_mm"] for x in r if x["swing_mm"] is not None])}


def report():
    p = json.loads((OUT / "selection.json").read_text())["picked"]
    names = {"1 BC unchanged": [f"corrections_a1_noprev_s{k}" for k in range(3)]}
    for label, g in (("2 BC + all data", "all"), ("3 BC + successes", "success"), ("4 IQL", "iql")):
        names[label] = [f"{p[g]['method']}_s{s}_c{p[g]['checkpoint']}" for s in (1, 2, 3)]
    f = lambda v: "-" if np.isnan(v) else f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"
    L = ["Numbers are per 100 starts of validation_2, or medians. Each cell: seed 1 / 2 / 3, then average ± standard deviation over the seeds.", "",
         "| | " + " | ".join(names) + " |", "|---" * 5 + "|"]
    all_n = {k: [numbers(rows(n)) for n in v] for k, v in names.items()}
    for m in all_n["1 BC unchanged"][0]:
        c = []
        for v in all_n.values():
            x = np.array([n[m] for n in v], float)
            y = x[~np.isnan(x)]
            c.append(" / ".join(map(f, x)) + (f" → {y.mean():.2f} ± {y.std(ddof=1):.2f}" if len(y) > 1 else ""))
        L.append(f"| {m} | " + " | ".join(c) + " |")
    L += ["", "Failures by cause", "", "| | " + " | ".join(names) + " |", "|---" * 5 + "|"]
    cs = {k: [Counter(x["cause"] for x in rows(n)) for n in v] for k, v in names.items()}
    total = sum((c for v in cs.values() for c in v), Counter())
    for cause, _ in total.most_common():
        if cause != "success":
            L.append(f"| {cause} | " + " | ".join(" / ".join(str(c[cause]) for c in v) + f" → {np.mean([c[cause] for c in v]):.1f}" for v in cs.values()) + " |")
    # the same 100 starts for everybody: which starts are gained and lost, IQL against each other policy, per seed
    L += ["", "Same starts, IQL against the others (starts only IQL placed / only the other placed), seed 1, 2, 3", ""]
    ok = lambda n: {x["seed"] for x in rows(n) if x["ending"] == "success"}
    for k, v in names.items():
        if k != "4 IQL":
            L.append(f"- against {k}: " + ", ".join(f"{len(ok(a) - ok(b))} / {len(ok(b) - ok(a))}" for a, b in zip(names["4 IQL"], v)))
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf8")
    sys.stdout.reconfigure(encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    dict(select=select, report=report)[sys.argv[1]]()
