"""Summarizes outputs/bc/*.json (100 validation starts per policy)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs/bc"
MAIN, EIGHT = "a1_prev", "a8_prev"      # chosen from the first training seed, see DECISIONS.md
load = lambda n: json.loads((OUT / f"{n}.json").read_text())
MEASURES = dict(success=lambda r: r["ending"] == "success", clean_success=lambda r: r["ending"] == "success" and r["clean"],
                **{p: (lambda r, p=p: r["reached"][p] is not None) for p in ("attached", "lifted", "touched_wall", "released")})


def med(rows, key):
    v = [r[key] for r in rows]
    return f"median {np.median(v):.1f}, largest {max(v):.1f}" if v else "none"


def main():
    print("Counts out of 100 validation starts. touched_wall = while holding the panel.\n")
    print(f"{'policy':14s}" + "".join(f"{m:>15s}" for m in MEASURES) + f"{'score':>8s}")
    line = lambda n, rows: print(f"{n:14s}" + "".join(f"{sum(f(r) for r in rows):15d}" for f in MEASURES.values()) + f"{np.mean([r['score'] for r in rows]):8.1f}")
    for v in ("a1_prev", "a1_noprev", "a8_prev", "a8_noprev"):
        line(f"{v}_s0", load(f"{v}_s0"))
    for v, title in ((MAIN, "main version"), (EIGHT, "best 8-action version")):
        print(f"\n=== {title}: {v}, 3 training seeds")
        runs = [load(f"{v}_s{k}") for k in range(3)]
        for k, r in enumerate(runs):
            line(f"  seed {k}", r)
        T = np.array([[sum(f(r) for r in x) for f in MEASURES.values()] for x in runs])
        print(f"{'  average':14s}" + "".join(f"{x:15.1f}" for x in T.mean(0)))
        print(f"{'  spread (SD)':14s}" + "".join(f"{x:15.1f}" for x in T.std(0, ddof=1)))
        rows = sum(runs, [])
        ok, wall = [r for r in rows if r["ending"] == "success"], [r for r in rows if r["reached"]["touched_wall"]]
        for name, sel in (("successes", ok), ("runs that touched the wall", wall)):
            print(f"  {name} ({len(sel)}): position error {med(sel, 'final_mm')} mm | angle {med(sel, 'final_deg')} deg | "
                  f"highest wall force {med(sel, 'peak_wall')} N | time {med(sel, 'seconds')} s")
        print(f"  all runs (300): time {med(rows, 'seconds')} s")
        for c, n in Counter(r["cause"] for r in rows).most_common():
            print(f"      {n:3d}  {c}")


if __name__ == "__main__":
    main()
