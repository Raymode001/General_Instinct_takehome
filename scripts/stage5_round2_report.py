"""Second BC round next to the first: outputs/bc and outputs/bc2, 100 validation starts per policy."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POINTS = ("attached", "lifted", "touched_wall", "released")
SETS = {"original (66)": ("bc", ""), "MORE": ("bc2", "more_"), "CORRECTIONS": ("bc2", "corrections_")}


def rows(where, prefix, version):
    return [json.loads(p.read_text()) for p in sorted((ROOT / "outputs" / where).glob(f"{prefix}{version}_s?.json"))]


def counts(r):
    return [sum(x["reached"][p] is not None for x in r) for p in POINTS] + [sum(x["ending"] == "success" for x in r), sum(x["ending"] == "success" and x["clean"] for x in r)]


def main():
    print("Per 100 validation starts, average over training seeds (each seed in brackets)\n")
    head = ("attached", "lifted", "reached wall", "released", "placed", "clean")
    for v in ("a1_prev", "a1_noprev", "a8_prev", "a8_noprev"):
        for name, (where, prefix) in SETS.items():
            got = rows(where, prefix, v)
            if got:
                T = np.array([counts(r) for r in got])
                print(f"{v:10s} {name:14s} " + " | ".join(f"{h} {m:.1f} {tuple(int(x) for x in c)}" for h, m, c in zip(head, T.mean(0), T.T)))
        print()
    for v in ("a1_prev", "a1_noprev", "a8_prev", "a8_noprev"):
        for name, (where, prefix) in SETS.items():
            got = sum(rows(where, prefix, v), [])
            if not got:
                continue
            print(f"{v}, {name}: {len(got)} runs")
            for c, n in Counter(x["cause"] for x in got).most_common():
                print(f"    {n:3d}  {c}")
            wall, ok = [x for x in got if x["reached"]["touched_wall"]], [x for x in got if x["ending"] == "success"]
            for label, sel in (("reached the wall", wall), ("placed", ok)):
                if sel:
                    m = lambda k: f"{np.median([x[k] for x in sel]):.1f} ({max(x[k] for x in sel):.1f})"
                    print(f"    {label}: position error {m('final_mm')} mm, angle {m('final_deg')} deg, wall force {m('peak_wall')} N, time {m('seconds')} s; median (largest)")


if __name__ == "__main__":
    main()
