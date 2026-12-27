"""Stage 8 report from outputs/final/runs.jsonl: report.md and results.png. Reads results only, drives nothing."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as student

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/final"
KINDS = dict(bc_unchanged="BC checkpoint", bc_all_data="BC all data", bc_successes="BC successes", iql="IQL")
PAIRS = (("iql", "bc_unchanged"), ("iql", "bc_all_data"), ("iql", "bc_successes"))


def interval(y):
    """(average, half width) of a 95 % interval in points, for y = 3 training seeds x 100 starts.
    Counts the spread between seeds and between starts (two-way random effects, Satterthwaite degrees of freedom)."""
    y = np.asarray(y, float)
    S, N = y.shape
    a, b, m = y.mean(1), y.mean(0), y.mean()
    rest = ((y - a[:, None] - b + m) ** 2).sum() / ((S - 1) * (N - 1))
    seeds, starts = max(N * ((a - m) ** 2).sum() / (S - 1), rest), max(S * ((b - m) ** 2).sum() / (N - 1), rest)
    v = seeds + starts - rest
    if v == 0:
        return 100 * m, 0.0
    df = v ** 2 / (seeds ** 2 / (S - 1) + starts ** 2 / (N - 1) + rest ** 2 / ((S - 1) * (N - 1)))
    return 100 * m, 100 * student.ppf(0.975, max(df, S - 1)) * np.sqrt(v / (S * N))


def exact(k, n):
    """95 % Clopper-Pearson interval for the expert, which has no training seeds."""
    return 100 * (beta.ppf(0.025, k, n - k + 1) if k else 0), 100 * (beta.ppf(0.975, k + 1, n - k) if k < n else 1)


def forbidden(r):
    return r["ending"] == "robot_hit" or r["rack_touch"] or r["off_target_touch"]


def over(r):
    return r["ending"] == "wall_force" or r["peak_wall"] > 20


def numbers(rows):
    n, ok = len(rows), [r for r in rows if r["ending"] == "success"]
    wall = [r for r in rows if r["reached"]["touched_wall"] is not None]
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    share = lambda f: 100 * sum(map(f, rows)) / n
    return {"**placed** (%)": 100 * len(ok) / n, "clean placed (%)": share(lambda r: r["ending"] == "success" and r["clean"]),
            "attached (%)": share(lambda r: r["reached"]["attached"] is not None), "reached the wall (%)": 100 * len(wall) / n,
            "position error, placed (mm)": med([r["final_mm"] for r in ok]), "angle error, placed (deg)": med([r["final_deg"] for r in ok]),
            "above 20 N or forbidden collision (%)": share(lambda r: over(r) or forbidden(r)),
            "- above 20 N at the wall (%)": share(over),
            "- arm or tool hit rack, wall, floor or itself (%)": share(lambda r: r["ending"] == "robot_hit"),
            "- panel touched the rack again after lifting (%)": share(lambda r: r["rack_touch"]),
            "- panel touched the wall outside the target zone (%)": share(lambda r: r["off_target_touch"]),
            "highest wall force, runs reaching the wall (N)": med([r["peak_wall"] for r in wall]),
            "time, placed runs (s)": med([r["seconds"] for r in ok]), "time, all runs (s)": med([r["seconds"] for r in rows]),
            "movement swing (mm)": med([r["swing_mm"] for r in rows if r["swing_mm"] is not None])}


def chart(rates, seeds, expert):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, blue, grey = "#191919", "#666666", "#257de0", "#9c9c9c"
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    names = ["Scripted expert\n(sees exact positions)"] + [KINDS[k] for k in reversed(rates)]
    for y, (k, (m, lo, hi)) in enumerate([("expert", expert)] + list(reversed(rates.items()))):
        c = grey if k == "expert" else blue
        ax.plot([lo, hi], [y, y], color=c, lw=2, alpha=.55, solid_capstyle="round", zorder=2)
        if k != "expert":
            ax.scatter(seeds[k], [y + .24] * 3, s=34, facecolor="#ffffff", edgecolor=c, lw=1.5, zorder=3)
        ax.scatter([m], [y], s=120, color=c, edgecolor="#ffffff", lw=2, zorder=4)
        ax.text(107, y, f"{m:.0f}" if float(m).is_integer() else f"{m:.1f}", va="center", ha="right", color=ink, fontsize=13, fontweight="bold")
    ax.set_yticks(range(len(names)), names, color=ink, fontsize=11)
    ax.set_xlim(-2, 108)
    ax.set_ylim(-.5, len(names) - .3)
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)], color=soft)
    ax.grid(axis="x", color="#e6e6e6", lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.02, .95, "Final test: panels placed, out of 100 new starts", fontsize=15, fontweight="bold", color=ink)
    fig.text(.02, .895, "Large dot: average of 3 training seeds. Small rings: each seed. Line: 95 % interval (starts and seeds).", fontsize=10, color=soft)
    fig.subplots_adjust(left=.2, right=.98, top=.86, bottom=.09)
    fig.savefig(OUT / "results.png", dpi=160)


def main():
    rows = sorted((json.loads(x) for x in (OUT / "runs.jsonl").read_text().splitlines()), key=lambda r: (r["policy"], r["seed"]))
    by = {}
    for r in rows:
        by.setdefault(r["policy"], []).append(r)
    start = json.loads((OUT / "start.json").read_text())
    f = lambda v: "-" if np.isnan(v) else f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"
    L = ["# Final test", "", f"Commit `{start['commit']}`, unlocked {start['unlocked']}. {len(rows)} runs: 100 starts x (4 policies x 3 training seeds + the scripted expert).",
         "Each cell: seed 1 / 2 / 3, then average ± standard deviation over the seeds. Errors, forces, times and swing are medians.", "",
         "| | " + " | ".join(KINDS.values()) + " | Scripted expert |", "|---" * 6 + "|"]
    N = {k: [numbers(by[f"{k}_s{s}"]) for s in (1, 2, 3)] for k in KINDS}
    E = numbers(by["expert"])
    for m in E:
        c = []
        for k in KINDS:
            x = np.array([n[m] for n in N[k]])
            y = x[~np.isnan(x)]
            c.append(" / ".join(map(f, x)) + (f" → {y.mean():.2f} ± {y.std(ddof=1):.2f}" if len(y) > 1 else ""))
        L.append(f"| {m} | " + " | ".join(c) + f" | {f(E[m])} |")
    L += ["", "## Failures by cause (runs of 100)", "", "| | " + " | ".join(KINDS.values()) + " | Scripted expert |", "|---" * 6 + "|"]
    C = {p: Counter(r["cause"] for r in v) for p, v in by.items()}
    for cause, _ in sum(C.values(), Counter()).most_common():
        if cause != "success":
            L.append(f"| {cause} | " + " | ".join(" / ".join(str(C[f"{k}_s{s}"][cause]) for s in (1, 2, 3)) + f" → {np.mean([C[f'{k}_s{s}'][cause] for s in (1, 2, 3)]):.1f}" for k in KINDS) + f" | {C['expert'][cause]} |")
    Y = {k: np.array([[r["ending"] == "success" for r in by[f"{k}_s{s}"]] for s in (1, 2, 3)], float) for k in KINDS}
    L += ["", "## 95 % intervals, placed", "", "| | average | 95 % interval |", "|---|---|---|"]
    rates = {}
    for k, name in KINDS.items():
        m, h = interval(Y[k])
        rates[k] = m, max(0, m - h), min(100, m + h)
        L.append(f"| {name} | {m:.1f} | {rates[k][1]:.1f} to {rates[k][2]:.1f} |")
    lo, hi = exact(int(E["**placed** (%)"]), 100)
    L.append(f"| Scripted expert (starts only) | {E['**placed** (%)']:.0f} | {lo:.1f} to {hi:.1f} |")
    L += ["", "| Difference in points | average | 95 % interval | each seed | can the data tell them apart? |", "|---|---|---|---|---|"]
    for a, b in PAIRS:
        d = Y[a] - Y[b]
        m, h = interval(d)
        L.append(f"| {KINDS[a]} minus {KINDS[b]} | {m:+.1f} | {m - h:+.1f} to {m + h:+.1f} | " + " / ".join(f"{100 * x:+.0f}" for x in d.mean(1)) + f" | {'yes' if abs(m) > h else '**no**'} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf8")
    chart(rates, {k: 100 * Y[k].mean(1) for k in KINDS}, (E["**placed** (%)"], lo, hi))
    import sys
    sys.stdout.reconfigure(encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
