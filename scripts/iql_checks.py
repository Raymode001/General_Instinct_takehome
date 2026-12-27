"""Stage 7 checks before the robot drives. iql_checks.py [SEED]   Writes outputs/iql/checks_sSEED.txt"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim import iql
from drywall_sim.evaluate import panel_in_target
from drywall_sim.offline_data import load_offline, load_runs


def returns(d):
    """Points actually collected from each step on, within the run (nothing is added after a time-out)."""
    o = np.lexsort((d["step"], d["run"]))
    r, run, g, G = d["reward"][o].astype(float), d["run"][o], 0.0, np.zeros(len(o))
    for i in range(len(r) - 1, -1, -1):
        g = r[i] + (iql.DISCOUNT * g if i + 1 < len(r) and run[i + 1] == run[i] else 0)
        G[i] = g
    out = np.zeros(len(o))
    out[o] = G
    return out


def main(seed):
    d, runs = load_offline("train"), load_runs()
    G, ok = returns(d), np.array([r["ending"] == "success" for r in runs])[d["run"]]
    pos, tilt = panel_in_target(d["obs"])
    npos, ntilt = panel_in_target(d["next_obs"])
    held = (d["obs"][:, 18] > 0.5) & (d["next_obs"][:, 18] > 0.5)
    near = held & (-pos[:, 2] < 30) & (np.hypot(pos[:, 0], pos[:, 1]) < 60)
    L = [f"Training seed {seed}. {len(G)} moves, {near.sum()} of them near the wall (panel held, within 30 mm). Reward scale 1/{1/iql.REWARD_SCALE:.0f}, weight cap {iql.WEIGHT_CAP:.0f}."]
    for tau in iql.EXPECTILES:
        p = ROOT / f"policies/iql/judged_t{tau}_s{seed}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        v, q = z["v"], z["q"]
        lo, hi = iql.POSSIBLE
        L += ["", f"=== expectile {tau}", "1. Range of scores, in points",
              f"  possible {lo:.0f} to {hi:.0f} | collected in the data {G.min():.1f} to {G.max():.1f}"]
        for n, x in (("V", v), ("Q", q)):
            L.append(f"  {n}: {x.min():.1f} to {x.max():.1f}, outside the possible range {np.mean((x < lo) | (x > hi)):.3%}; "
                     f"link with the points really collected {np.corrcoef(x, G)[0, 1]:.2f}")
        L.append(f"  V in runs that succeed {v[ok].mean():.1f} (collected {G[ok].mean():.1f}), in runs that fail {v[~ok].mean():.1f} (collected {G[~ok].mean():.1f})")
        for beta in iql.BETAS:
            w = iql.weights(v, q, beta)
            s = np.sort(w)[::-1]
            L += [f"  --- beta {beta:.0f}", "2. Mean weight near the wall, by the panel's tilt after the move"]
            cells = []
            for a, b in ((0, .25), (.25, .5), (.5, 1), (1, 90)):
                m = near & (ntilt >= a) & (ntilt < b)
                cells.append(f"{a}-{b if b < 90 else ''} deg: {w[m].mean():.2f} ({m.sum()})")
            L.append("  " + " | ".join(cells))
            change = ntilt - tilt
            t = near & (tilt > 0.5)
            L.append(f"  already tilted over 0.5 deg: moves that straighten by over 0.02 deg {w[t & (change < -.02)].mean():.2f} ({(t & (change < -.02)).sum()}), "
                     f"moves that tilt further {w[t & (change > .02)].mean():.2f} ({(t & (change > .02)).sum()})")
            L += ["3. Spread of the weights", f"  percentiles 5/25/50/75/95: {' / '.join(f'{x:.2f}' for x in np.percentile(w, (5, 25, 50, 75, 95)))}; at the cap {np.mean(w >= iql.WEIGHT_CAP):.2%}",
                  f"  the top 1 % of moves carry {s[:len(s)//100].sum()/s.sum():.0%} of all weight; as if {w.sum()**2/(w**2).sum()/len(w):.0%} of the moves counted equally"]
    print("\n".join(L))
    (ROOT / "outputs/iql").mkdir(parents=True, exist_ok=True)
    (ROOT / f"outputs/iql/checks_s{seed}.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
